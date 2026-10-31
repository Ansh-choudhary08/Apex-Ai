"""Custom sklearn-compatible transformers for the loan default prediction pipeline.

Each transformer follows the sklearn BaseEstimator / TransformerMixin interface so they
compose cleanly inside Pipeline and ColumnTransformer objects.  All fitting is done in
``fit()`` and transformation is stateless given the fitted parameters – guaranteeing
that validation and test data never influence the training statistics.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

logger = logging.getLogger("src.features.transformers")


# ---------------------------------------------------------------------------
# 1. SentinelHandler
# ---------------------------------------------------------------------------

class SentinelHandler(BaseEstimator, TransformerMixin):
    """Replace sentinel values (96 / 98) in delinquency count columns with NaN and
    add a binary flag column per affected original column.

    Parameters
    ----------
    columns : list of str
        Names of the columns to apply sentinel handling to.
    sentinel_values : list of int, default ``[96, 98]``
        Values to treat as missing.
    add_flag : bool, default True
        If True, appends a ``<col>__sentinel_flag`` column (1 if the original
        value was a sentinel, 0 otherwise) before replacing with NaN.

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : ndarray of str
        Input feature names (when fitted on a DataFrame).

    Notes
    -----
    This transformer is *stateless* w.r.t. the training data (it does not learn
    thresholds from the training distribution).  ``fit`` only validates inputs
    and records ``n_features_in_``.
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        sentinel_values: list[int] | None = None,
        add_flag: bool = True,
    ) -> None:
        self.columns = columns
        self.sentinel_values = sentinel_values
        self.add_flag = add_flag

    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y=None) -> SentinelHandler:
        """Validate inputs and store feature metadata.

        Args:
            X: Input feature DataFrame.
            y: Ignored.

        Returns:
            Self.

        Raises:
            TypeError: If X is not a pandas DataFrame.
            ValueError: If any specified column is absent from X.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"SentinelHandler expects a pandas DataFrame, got {type(X)}")

        self._columns = self.columns if self.columns is not None else []
        self._sentinel_values = set(self.sentinel_values if self.sentinel_values is not None else [96, 98])

        missing_cols = [c for c in self._columns if c not in X.columns]
        if missing_cols:
            raise ValueError(f"SentinelHandler: columns not found in X: {missing_cols}")

        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.array(X.columns.tolist())
        logger.debug(
            "SentinelHandler fitted on %d rows. Targets: %s, Sentinels: %s",
            len(X), self._columns, sorted(self._sentinel_values),
        )
        return self

    # ------------------------------------------------------------------
    def transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """Apply sentinel masking and (optionally) append flag columns.

        Args:
            X: Input feature DataFrame.
            y: Ignored.

        Returns:
            Transformed DataFrame with sentinel values replaced by NaN and
            flag columns appended if ``add_flag=True``.
        """
        check_is_fitted(self, "n_features_in_")
        X = X.copy()

        for col in self._columns:
            if col not in X.columns:
                logger.warning("SentinelHandler.transform: column '%s' missing from X – skipping.", col)
                continue

            mask = X[col].isin(self._sentinel_values)

            if self.add_flag:
                flag_col = f"{col}__sentinel_flag"
                X[flag_col] = mask.astype(np.int8)

            X[col] = X[col].where(~mask, other=np.nan)

        return X

    # ------------------------------------------------------------------
    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return output column names including any appended flag columns."""
        check_is_fitted(self, "feature_names_in_")
        names = list(self.feature_names_in_)
        if self.add_flag:
            for col in self._columns:
                names.append(f"{col}__sentinel_flag")
        return np.array(names)


# ---------------------------------------------------------------------------
# 2. QuantileCapper
# ---------------------------------------------------------------------------

class QuantileCapper(BaseEstimator, TransformerMixin):
    """Cap numeric columns at the ``quantile``-th percentile computed on training data.

    The upper cap values are estimated in ``fit`` from training data **only** and
    then applied in ``transform`` to any subsequent dataset.  This guarantees that
    no test or validation distribution leaks into the pipeline.

    Parameters
    ----------
    columns : list of str
        Columns to cap.  Raises ValueError if any column is absent.
    quantile : float, default 0.99
        Upper quantile to compute.  Values above the quantile are clipped.

    Attributes
    ----------
    upper_bounds_ : dict[str, float]
        Maps each column name to its fitted upper-cap value.
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        quantile: float = 0.99,
    ) -> None:
        self.columns = columns
        self.quantile = quantile

    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y=None) -> QuantileCapper:
        """Estimate the upper-bound quantile for each target column.

        Args:
            X: Training feature DataFrame.
            y: Ignored.

        Returns:
            Self.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"QuantileCapper expects a pandas DataFrame, got {type(X)}")

        self._columns = self.columns if self.columns is not None else []
        missing = [c for c in self._columns if c not in X.columns]
        if missing:
            raise ValueError(f"QuantileCapper: columns not found in X: {missing}")

        self.upper_bounds_: dict[str, float] = {}
        for col in self._columns:
            bound = float(X[col].quantile(self.quantile))
            self.upper_bounds_[col] = bound
            logger.debug("QuantileCapper fitted '%s': %.6f @ q%.3f", col, bound, self.quantile)

        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.array(X.columns.tolist())
        return self

    # ------------------------------------------------------------------
    def transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """Apply stored quantile caps to each target column.

        Args:
            X: Feature DataFrame (may be train, val, or test).
            y: Ignored.

        Returns:
            DataFrame with values clipped at fitted upper bounds.
        """
        check_is_fitted(self, "upper_bounds_")
        X = X.copy()
        for col, bound in self.upper_bounds_.items():
            if col not in X.columns:
                logger.warning("QuantileCapper.transform: column '%s' missing – skipping.", col)
                continue
            X[col] = X[col].clip(upper=bound)
        return X


# ---------------------------------------------------------------------------
# 3. AgeValidator
# ---------------------------------------------------------------------------

class AgeValidator(BaseEstimator, TransformerMixin):
    """Replace biologically implausible age values (< ``min_age``) with the
    training-median age.

    Parameters
    ----------
    column : str, default ``"age"``
        Column name containing age values.
    min_age : int, default 18
        Minimum valid age; values strictly below this are treated as invalid.

    Attributes
    ----------
    median_age_ : float
        Median age computed from the training data on valid records (age ≥ min_age).
    """

    def __init__(self, column: str = "age", min_age: int = 18) -> None:
        self.column = column
        self.min_age = min_age

    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y=None) -> AgeValidator:
        """Compute median of valid-age records on training data.

        Args:
            X: Training feature DataFrame.
            y: Ignored.

        Returns:
            Self.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"AgeValidator expects a pandas DataFrame, got {type(X)}")
        if self.column not in X.columns:
            raise ValueError(f"AgeValidator: column '{self.column}' not found in X.")

        valid_mask = X[self.column] >= self.min_age
        self.median_age_: float = float(X.loc[valid_mask, self.column].median())
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.array(X.columns.tolist())

        n_invalid = int((~valid_mask).sum())
        logger.info(
            "AgeValidator fitted: median_age=%.1f, invalid_records_in_train=%d",
            self.median_age_, n_invalid,
        )
        return self

    # ------------------------------------------------------------------
    def transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """Replace invalid ages with training-median age.

        Args:
            X: Feature DataFrame.
            y: Ignored.

        Returns:
            DataFrame with invalid age values replaced by ``median_age_``.
        """
        check_is_fitted(self, "median_age_")
        X = X.copy()
        invalid_mask = X[self.column] < self.min_age
        n_invalid = int(invalid_mask.sum())
        if n_invalid:
            logger.debug("AgeValidator.transform: replacing %d invalid age(s) with %.1f.", n_invalid, self.median_age_)
        X.loc[invalid_mask, self.column] = self.median_age_
        return X


# ---------------------------------------------------------------------------
# 4. FeatureEngineer
# ---------------------------------------------------------------------------

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-informed engineered features for credit risk modeling.

    Engineered features (all computed after sentinel handling and capping):

    * ``TotalPastDue``      – sum of the three past-due count columns (post-sentinel, NaN → 0)
    * ``HasPastDue``        – binary flag: 1 if ``TotalPastDue > 0``
    * ``HasMissingIncome``  – binary flag: 1 if ``MonthlyIncome`` was NaN in the raw input
    * ``IncomePerDependent``– ``MonthlyIncome / (NumberOfDependents + 1)``, proxy for
                              household financial pressure; NaN income → NaN output
    * ``DebtToIncomeProxy`` – ``DebtRatio / (MonthlyIncome + 1)``, multiplicative debt
                              burden index; NaN income → large value via fallback 0 income

    Parameters
    ----------
    past_due_cols : list of str
        The three delinquency count columns.
    income_col : str
        Column name for monthly income.
    dependents_col : str
        Column name for number of dependents.
    debt_ratio_col : str
        Column name for debt ratio.

    Notes
    -----
    This transformer is *stateless* – ``fit`` only validates presence of required
    columns.  Safe to apply to any split.
    """

    _PAST_DUE_COLS_DEFAULT: list[str] = [
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
        "NumberOfTime60-89DaysPastDueNotWorse",
    ]

    def __init__(
        self,
        past_due_cols: list[str] | None = None,
        income_col: str = "MonthlyIncome",
        dependents_col: str = "NumberOfDependents",
        debt_ratio_col: str = "DebtRatio",
    ) -> None:
        self.past_due_cols = past_due_cols
        self.income_col = income_col
        self.dependents_col = dependents_col
        self.debt_ratio_col = debt_ratio_col

    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y=None) -> FeatureEngineer:
        """Validate required columns exist.

        Args:
            X: Input feature DataFrame.
            y: Ignored.

        Returns:
            Self.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"FeatureEngineer expects a pandas DataFrame, got {type(X)}")

        self._past_due_cols = self.past_due_cols if self.past_due_cols is not None else self._PAST_DUE_COLS_DEFAULT

        required = set(self._past_due_cols) | {self.income_col, self.dependents_col, self.debt_ratio_col}
        missing = required - set(X.columns)
        if missing:
            raise ValueError(f"FeatureEngineer: required columns missing from X: {missing}")

        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.array(X.columns.tolist())
        logger.debug("FeatureEngineer fitted on %d rows.", len(X))
        return self

    # ------------------------------------------------------------------
    def transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """Compute and append engineered features.

        Args:
            X: Feature DataFrame (post-sentinel-handling, post-capping).
            y: Ignored.

        Returns:
            DataFrame with all original columns plus engineered additions.
        """
        check_is_fitted(self, "n_features_in_")
        X = X.copy()

        # HasMissingIncome FIRST (before any downstream imputation fills the gap)
        X["HasMissingIncome"] = X[self.income_col].isna().astype(np.int8)

        # TotalPastDue: treat NaN (from sentinel replacement) as 0 for summing
        past_due_data = X[self._past_due_cols].fillna(0)
        X["TotalPastDue"] = past_due_data.sum(axis=1).astype(float)

        # HasPastDue binary flag
        X["HasPastDue"] = (X["TotalPastDue"] > 0).astype(np.int8)

        # IncomePerDependent: NaN income → NaN output (propagated)
        X["IncomePerDependent"] = X[self.income_col] / (X[self.dependents_col].fillna(0) + 1.0)

        # DebtToIncomeProxy: fill missing income with 0 → very high ratio (conservative)
        income_filled = X[self.income_col].fillna(0)
        X["DebtToIncomeProxy"] = X[self.debt_ratio_col] / (income_filled + 1.0)

        logger.debug("FeatureEngineer.transform: engineered 5 features for %d rows.", len(X))
        return X


# ---------------------------------------------------------------------------
# 5. Log1pTransformer
# ---------------------------------------------------------------------------

class Log1pTransformer(BaseEstimator, TransformerMixin):
    """Apply ``numpy.log1p`` to specified columns to reduce right-skewness.

    Columns must be non-negative after upstream capping.  Any NaN values are
    propagated unchanged so that downstream imputers can handle them.

    Parameters
    ----------
    columns : list of str
        Columns to transform with ``log1p``.
    """

    def __init__(self, columns: list[str] | None = None) -> None:
        self.columns = columns

    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y=None) -> Log1pTransformer:
        """Validate input columns.

        Args:
            X: Training DataFrame.
            y: Ignored.

        Returns:
            Self.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"Log1pTransformer expects a pandas DataFrame, got {type(X)}")

        self._columns = self.columns if self.columns is not None else []
        missing = [c for c in self._columns if c not in X.columns]
        if missing:
            raise ValueError(f"Log1pTransformer: columns not found in X: {missing}")

        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.array(X.columns.tolist())
        logger.debug("Log1pTransformer fitted on columns: %s", self._columns)
        return self

    # ------------------------------------------------------------------
    def transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """Apply log1p to specified columns.

        Args:
            X: Feature DataFrame.
            y: Ignored.

        Returns:
            DataFrame with log1p applied to target columns.
        """
        check_is_fitted(self, "n_features_in_")
        X = X.copy()
        for col in self._columns:
            if col not in X.columns:
                logger.warning("Log1pTransformer.transform: '%s' not found – skipping.", col)
                continue
            # Clip negatives (shouldn't occur after capping, but guards against surprises)
            X[col] = np.log1p(X[col].clip(lower=0))
        return X
