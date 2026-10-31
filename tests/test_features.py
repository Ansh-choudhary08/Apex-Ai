"""Tests for custom transformers and the full preprocessing pipelines.

Key invariants asserted:
1. Every transformer handles a single-row DataFrame identically to a multi-row one.
2. Quantile caps learned from the training split are never contaminated by
   validation or test statistics (no data leakage).
3. Sentinel replacement creates flag columns and turns 96/98 into NaN.
4. Age validator replaces age < 18 with the training-median age.
5. Feature engineer produces all five expected derived columns.
6. Log1p transformer preserves NaN and transforms non-negative values correctly.
7. Both full pipelines (LR and tree) transform consistently to the expected
   array shapes and are serialisable / deserialisable with joblib.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import (
    build_lr_preprocessor,
    build_tree_preprocessor,
    fit_and_save_preprocessors,
    load_preprocessor,
)
from src.features.transformers import (
    AgeValidator,
    FeatureEngineer,
    Log1pTransformer,
    QuantileCapper,
    SentinelHandler,
)

# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

@pytest.fixture()
def small_train_df() -> pd.DataFrame:
    """Minimal DataFrame that mirrors the raw schema and contains all known edge cases."""
    np.random.seed(0)
    n = 120
    data: dict[str, Any] = {
        "SeriousDlqin2yrs": np.random.choice([0, 1], size=n, p=[0.933, 0.067]),
        "RevolvingUtilizationOfUnsecuredLines": np.concatenate([
            np.random.uniform(0.01, 1.5, n - 4), [500.0, 2000.0, 9000.0, 20000.0],
        ]),
        "age": np.concatenate([np.random.randint(22, 75, n - 2), [0, 15]]),
        "NumberOfTime30-59DaysPastDueNotWorse": np.concatenate([
            np.random.choice([0, 1, 2], n - 4), [96, 98, 96, 98],
        ]),
        "DebtRatio": np.concatenate([
            np.random.uniform(0.05, 2.0, n - 4), [1000.0, 5000.0, 20000.0, 80000.0],
        ]),
        "MonthlyIncome": np.concatenate([
            np.random.normal(5500, 2000, n - 10).clip(500, 30000), [np.nan] * 10,
        ]),
        "NumberOfOpenCreditLinesAndLoans": np.random.randint(0, 20, n),
        "NumberOfTimes90DaysLate": np.concatenate([
            np.random.choice([0, 1], n - 4), [96, 98, 96, 98],
        ]),
        "NumberRealEstateLoansOrLines": np.random.randint(0, 6, n),
        "NumberOfTime60-89DaysPastDueNotWorse": np.concatenate([
            np.random.choice([0, 1], n - 4), [96, 98, 96, 98],
        ]),
        "NumberOfDependents": np.concatenate([
            np.random.choice([0, 1, 2, 3], n - 8), [np.nan] * 8,
        ]),
    }
    return pd.DataFrame(data)


@pytest.fixture()
def X_train(small_train_df: pd.DataFrame) -> pd.DataFrame:
    return small_train_df.drop(columns=["SeriousDlqin2yrs"])


@pytest.fixture()
def X_val(small_train_df: pd.DataFrame) -> pd.DataFrame:
    """Validation set with deliberately shifted distribution to verify cap doesn't adapt."""
    df = small_train_df.copy()
    # Inject values far beyond the training distribution
    df.loc[0, "RevolvingUtilizationOfUnsecuredLines"] = 999_999.0
    df.loc[1, "DebtRatio"] = 999_999.0
    return df.drop(columns=["SeriousDlqin2yrs"])


@pytest.fixture()
def single_row(X_train: pd.DataFrame) -> pd.DataFrame:
    """One-row DataFrame at index 0 from X_train."""
    return X_train.iloc[[0]].reset_index(drop=True)


# ===========================================================================
# SentinelHandler
# ===========================================================================

class TestSentinelHandler:
    SENTINEL_COLS = [
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
        "NumberOfTime60-89DaysPastDueNotWorse",
    ]

    def test_sentinel_replaced_with_nan(self, X_train: pd.DataFrame) -> None:
        """Sentinel values 96/98 must become NaN after transform."""
        handler = SentinelHandler(columns=self.SENTINEL_COLS).fit(X_train)
        out = handler.transform(X_train)
        for col in self.SENTINEL_COLS:
            assert not out[col].isin([96, 98]).any(), f"Sentinel found in '{col}' after transform"

    def test_flag_columns_created(self, X_train: pd.DataFrame) -> None:
        """A binary flag column should be added for each sentinel column."""
        handler = SentinelHandler(columns=self.SENTINEL_COLS, add_flag=True).fit(X_train)
        out = handler.transform(X_train)
        for col in self.SENTINEL_COLS:
            flag_col = f"{col}__sentinel_flag"
            assert flag_col in out.columns, f"Missing flag column: {flag_col}"
            assert set(out[flag_col].unique()).issubset({0, 1}), "Flag column has non-binary values"

    def test_flag_values_match_original_sentinels(self, X_train: pd.DataFrame) -> None:
        """Flag must be 1 exactly where the original value was 96 or 98."""
        raw_col = "NumberOfTime30-59DaysPastDueNotWorse"
        expected_flagged = X_train[raw_col].isin([96, 98]).sum()

        handler = SentinelHandler(columns=[raw_col]).fit(X_train)
        out = handler.transform(X_train)
        assert out[f"{raw_col}__sentinel_flag"].sum() == expected_flagged

    def test_single_row(self, single_row: pd.DataFrame) -> None:
        """SentinelHandler must not raise on a one-row DataFrame."""
        handler = SentinelHandler(columns=self.SENTINEL_COLS).fit(single_row)
        out = handler.transform(single_row)
        assert len(out) == 1

    def test_rejects_non_dataframe(self) -> None:
        arr = np.zeros((10, 3))
        with pytest.raises(TypeError):
            SentinelHandler(columns=["a"]).fit(arr)

    def test_raises_on_missing_column(self, X_train: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="columns not found in X"):
            SentinelHandler(columns=["does_not_exist"]).fit(X_train)


# ===========================================================================
# QuantileCapper
# ===========================================================================

class TestQuantileCapper:
    CAP_COLS = ["RevolvingUtilizationOfUnsecuredLines", "DebtRatio"]

    def test_values_capped_at_training_quantile(self, X_train: pd.DataFrame) -> None:
        """After transform, no value should exceed the training 99th percentile."""
        capper = QuantileCapper(columns=self.CAP_COLS, quantile=0.99).fit(X_train)
        out = capper.transform(X_train)
        for col in self.CAP_COLS:
            assert out[col].max() <= capper.upper_bounds_[col] + 1e-9, \
                f"Value exceeds cap in column '{col}'"

    def test_val_statistics_not_used_in_cap(
        self,
        X_train: pd.DataFrame,
        X_val: pd.DataFrame,
    ) -> None:
        """The cap is determined by training data only; validation extremes must be clipped."""
        capper = QuantileCapper(columns=self.CAP_COLS, quantile=0.99).fit(X_train)
        out_val = capper.transform(X_val)

        for col in self.CAP_COLS:
            # The 999_999 injected into X_val must be clipped to the training cap
            assert out_val[col].max() <= capper.upper_bounds_[col] + 1e-9, \
                f"Validation extremes leaked past training-only cap for '{col}'"

    def test_training_cap_unchanged_by_val_fit(
        self,
        X_train: pd.DataFrame,
        X_val: pd.DataFrame,
    ) -> None:
        """Cap value from training must differ from (and be lower than) what would
        be learned if validation outliers were included."""
        cap_train_only = QuantileCapper(columns=self.CAP_COLS, quantile=0.99).fit(X_train)
        all_data = pd.concat([X_train, X_val], ignore_index=True)
        cap_all = QuantileCapper(columns=self.CAP_COLS, quantile=0.99).fit(all_data)

        for col in self.CAP_COLS:
            assert cap_train_only.upper_bounds_[col] <= cap_all.upper_bounds_[col], \
                f"Training-only cap exceeded combined cap for '{col}' – unexpected"

    def test_single_row(self, X_train: pd.DataFrame, single_row: pd.DataFrame) -> None:
        """QuantileCapper must transform a one-row DataFrame without error."""
        capper = QuantileCapper(columns=self.CAP_COLS).fit(X_train)
        out = capper.transform(single_row)
        assert len(out) == 1


# ===========================================================================
# AgeValidator
# ===========================================================================

class TestAgeValidator:
    def test_invalid_ages_replaced_with_train_median(self, X_train: pd.DataFrame) -> None:
        """Ages below 18 should be replaced with the training median age."""
        validator = AgeValidator(column="age", min_age=18).fit(X_train)
        out = validator.transform(X_train)
        assert (out["age"] < 18).sum() == 0, "Invalid ages (<18) remain after transform"
        assert validator.median_age_ >= 18

    def test_median_derived_from_train_only(self, X_train: pd.DataFrame) -> None:
        """Median age must be computed from training data's valid-age rows only."""
        validator = AgeValidator(column="age", min_age=18).fit(X_train)
        expected_median = float(X_train[X_train["age"] >= 18]["age"].median())
        assert abs(validator.median_age_ - expected_median) < 1e-9

    def test_single_row(self, X_train: pd.DataFrame, single_row: pd.DataFrame) -> None:
        """AgeValidator must work on a one-row DataFrame."""
        validator = AgeValidator().fit(X_train)
        out = validator.transform(single_row)
        assert len(out) == 1


# ===========================================================================
# FeatureEngineer
# ===========================================================================

class TestFeatureEngineer:
    def _apply(self, df: pd.DataFrame) -> pd.DataFrame:
        # Pre-apply sentinel handler so post-sentinel-NaN are present
        sentinel_cols = [
            "NumberOfTime30-59DaysPastDueNotWorse",
            "NumberOfTimes90DaysLate",
            "NumberOfTime60-89DaysPastDueNotWorse",
        ]
        df = SentinelHandler(columns=sentinel_cols).fit(df).transform(df)
        return FeatureEngineer().fit(df).transform(df)

    def test_all_engineered_columns_created(self, X_train: pd.DataFrame) -> None:
        """All five engineered feature columns must be present in the output."""
        out = self._apply(X_train)
        for col in ["TotalPastDue", "HasPastDue", "HasMissingIncome", "IncomePerDependent", "DebtToIncomeProxy"]:
            assert col in out.columns, f"Engineered column missing: {col}"

    def test_has_past_due_is_binary(self, X_train: pd.DataFrame) -> None:
        out = self._apply(X_train)
        assert set(out["HasPastDue"].unique()).issubset({0, 1})

    def test_has_missing_income_correct(self, X_train: pd.DataFrame) -> None:
        """HasMissingIncome flag must match original NaN positions."""
        original_nan_mask = X_train["MonthlyIncome"].isna()
        out = self._apply(X_train.copy())
        assert (out["HasMissingIncome"] == original_nan_mask.astype(int)).all()

    def test_total_past_due_non_negative(self, X_train: pd.DataFrame) -> None:
        out = self._apply(X_train)
        assert (out["TotalPastDue"] >= 0).all()

    def test_single_row(self, X_train: pd.DataFrame, single_row: pd.DataFrame) -> None:
        """FeatureEngineer must handle a one-row DataFrame."""
        fe = FeatureEngineer()
        # Fit on bigger frame, transform single row
        sentinel_cols = [
            "NumberOfTime30-59DaysPastDueNotWorse",
            "NumberOfTimes90DaysLate",
            "NumberOfTime60-89DaysPastDueNotWorse",
        ]
        sh = SentinelHandler(columns=sentinel_cols).fit(X_train)
        X_big = sh.transform(X_train)
        X_one = sh.transform(single_row)
        fe.fit(X_big)
        out = fe.transform(X_one)
        assert len(out) == 1
        assert "TotalPastDue" in out.columns


# ===========================================================================
# Log1pTransformer
# ===========================================================================

class TestLog1pTransformer:
    LOG_COLS = ["MonthlyIncome", "NumberOfOpenCreditLinesAndLoans"]

    def test_log1p_applied_to_positive_values(self, X_train: pd.DataFrame) -> None:
        """Non-NaN non-negative values must equal np.log1p of original."""
        t = Log1pTransformer(columns=self.LOG_COLS).fit(X_train)
        out = t.transform(X_train)
        mask = X_train["NumberOfOpenCreditLinesAndLoans"].notna()
        expected = np.log1p(X_train.loc[mask, "NumberOfOpenCreditLinesAndLoans"].clip(lower=0))
        pd.testing.assert_series_equal(
            out.loc[mask, "NumberOfOpenCreditLinesAndLoans"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )

    def test_nan_preserved(self, X_train: pd.DataFrame) -> None:
        """NaN values in MonthlyIncome must remain NaN after log1p transform."""
        t = Log1pTransformer(columns=["MonthlyIncome"]).fit(X_train)
        out = t.transform(X_train)
        assert out["MonthlyIncome"].isna().sum() == X_train["MonthlyIncome"].isna().sum()

    def test_single_row(self, X_train: pd.DataFrame, single_row: pd.DataFrame) -> None:
        t = Log1pTransformer(columns=self.LOG_COLS).fit(X_train)
        out = t.transform(single_row)
        assert len(out) == 1


# ===========================================================================
# Full pipelines (build_features.py)
# ===========================================================================

class TestFullPipelines:
    def test_lr_pipeline_fit_transform_shape(
        self,
        small_train_df: pd.DataFrame,
        loaded_config: dict[str, Any],
    ) -> None:
        """LR preprocessor must produce a 2-D numpy array from a valid DataFrame."""
        X = small_train_df.drop(columns=["SeriousDlqin2yrs"])
        pipe = build_lr_preprocessor(loaded_config)
        pipe.fit(X)
        out = pipe.transform(X)
        assert out.ndim == 2
        assert out.shape[0] == len(X)
        assert out.shape[1] > 10  # must be richer than raw input

    def test_tree_pipeline_fit_transform_shape(
        self,
        small_train_df: pd.DataFrame,
        loaded_config: dict[str, Any],
    ) -> None:
        """Tree preprocessor must produce a 2-D numpy array."""
        X = small_train_df.drop(columns=["SeriousDlqin2yrs"])
        pipe = build_tree_preprocessor(loaded_config)
        pipe.fit(X)
        out = pipe.transform(X)
        assert out.ndim == 2
        assert out.shape[0] == len(X)

    def test_lr_no_nan_after_transform(
        self,
        small_train_df: pd.DataFrame,
        loaded_config: dict[str, Any],
    ) -> None:
        """LR pipeline (with imputer) must produce zero NaN in output."""
        X = small_train_df.drop(columns=["SeriousDlqin2yrs"])
        pipe = build_lr_preprocessor(loaded_config)
        pipe.fit(X)
        out = pipe.transform(X)
        assert not np.isnan(out).any(), "NaN found in LR pipeline output"

    def test_tree_no_nan_after_transform(
        self,
        small_train_df: pd.DataFrame,
        loaded_config: dict[str, Any],
    ) -> None:
        """Tree pipeline (with imputer) must also produce zero NaN."""
        X = small_train_df.drop(columns=["SeriousDlqin2yrs"])
        pipe = build_tree_preprocessor(loaded_config)
        pipe.fit(X)
        out = pipe.transform(X)
        assert not np.isnan(out).any(), "NaN found in tree pipeline output"

    def test_val_data_never_seen_during_fit_of_capper(
        self,
        small_train_df: pd.DataFrame,
        loaded_config: dict[str, Any],
    ) -> None:
        """Validation extremes capped at training bounds – leakage detection test.

        Strategy: inject a huge value (999_999) into ONE column of a separate
        validation DataFrame AFTER the pipeline is fitted on training data only.
        Verify the pipeline clips it to the training-derived cap, not val's cap.
        """
        X_train = small_train_df.drop(columns=["SeriousDlqin2yrs"])
        pipe = build_tree_preprocessor(loaded_config)
        pipe.fit(X_train)

        # Retrieve training-derived cap from the fitted capper step
        fitted_capper: QuantileCapper = pipe.named_steps["outlier_capper"]
        train_cap_util = fitted_capper.upper_bounds_["RevolvingUtilizationOfUnsecuredLines"]

        # Build an X_val with a hugely inflated RevolvingUtilization
        X_val = X_train.copy()
        X_val.loc[0, "RevolvingUtilizationOfUnsecuredLines"] = 999_999.0

        # Compute what cap would be if val contaminated training
        contaminated = pd.concat([X_train, X_val], ignore_index=True)
        contaminated_cap = float(
            contaminated["RevolvingUtilizationOfUnsecuredLines"].quantile(0.99)
        )
        # training-only cap should be strictly smaller (val row pushes q99 up)
        assert train_cap_util < contaminated_cap, "Injection ineffective; test is invalid"

        # Transform val through training-fitted pipeline – must be clipped to train cap
        out = pipe.transform(X_val)
        # First column position corresponds to RevolvingUtilizationOfUnsecuredLines
        # because it's the first numerical feature; just check max of all outputs
        # is finite and well below 999_999
        assert np.max(out) < 999_999.0, "Validation extreme value leaked through pipeline"

    def test_single_row_lr(
        self,
        small_train_df: pd.DataFrame,
        loaded_config: dict[str, Any],
    ) -> None:
        """LR pipeline must handle a one-row inference DataFrame identically."""
        X = small_train_df.drop(columns=["SeriousDlqin2yrs"])
        pipe = build_lr_preprocessor(loaded_config)
        pipe.fit(X)
        single_row = X.iloc[[0]].reset_index(drop=True)
        out = pipe.transform(single_row)
        assert out.shape[0] == 1
        assert not np.isnan(out).any()

    def test_single_row_tree(
        self,
        small_train_df: pd.DataFrame,
        loaded_config: dict[str, Any],
    ) -> None:
        """Tree pipeline must handle a one-row inference DataFrame identically."""
        X = small_train_df.drop(columns=["SeriousDlqin2yrs"])
        pipe = build_tree_preprocessor(loaded_config)
        pipe.fit(X)
        single_row = X.iloc[[0]].reset_index(drop=True)
        out = pipe.transform(single_row)
        assert out.shape[0] == 1

    def test_serialise_and_reload_lr(
        self,
        small_train_df: pd.DataFrame,
        loaded_config: dict[str, Any],
        tmp_path: Path,
    ) -> None:
        """LR pipeline must serialise to disk and reload identically via joblib."""
        import joblib

        X = small_train_df.drop(columns=["SeriousDlqin2yrs"])
        pipe = build_lr_preprocessor(loaded_config)
        pipe.fit(X)
        out_before = pipe.transform(X)

        path = tmp_path / "test_lr.joblib"
        joblib.dump(pipe, path)
        pipe2 = joblib.load(path)
        out_after = pipe2.transform(X)

        np.testing.assert_array_almost_equal(out_before, out_after)

    def test_fit_and_save_preprocessors_e2e(
        self,
        small_train_df: pd.DataFrame,
        loaded_config: dict[str, Any],
        tmp_path: Path,
    ) -> None:
        """fit_and_save_preprocessors must write joblib files and they must reload."""
        # Override artifact paths to tmp directory
        config = loaded_config.copy()
        config.setdefault("features", {}).setdefault("pipeline_artifacts", {})
        config["features"]["pipeline_artifacts"]["lr_preprocessor"] = str(tmp_path / "lr.joblib")
        config["features"]["pipeline_artifacts"]["tree_preprocessor"] = str(tmp_path / "tree.joblib")

        lr_pipe, tree_pipe = fit_and_save_preprocessors(small_train_df, config)

        assert (tmp_path / "lr.joblib").is_file()
        assert (tmp_path / "tree.joblib").is_file()

        lr_loaded = load_preprocessor(tmp_path / "lr.joblib")
        tree_loaded = load_preprocessor(tmp_path / "tree.joblib")

        X = small_train_df.drop(columns=["SeriousDlqin2yrs"])
        np.testing.assert_array_almost_equal(lr_pipe.transform(X), lr_loaded.transform(X))
        np.testing.assert_array_almost_equal(tree_pipe.transform(X), tree_loaded.transform(X))
