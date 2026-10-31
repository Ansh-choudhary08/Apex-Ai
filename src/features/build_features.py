"""Build two leakage-free preprocessing pipelines and serialize them with joblib.

Two variants are built because Logistic Regression and tree ensembles have
different preprocessing needs:

* **LR preprocessor** (``preprocessor_lr``):
    - Sentinel replacement → age fix → outlier capping → feature engineering
    - log1p on skewed columns
    - Median imputation for all remaining NaN
    - StandardScaler for gradient-based convergence

* **Tree preprocessor** (``preprocessor_tree``):
    - Same sentinel → age → capping → feature engineering steps
    - XGBoost natively handles NaN, so we keep NaN for XGBoost paths
    - Random Forest cannot handle NaN, so median imputation is applied there
    - No scaling (trees are invariant to monotonic feature transforms)
    - This module therefore produces ONE tree-compatible pipeline that
      applies median imputation (which works for both RF and XGB).
      XGBoost users can optionally skip imputation at model-training time.

All fitted statistics (quantile caps, medians, age median) are derived
exclusively from the supplied training DataFrame.  The returned Pipeline
objects are immediately usable on any subsequent data partition.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.transformers import (
    AgeValidator,
    FeatureEngineer,
    Log1pTransformer,
    QuantileCapper,
    SentinelHandler,
)
from src.utils import load_config, setup_logger

logger = setup_logger("src.features.build_features")


# ---------------------------------------------------------------------------
# Column definitions (kept here for a single source of truth across builders)
# ---------------------------------------------------------------------------

SENTINEL_COLS: list[str] = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
]

OUTLIER_COLS: list[str] = [
    "RevolvingUtilizationOfUnsecuredLines",
    "DebtRatio",
]

LOG1P_COLS: list[str] = [
    "MonthlyIncome",
    "DebtRatio",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberRealEstateLoansOrLines",
    "NumberOfDependents",
]

ENGINEERED_FLAG_COLS: list[str] = [
    "HasMissingIncome",
    "HasPastDue",
    "NumberOfTime30-59DaysPastDueNotWorse__sentinel_flag",
    "NumberOfTimes90DaysLate__sentinel_flag",
    "NumberOfTime60-89DaysPastDueNotWorse__sentinel_flag",
]


# ---------------------------------------------------------------------------
# Helper: ordered sequential pipeline steps (shared preamble for both variants)
# ---------------------------------------------------------------------------

def _build_preamble_steps(config: dict[str, Any]) -> list[tuple]:
    """Return the shared early pipeline steps common to both LR and tree pipelines.

    Steps in order:
    1. SentinelHandler   – replace 96/98 with NaN and add binary sentinel flags
    2. AgeValidator      – replace biologically invalid age with training median
    3. QuantileCapper    – cap extreme outliers at training 99th percentile
    4. FeatureEngineer   – create five domain-engineered columns

    Args:
        config: Parsed project config dictionary.

    Returns:
        List of (name, transformer) tuples ready for ``Pipeline``.
    """
    dc = config.get("data_cleaning", {})
    sentinel_cols: list[str] = dc.get("sentinel_columns", SENTINEL_COLS)
    sentinel_vals: list[int] = dc.get("sentinel_values", [96, 98])
    outlier_cols: list[str] = dc.get("outlier_columns", OUTLIER_COLS)
    outlier_q: float = dc.get("outlier_quantile", 0.99)
    min_age: int = dc.get("min_age", 18)

    return [
        ("sentinel_handler", SentinelHandler(columns=sentinel_cols, sentinel_values=sentinel_vals, add_flag=True)),
        ("age_validator",    AgeValidator(column="age", min_age=min_age)),
        ("outlier_capper",   QuantileCapper(columns=outlier_cols, quantile=outlier_q)),
        ("feature_engineer", FeatureEngineer()),
    ]


# ---------------------------------------------------------------------------
# Build LR pipeline
# ---------------------------------------------------------------------------

def build_lr_preprocessor(config: dict[str, Any]) -> Pipeline:
    """Construct the Logistic Regression preprocessor pipeline.

    After the shared preamble (sentinel → age → capping → engineering):
    5. Log1pTransformer  – reduce right-skewness on income / count features
    6. SimpleImputer     – median imputation for all remaining NaN
    7. StandardScaler    – zero-mean / unit-variance scaling

    Args:
        config: Parsed project config dictionary.

    Returns:
        Unfitted sklearn Pipeline for LR preprocessing.
    """
    log1p_cols: list[str] = config.get("features", {}).get("log1p_columns", LOG1P_COLS)

    steps = _build_preamble_steps(config)
    steps += [
        ("log1p",   Log1pTransformer(columns=log1p_cols)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ]
    pipeline = Pipeline(steps=steps, verbose=False)
    logger.info("LR preprocessor pipeline constructed with %d steps.", len(steps))
    return pipeline


# ---------------------------------------------------------------------------
# Build Tree pipeline
# ---------------------------------------------------------------------------

def build_tree_preprocessor(config: dict[str, Any]) -> Pipeline:
    """Construct the tree-ensemble preprocessor pipeline (Random Forest & XGBoost).

    After the shared preamble (sentinel → age → capping → engineering):
    5. SimpleImputer (median) – RF cannot handle NaN; XGBoost can, but median
       imputation here keeps a single pipeline object for both tree models.
       The imputed values do not distort XGBoost's internal NaN handling
       because XGBoost receives them as real non-missing values.

    No log1p and no scaling: tree splits are invariant to monotone transforms
    and scale.

    Args:
        config: Parsed project config dictionary.

    Returns:
        Unfitted sklearn Pipeline for tree preprocessing.
    """
    steps = _build_preamble_steps(config)
    steps += [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    pipeline = Pipeline(steps=steps, verbose=False)
    logger.info("Tree preprocessor pipeline constructed with %d steps.", len(steps))
    return pipeline


# ---------------------------------------------------------------------------
# Fit + persist helpers
# ---------------------------------------------------------------------------

def fit_and_save_preprocessors(
    train_df: pd.DataFrame,
    config: dict[str, Any],
    target_column: str = "SeriousDlqin2yrs",
) -> tuple[Pipeline, Pipeline]:
    """Fit both preprocessor pipelines **only** on ``train_df`` and serialise
    them to disk with joblib.

    Args:
        train_df: Training partition DataFrame (including target column).
        config: Parsed project config dictionary.
        target_column: Name of the target column to exclude before fitting.

    Returns:
        Tuple of (fitted_lr_pipeline, fitted_tree_pipeline).
    """
    X_train = train_df.drop(columns=[target_column], errors="ignore")

    logger.info("Fitting LR preprocessor on %d training rows …", len(X_train))
    lr_pipe = build_lr_preprocessor(config)
    lr_pipe.fit(X_train)
    logger.info("LR preprocessor fitted successfully.")

    logger.info("Fitting tree preprocessor on %d training rows …", len(X_train))
    tree_pipe = build_tree_preprocessor(config)
    tree_pipe.fit(X_train)
    logger.info("Tree preprocessor fitted successfully.")

    # Persist
    artifacts = config.get("features", {}).get("pipeline_artifacts", {})
    lr_path = Path(artifacts.get("lr_preprocessor", "models/preprocessor_lr.joblib"))
    tree_path = Path(artifacts.get("tree_preprocessor", "models/preprocessor_tree.joblib"))

    lr_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(lr_pipe, lr_path)
    logger.info("LR preprocessor saved → %s", lr_path.resolve())

    joblib.dump(tree_pipe, tree_path)
    logger.info("Tree preprocessor saved → %s", tree_path.resolve())

    return lr_pipe, tree_pipe


def load_preprocessor(path: str | Path) -> Pipeline:
    """Load a serialised preprocessor pipeline from disk.

    Args:
        path: Filesystem path to the ``.joblib`` file.

    Returns:
        Deserialized sklearn Pipeline.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Preprocessor artifact not found at: {p.resolve()}")
    pipe: Pipeline = joblib.load(p)
    logger.info("Loaded preprocessor from %s", p.resolve())
    return pipe


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI entry point: fit and save both preprocessors using the training split."""
    parser = argparse.ArgumentParser(description="Fit and save LR and tree preprocessing pipelines.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    train_path = config["data"]["train_path"]
    target_col = config["data"]["target_column"]

    logger.info("Loading training split from: %s", train_path)
    train_df = pd.read_parquet(train_path)

    lr_pipe, tree_pipe = fit_and_save_preprocessors(train_df, config, target_col)

    # Quick sanity smoke-test on first 5 training rows
    X_sample = train_df.drop(columns=[target_col]).head(5)
    lr_out = lr_pipe.transform(X_sample)
    tree_out = tree_pipe.transform(X_sample)

    logger.info("LR output shape: %s | Tree output shape: %s", lr_out.shape, tree_out.shape)
    logger.info("Phase 2 preprocessing complete.")


if __name__ == "__main__":
    main()
