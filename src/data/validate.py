"""Data validation module for asserting schema consistency, value ranges, dtypes, and null patterns."""

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import load_config, setup_logger

logger = setup_logger("src.data.validate")

EXPECTED_COLUMNS: list[str] = [
    "SeriousDlqin2yrs",
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]


@dataclass
class DataValidationReport:
    """Detailed summary report of data validation checks."""

    is_valid: bool
    total_rows: int
    total_columns: int
    missing_counts: dict[str, int] = field(default_factory=dict)
    missing_rates: dict[str, float] = field(default_factory=dict)
    sentinel_counts: dict[str, int] = field(default_factory=dict)
    invalid_age_count: int = 0
    target_default_rate: float = 0.0
    anomalous_outliers: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def validate_schema(
    df: pd.DataFrame,
    expected_columns: list[str] | None = None,
) -> None:
    """Assert that the DataFrame contains all expected features without omission.

    Args:
        df: Input DataFrame to check.
        expected_columns: Expected column names. Defaults to EXPECTED_COLUMNS.

    Raises:
        AssertionError: If expected columns are missing.
    """
    if expected_columns is None:
        expected_columns = EXPECTED_COLUMNS

    missing_cols = set(expected_columns) - set(df.columns)
    if missing_cols:
        msg = f"Schema validation failed: Missing expected columns: {sorted(missing_cols)}"
        logger.error(msg)
        raise AssertionError(msg)
    logger.info("Schema validation passed: All %d expected columns present.", len(expected_columns))


def validate_target(
    df: pd.DataFrame,
    target_col: str = "SeriousDlqin2yrs",
) -> float:
    """Assert that target column is strictly binary and has no missing values.

    Args:
        df: Input DataFrame.
        target_col: Name of the binary target variable.

    Returns:
        Positive class default rate.

    Raises:
        AssertionError: If target is missing, contains nulls, or contains non-binary values.
    """
    if target_col not in df.columns:
        msg = f"Target validation failed: Column '{target_col}' not found in DataFrame."
        logger.error(msg)
        raise AssertionError(msg)

    target_series = df[target_col]
    null_target_count = target_series.isna().sum()
    if null_target_count > 0:
        msg = f"Target validation failed: Target '{target_col}' contains {null_target_count} nulls."
        logger.error(msg)
        raise AssertionError(msg)

    unique_vals = set(target_series.dropna().unique())
    if not unique_vals.issubset({0, 1}):
        msg = f"Target validation failed: Non-binary target values detected: {unique_vals}"
        logger.error(msg)
        raise AssertionError(msg)

    default_rate = float(target_series.mean())
    logger.info("Target validation passed: Binary {0, 1}, default rate = %.4f", default_rate)
    return default_rate


def validate_nulls(
    df: pd.DataFrame,
    allowed_missing_cols: list[str] | None = None,
) -> dict[str, int]:
    """Assert that missing values only appear in explicitly allowed columns.

    Args:
        df: Input DataFrame.
        allowed_missing_cols: List of column names where nulls are permitted.

    Returns:
        Dictionary mapping column names to missing value counts.

    Raises:
        AssertionError: If unexpected columns contain null values.
    """
    if allowed_missing_cols is None:
        allowed_missing_cols = ["MonthlyIncome", "NumberOfDependents"]

    null_counts = df.isna().sum().to_dict()
    unexpected_null_cols = [
        col for col, count in null_counts.items()
        if count > 0 and col not in allowed_missing_cols
    ]

    if unexpected_null_cols:
        msg = f"Null validation failed: Unexpected nulls found in columns: {unexpected_null_cols}"
        logger.error(msg)
        raise AssertionError(msg)

    logger.info(
        "Null validation passed: Missingness restricted to allowed columns: %s",
        {col: null_counts[col] for col in allowed_missing_cols if col in null_counts},
    )
    return null_counts


def validate_dataset(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> DataValidationReport:
    """Run full validation suite on the loan dataset and return structured report.

    Args:
        df: Input DataFrame.
        config: Optional configuration dictionary.

    Returns:
        DataValidationReport containing validation findings.

    Raises:
        AssertionError: If critical schema or integrity violations are encountered.
    """
    logger.info("Initiating dataset validation suite...")
    total_rows, total_cols = df.shape
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Schema check
    validate_schema(df, EXPECTED_COLUMNS)

    # 2. Target check
    target_col = "SeriousDlqin2yrs"
    if config and "data" in config:
        target_col = config["data"].get("target_column", target_col)
    default_rate = validate_target(df, target_col)

    # 3. Missingness check
    null_counts = validate_nulls(df, ["MonthlyIncome", "NumberOfDependents"])
    missing_rates = {col: count / total_rows for col, count in null_counts.items() if count > 0}

    # 4. Check sentinel values in past-due tracking features
    sentinel_cols = [
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
        "NumberOfTime60-89DaysPastDueNotWorse",
    ]
    sentinel_counts: dict[str, int] = {}
    for col in sentinel_cols:
        if col in df.columns:
            count = int(df[col].isin([96, 98]).sum())
            sentinel_counts[col] = count
            if count > 0:
                warnings.append(f"Column '{col}' contains {count} sentinel values (96 or 98).")

    # 5. Check age range anomalies
    min_age = 18
    if config and "data_cleaning" in config:
        min_age = config["data_cleaning"].get("min_age", min_age)

    invalid_age_count = int((df["age"] < min_age).sum())
    if invalid_age_count > 0:
        warnings.append(
            f"Detected {invalid_age_count} records with age < {min_age} (e.g. age=0). Must be handled in pipeline."
        )

    # 6. Check extreme outliers
    anomalous_outliers: dict[str, int] = {}
    if "RevolvingUtilizationOfUnsecuredLines" in df.columns:
        util_outliers = int((df["RevolvingUtilizationOfUnsecuredLines"] > 10.0).sum())
        anomalous_outliers["RevolvingUtilizationOfUnsecuredLines_gt_10"] = util_outliers
        if util_outliers > 0:
            warnings.append(f"Detected {util_outliers} records with RevolvingUtilization > 1000%.")

    if "DebtRatio" in df.columns:
        debt_outliers = int((df["DebtRatio"] > 100.0).sum())
        anomalous_outliers["DebtRatio_gt_100"] = debt_outliers
        if debt_outliers > 0:
            warnings.append(f"Detected {debt_outliers} records with DebtRatio > 100.")

    report = DataValidationReport(
        is_valid=len(errors) == 0,
        total_rows=total_rows,
        total_columns=total_cols,
        missing_counts=null_counts,
        missing_rates=missing_rates,
        sentinel_counts=sentinel_counts,
        invalid_age_count=invalid_age_count,
        target_default_rate=default_rate,
        anomalous_outliers=anomalous_outliers,
        warnings=warnings,
        errors=errors,
    )

    logger.info(
        "Validation complete. Rows: %d, Missing columns: %s, Sentinel counts: %s, Invalid ages: %d",
        total_rows,
        list(missing_rates.keys()),
        sentinel_counts,
        invalid_age_count,
    )
    for warning in warnings:
        logger.warning("Data Check Warning: %s", warning)

    return report


def main() -> None:
    """CLI entry point for data validation."""
    parser = argparse.ArgumentParser(description="Validate schema and integrity of interim dataset.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to project YAML configuration.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    interim_path = config["data"].get(
        "interim_path",
        Path(config["data"]["interim_dir"]) / "cs_training.parquet",
    )

    logger.info("Loading interim dataset for validation from: %s", interim_path)
    df = pd.read_parquet(interim_path)
    report = validate_dataset(df, config)

    print("\n" + "=" * 50)
    print("DATA VALIDATION SUMMARY")
    print("=" * 50)
    print(f"Total Rows:          {report.total_rows:,}")
    print(f"Total Columns:       {report.total_columns}")
    print(f"Default Rate:        {report.target_default_rate:.4%}")
    print(f"Invalid Age (<18):   {report.invalid_age_count}")
    print(f"Missing Values:      {report.missing_rates}")
    print(f"Sentinel Counts:     {report.sentinel_counts}")
    print(f"Outlier Counts:      {report.anomalous_outliers}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
