"""Stratified data splitting module partitioning datasets into Train (70%), Validation (15%), and Test (15%)."""

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import load_config, set_seed, setup_logger

logger = setup_logger("src.data.split")


def split_data(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    target_column: str = "SeriousDlqin2yrs",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform a rigorous, stratified 3-way split into train, validation, and test sets.

    Guarantees:
    - Zero index or row overlap across splits.
    - Preserved class distribution across all three subsets.
    - Reproducibility via fixed random seed.

    Args:
        df: Input DataFrame to partition.
        train_ratio: Proportion for training set (default: 0.70).
        val_ratio: Proportion for validation set (default: 0.15).
        test_ratio: Proportion for held-out test set (default: 0.15).
        target_column: Column name to stratify splits on.
        seed: Random seed for deterministic partitioning.

    Returns:
        Tuple of (train_df, val_df, test_df).

    Raises:
        ValueError: If split ratios do not sum to 1.0 or target column is missing.
        AssertionError: If overlap is detected between partitions.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if not (0.999 <= total_ratio <= 1.001):
        raise ValueError(f"Split ratios must sum to 1.0, got: {total_ratio}")

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' missing from DataFrame for stratification.")

    set_seed(seed)
    total_samples = len(df)
    overall_default_rate = float(df[target_column].mean())

    logger.info(
        "Initiating stratified split on %d records (Default rate: %.4f%%) with seed=%d",
        total_samples,
        overall_default_rate * 100,
        seed,
    )

    # First split: Separate Training (e.g. 70%) from Temporary Holdout (30%)
    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df[target_column],
        random_state=seed,
        shuffle=True,
    )

    # Second split: Partition Temporary Holdout evenly into Validation and Test (15% each)
    val_share_of_temp = val_ratio / temp_ratio  # 0.15 / 0.30 = 0.50
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_share_of_temp),
        stratify=temp_df[target_column],
        random_state=seed,
        shuffle=True,
    )

    # Integrity verification 1: Row count conservation
    split_total = len(train_df) + len(val_df) + len(test_df)
    assert split_total == total_samples, f"Row count mismatch: {split_total} vs {total_samples}"

    # Integrity verification 2: Absolute index isolation (zero leakage)
    train_idx = set(train_df.index)
    val_idx = set(val_df.index)
    test_idx = set(test_df.index)

    overlap_train_val = train_idx.intersection(val_idx)
    overlap_train_test = train_idx.intersection(test_idx)
    overlap_val_test = val_idx.intersection(test_idx)

    assert not overlap_train_val, f"Index overlap detected between Train and Val: {len(overlap_train_val)}"
    assert not overlap_train_test, f"Index overlap detected between Train and Test: {len(overlap_train_test)}"
    assert not overlap_val_test, f"Index overlap detected between Val and Test: {len(overlap_val_test)}"

    # Integrity verification 3: Stratification preservation
    train_rate = float(train_df[target_column].mean())
    val_rate = float(val_df[target_column].mean())
    test_rate = float(test_df[target_column].mean())

    # Sample-size adaptive tolerance to account for integer rounding on small subsets
    strat_tolerance = max(0.015, 2.0 / min(len(train_df), len(val_df), len(test_df)))
    for name, rate in [("Train", train_rate), ("Val", val_rate), ("Test", test_rate)]:
        diff = abs(rate - overall_default_rate)
        assert diff <= strat_tolerance, (
            f"Stratification deviation too large for {name}: {rate:.4f} vs {overall_default_rate:.4f} "
            f"(tolerance: {strat_tolerance:.4f})"
        )

    logger.info(
        "Split successfully completed:\n"
        "  - Train Set:      %d rows (%.2f%%) | Defaults: %d (%.4f%%)\n"
        "  - Validation Set: %d rows (%.2f%%) | Defaults: %d (%.4f%%)\n"
        "  - Test Set:       %d rows (%.2f%%) | Defaults: %d (%.4f%%)",
        len(train_df),
        (len(train_df) / total_samples) * 100,
        int(train_df[target_column].sum()),
        train_rate * 100,
        len(val_df),
        (len(val_df) / total_samples) * 100,
        int(val_df[target_column].sum()),
        val_rate * 100,
        len(test_df),
        (len(test_df) / total_samples) * 100,
        int(test_df[target_column].sum()),
        test_rate * 100,
    )

    return train_df, val_df, test_df


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    """Save split DataFrames into processed Parquet files.

    Args:
        train_df: Training partition.
        val_df: Validation partition.
        test_df: Held-out test partition.
        config: Configuration dictionary with destination paths.
    """
    train_path = Path(config["data"]["train_path"])
    val_path = Path(config["data"]["val_path"])
    test_path = Path(config["data"]["test_path"])

    train_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Saving training split to: %s", train_path.resolve())
    train_df.to_parquet(train_path, index=False, engine="pyarrow")

    logger.info("Saving validation split to: %s", val_path.resolve())
    val_df.to_parquet(val_path, index=False, engine="pyarrow")

    logger.info("Saving held-out test split to: %s", test_path.resolve())
    test_df.to_parquet(test_path, index=False, engine="pyarrow")

    logger.info("All split partitions successfully saved.")


def main() -> None:
    """CLI entry point for stratified data splitting."""
    parser = argparse.ArgumentParser(description="Partition interim data into stratified 70/15/15 splits.")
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
    target_column = config["data"]["target_column"]
    split_ratios = config["data"]["split_ratios"]
    seed = config["reproducibility"]["seed"]

    logger.info("Loading interim dataset from: %s", interim_path)
    df = pd.read_parquet(interim_path)

    train_df, val_df, test_df = split_data(
        df=df,
        train_ratio=split_ratios["train"],
        val_ratio=split_ratios["val"],
        test_ratio=split_ratios["test"],
        target_column=target_column,
        seed=seed,
    )

    save_splits(train_df, val_df, test_df, config)


if __name__ == "__main__":
    main()
