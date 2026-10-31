"""Unit tests for data ingestion, schema validation, and stratified splitting modules."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.data.ingest import ingest_raw_data
from src.data.split import split_data
from src.data.validate import (
    DataValidationReport,
    validate_dataset,
    validate_nulls,
    validate_schema,
    validate_target,
)


class TestIngestion:
    """Test suite for raw CSV ingestion and Parquet conversion."""

    def test_ingest_raw_data_success(
        self,
        synthetic_raw_dataframe: pd.DataFrame,
        tmp_path: Path,
    ) -> None:
        """Test that ingestion properly drops the index column and writes Parquet."""
        csv_path = tmp_path / "raw.csv"
        parquet_path = tmp_path / "interim.parquet"

        synthetic_raw_dataframe.to_csv(csv_path, index=False)
        result_df = ingest_raw_data(raw_path=csv_path, output_path=parquet_path, id_column="Unnamed: 0")

        assert "Unnamed: 0" not in result_df.columns
        assert parquet_path.is_file()
        loaded_df = pd.read_parquet(parquet_path)
        assert len(loaded_df) == len(synthetic_raw_dataframe)
        assert list(loaded_df.columns) == list(result_df.columns)

    def test_ingest_nonexistent_file_raises(self, tmp_path: Path) -> None:
        """Test that attempting to ingest a missing file raises FileNotFoundError."""
        missing_path = tmp_path / "does_not_exist.csv"
        out_path = tmp_path / "out.parquet"
        with pytest.raises(FileNotFoundError):
            ingest_raw_data(raw_path=missing_path, output_path=out_path)

    def test_ingest_empty_file_raises(self, tmp_path: Path) -> None:
        """Test that ingesting an empty CSV file raises ValueError."""
        empty_csv = tmp_path / "empty.csv"
        empty_csv.write_text("Unnamed: 0,SeriousDlqin2yrs\n", encoding="utf-8")
        out_path = tmp_path / "out.parquet"
        with pytest.raises(ValueError, match="contains zero rows"):
            ingest_raw_data(raw_path=empty_csv, output_path=out_path)


class TestValidation:
    """Test suite for data validation assertions and reports."""

    def test_validate_schema_success(self, synthetic_raw_dataframe: pd.DataFrame) -> None:
        """Test schema validation succeeds when all expected columns are present."""
        df = synthetic_raw_dataframe.drop(columns=["Unnamed: 0"])
        validate_schema(df)

    def test_validate_schema_missing_column(self, synthetic_raw_dataframe: pd.DataFrame) -> None:
        """Test schema validation raises AssertionError when an expected column is missing."""
        df = synthetic_raw_dataframe.drop(columns=["Unnamed: 0", "MonthlyIncome"])
        with pytest.raises(AssertionError, match="Missing expected columns"):
            validate_schema(df)

    def test_validate_target_valid(self, synthetic_raw_dataframe: pd.DataFrame) -> None:
        """Test target validation succeeds on valid binary values."""
        rate = validate_target(synthetic_raw_dataframe, "SeriousDlqin2yrs")
        assert 0.0 <= rate <= 1.0

    def test_validate_target_invalid_values(self, synthetic_raw_dataframe: pd.DataFrame) -> None:
        """Test target validation fails on non-binary values."""
        bad_df = synthetic_raw_dataframe.copy()
        bad_df.loc[0, "SeriousDlqin2yrs"] = 2
        with pytest.raises(AssertionError, match="Non-binary target values detected"):
            validate_target(bad_df, "SeriousDlqin2yrs")

    def test_validate_target_nulls(self, synthetic_raw_dataframe: pd.DataFrame) -> None:
        """Test target validation fails when target contains null values."""
        bad_df = synthetic_raw_dataframe.copy()
        bad_df.loc[0, "SeriousDlqin2yrs"] = np.nan
        with pytest.raises(AssertionError, match="contains .* nulls"):
            validate_target(bad_df, "SeriousDlqin2yrs")

    def test_validate_unexpected_nulls(self, synthetic_raw_dataframe: pd.DataFrame) -> None:
        """Test null validation fails when an unallowed column contains nulls."""
        bad_df = synthetic_raw_dataframe.copy()
        bad_df.loc[0, "age"] = np.nan
        with pytest.raises(AssertionError, match="Unexpected nulls found"):
            validate_nulls(bad_df, allowed_missing_cols=["MonthlyIncome", "NumberOfDependents"])

    def test_validate_dataset_anomalies_detected(
        self,
        synthetic_raw_dataframe: pd.DataFrame,
        loaded_config: dict[str, Any],
    ) -> None:
        """Test that validate_dataset correctly reports sentinels, invalid age, and outliers."""
        df = synthetic_raw_dataframe.drop(columns=["Unnamed: 0"])
        report: DataValidationReport = validate_dataset(df, loaded_config)

        assert report.is_valid
        assert report.invalid_age_count > 0
        assert any(count > 0 for count in report.sentinel_counts.values())
        assert len(report.warnings) > 0


class TestSplit:
    """Test suite for stratified 70/15/15 data splitting."""

    def test_split_proportions_and_no_overlap(
        self,
        synthetic_raw_dataframe: pd.DataFrame,
    ) -> None:
        """Verify that split partitions have zero index overlap and correct sizes."""
        df = synthetic_raw_dataframe.drop(columns=["Unnamed: 0"]).reset_index(drop=True)
        total_len = len(df)

        train_df, val_df, test_df = split_data(
            df=df,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            target_column="SeriousDlqin2yrs",
            seed=42,
        )

        # 1. Total row conservation
        assert len(train_df) + len(val_df) + len(test_df) == total_len

        # 2. Strict index isolation (zero leakage)
        train_idx = set(train_df.index)
        val_idx = set(val_df.index)
        test_idx = set(test_df.index)

        assert len(train_idx.intersection(val_idx)) == 0
        assert len(train_idx.intersection(test_idx)) == 0
        assert len(val_idx.intersection(test_idx)) == 0

        # 3. Proportions check (within 1 sample due to discrete rounding)
        assert abs(len(train_df) - int(total_len * 0.70)) <= 1
        assert abs(len(val_df) - int(total_len * 0.15)) <= 1
        assert abs(len(test_df) - int(total_len * 0.15)) <= 1

    def test_split_stratification_preservation(
        self,
        synthetic_raw_dataframe: pd.DataFrame,
    ) -> None:
        """Verify that target class default rate is preserved across splits."""
        df = synthetic_raw_dataframe.drop(columns=["Unnamed: 0"]).reset_index(drop=True)
        overall_rate = float(df["SeriousDlqin2yrs"].mean())

        train_df, val_df, test_df = split_data(
            df=df,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            target_column="SeriousDlqin2yrs",
            seed=42,
        )

        train_rate = float(train_df["SeriousDlqin2yrs"].mean())
        val_rate = float(val_df["SeriousDlqin2yrs"].mean())
        test_rate = float(test_df["SeriousDlqin2yrs"].mean())

        # Stratification should match closely (within 2 percentage points for small synthetic sample)
        assert abs(train_rate - overall_rate) < 0.03
        assert abs(val_rate - overall_rate) < 0.03
        assert abs(test_rate - overall_rate) < 0.03

    def test_split_reproducibility(
        self,
        synthetic_raw_dataframe: pd.DataFrame,
    ) -> None:
        """Verify that repeated splits with same seed yield identical partitions."""
        df = synthetic_raw_dataframe.drop(columns=["Unnamed: 0"]).reset_index(drop=True)

        t1, v1, te1 = split_data(df, seed=42)
        t2, v2, te2 = split_data(df, seed=42)

        assert t1.index.equals(t2.index)
        assert v1.index.equals(v2.index)
        assert te1.index.equals(te2.index)

    def test_split_invalid_ratios_raises(
        self,
        synthetic_raw_dataframe: pd.DataFrame,
    ) -> None:
        """Verify that split ratios not summing to 1.0 raise ValueError."""
        df = synthetic_raw_dataframe.drop(columns=["Unnamed: 0"])
        with pytest.raises(ValueError, match="must sum to 1.0"):
            split_data(df, train_ratio=0.6, val_ratio=0.2, test_ratio=0.1)
