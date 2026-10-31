"""Scaffolding and configuration verification tests."""

from pathlib import Path
from typing import Any

import pandas as pd


def test_directory_structure(project_root: Path) -> None:
    """Verify that all required project directories are created."""
    required_dirs = [
        "data/raw",
        "data/interim",
        "data/processed",
        "notebooks",
        "reports/figures",
        "models",
        "src/data",
        "src/features",
        "src/models",
        "src/explain",
        "src/monitoring",
        "src/api",
        "tests",
        "configs",
        "docker",
        ".github/workflows",
    ]
    for rel_dir in required_dirs:
        dir_path = project_root / rel_dir
        assert dir_path.is_dir(), f"Expected directory missing: {rel_dir}"


def test_config_keys_exist(loaded_config: dict[str, Any]) -> None:
    """Validate that the loaded configuration contains all necessary root and nested sections."""
    required_sections = [
        "project",
        "reproducibility",
        "data",
        "data_cleaning",
        "features",
        "models",
        "cost_evaluation",
        "explainability",
        "monitoring",
        "api",
    ]
    for section in required_sections:
        assert section in loaded_config, f"Missing config section: {section}"

    # Verify key parameters
    assert loaded_config["reproducibility"]["seed"] == 42
    assert loaded_config["data"]["target_column"] == "SeriousDlqin2yrs"
    assert loaded_config["data"]["split_ratios"]["train"] == 0.70
    assert loaded_config["data"]["split_ratios"]["val"] == 0.15
    assert loaded_config["data"]["split_ratios"]["test"] == 0.15


def test_synthetic_raw_dataframe_fixture(synthetic_raw_dataframe: pd.DataFrame) -> None:
    """Verify that the synthetic raw data fixture conforms to expected schema and edge conditions."""
    assert len(synthetic_raw_dataframe) == 200
    assert "SeriousDlqin2yrs" in synthetic_raw_dataframe.columns
    assert synthetic_raw_dataframe["MonthlyIncome"].isna().sum() > 0
    assert synthetic_raw_dataframe["NumberOfDependents"].isna().sum() > 0
    assert (synthetic_raw_dataframe["age"] < 18).sum() > 0
    assert (synthetic_raw_dataframe["NumberOfTimes90DaysLate"].isin([96, 98])).sum() > 0
