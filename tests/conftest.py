"""Shared pytest fixtures for the loan default prediction pipeline tests."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def config_path(project_root: Path) -> Path:
    """Return the absolute path to configs/config.yaml."""
    return project_root / "configs" / "config.yaml"


@pytest.fixture(scope="session")
def loaded_config(config_path: Path) -> dict[str, Any]:
    """Load and parse the project YAML configuration."""
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


@pytest.fixture
def synthetic_raw_dataframe() -> pd.DataFrame:
    """Generate a realistic synthetic DataFrame mirroring the 'Give Me Some Credit' schema.

    Contains sentinel values (96, 98), invalid age (<18), missing income and dependents,
    and extreme outliers to test defensive data handling and transformers.
    """
    np.random.seed(42)
    n_samples = 200

    data = {
        "Unnamed: 0": list(range(1, n_samples + 1)),
        "SeriousDlqin2yrs": np.random.choice([0, 1], size=n_samples, p=[0.933, 0.067]),
        "RevolvingUtilizationOfUnsecuredLines": np.concatenate([
            np.random.uniform(0.01, 1.2, size=n_samples - 5),
            [99.0, 500.0, 1500.0, 8000.0, 22000.0],  # extreme outliers
        ]),
        "age": np.concatenate([
            np.random.randint(21, 80, size=n_samples - 3),
            [0, 16, 17],  # invalid ages < 18
        ]),
        "NumberOfTime30-59DaysPastDueNotWorse": np.concatenate([
            np.random.choice([0, 1, 2, 3], size=n_samples - 4, p=[0.8, 0.1, 0.07, 0.03]),
            [96, 98, 96, 98],  # sentinels
        ]),
        "DebtRatio": np.concatenate([
            np.random.uniform(0.05, 1.5, size=n_samples - 4),
            [500.0, 2500.0, 12000.0, 50000.0],  # extreme outliers
        ]),
        "MonthlyIncome": np.concatenate([
            np.random.normal(6000, 2500, size=n_samples - 20).clip(1000, 40000),
            [np.nan] * 20,  # missing values
        ]),
        "NumberOfOpenCreditLinesAndLoans": np.random.randint(0, 25, size=n_samples),
        "NumberOfTimes90DaysLate": np.concatenate([
            np.random.choice([0, 1, 2], size=n_samples - 4, p=[0.9, 0.07, 0.03]),
            [96, 98, 96, 98],  # sentinels
        ]),
        "NumberRealEstateLoansOrLines": np.random.randint(0, 8, size=n_samples),
        "NumberOfTime60-89DaysPastDueNotWorse": np.concatenate([
            np.random.choice([0, 1], size=n_samples - 4, p=[0.95, 0.05]),
            [96, 98, 96, 98],  # sentinels
        ]),
        "NumberOfDependents": np.concatenate([
            np.random.choice([0, 1, 2, 3, 4], size=n_samples - 15, p=[0.55, 0.2, 0.15, 0.07, 0.03]),
            [np.nan] * 15,  # missing values
        ]),
    }
    return pd.DataFrame(data)
