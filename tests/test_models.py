"""Unit and integration tests for model training, evaluation, and calibration.

Critical assertions:
- Champion validation ROC-AUC >= 0.82 (relaxed from the 0.85 test-set target
  to account for val vs test variance; the real test-set gate is in Phase 8).
- AUC < 0.90 on any split (leakage guard per Hard Rule #10).
- All predict_proba outputs are valid probabilities (in [0, 1], sum to 1 per row).
- Pipelines handle single-row DataFrames without error.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

MIN_CHAMPION_VAL_AUC = 0.82   # assertion threshold (test-set target is 0.85)
MAX_ALLOWED_AUC = 0.90         # leakage guard from Hard Rule #10


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def val_data(project_root: Path, loaded_config: dict[str, Any]):
    """Load the validation partition once for the whole module."""
    val_df = pd.read_parquet(project_root / "data" / "processed" / "val.parquet")
    return val_df


@pytest.fixture(scope="module")
def target_col(loaded_config: dict[str, Any]) -> str:
    return loaded_config["data"]["target_column"]


@pytest.fixture(scope="module")
def models_dir(project_root: Path, loaded_config: dict[str, Any]) -> Path:
    return project_root / loaded_config["models"]["artifacts_dir"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_pipeline_if_exists(path: Path):
    """Load a joblib pipeline; skip test if the file doesn't exist yet."""
    import joblib
    if not path.is_file():
        pytest.skip(f"Model artifact not found: {path}. Run `make train` first.")
    return joblib.load(path)


def _predict_proba(pipeline, X: pd.DataFrame) -> np.ndarray:
    """Return the positive-class probabilities from a sklearn pipeline."""
    return pipeline.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# Tests: prediction validity
# ---------------------------------------------------------------------------

class TestPredictionValidity:
    """Verify that predict_proba outputs are numerically valid probabilities."""

    @pytest.mark.parametrize("model_file", [
        "pipeline_lr.joblib",
        "pipeline_rf.joblib",
        "pipeline_xgb.joblib",
        "pipeline_calibrated_xgboost.joblib",
    ])
    def test_proba_in_unit_interval(
        self,
        model_file: str,
        val_data: pd.DataFrame,
        target_col: str,
        models_dir: Path,
    ) -> None:
        """All predicted probabilities must lie in [0, 1]."""
        pipe = _load_pipeline_if_exists(models_dir / model_file)
        X_val = val_data.drop(columns=[target_col])
        proba = pipe.predict_proba(X_val)

        assert proba.shape[1] == 2, "predict_proba must return (n_samples, 2)"
        assert np.all(proba >= 0.0), "Negative probabilities detected"
        assert np.all(proba <= 1.0), "Probabilities exceed 1.0"
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    @pytest.mark.parametrize("model_file", [
        "pipeline_lr.joblib",
        "pipeline_rf.joblib",
        "pipeline_xgb.joblib",
        "pipeline_calibrated_xgboost.joblib",
    ])
    def test_no_nan_in_predictions(
        self,
        model_file: str,
        val_data: pd.DataFrame,
        target_col: str,
        models_dir: Path,
    ) -> None:
        """No NaN values should appear in the predicted probability array."""
        pipe = _load_pipeline_if_exists(models_dir / model_file)
        X_val = val_data.drop(columns=[target_col])
        proba = pipe.predict_proba(X_val)
        assert not np.isnan(proba).any(), f"NaN detected in {model_file} predictions"


# ---------------------------------------------------------------------------
# Tests: single-row inference (API serving compatibility)
# ---------------------------------------------------------------------------

class TestSingleRowInference:
    """Serving pipelines must handle a one-row DataFrame without error."""

    @pytest.mark.parametrize("model_file", [
        "pipeline_lr.joblib",
        "pipeline_rf.joblib",
        "pipeline_xgb.joblib",
        "pipeline_calibrated_xgboost.joblib",
    ])
    def test_single_row(
        self,
        model_file: str,
        val_data: pd.DataFrame,
        target_col: str,
        models_dir: Path,
    ) -> None:
        pipe = _load_pipeline_if_exists(models_dir / model_file)
        single_row = val_data.drop(columns=[target_col]).iloc[[0]].reset_index(drop=True)
        proba = pipe.predict_proba(single_row)
        assert proba.shape == (1, 2)
        assert 0.0 <= proba[0, 1] <= 1.0


# ---------------------------------------------------------------------------
# Tests: AUC performance gates
# ---------------------------------------------------------------------------

class TestAUCGates:
    """Performance gates that must hold before the project proceeds."""

    def _roc_auc(self, pipe, X, y) -> float:
        from sklearn.metrics import roc_auc_score
        y_prob = _predict_proba(pipe, X)
        return float(roc_auc_score(y, y_prob))

    def test_xgb_val_auc_above_minimum(
        self,
        val_data: pd.DataFrame,
        target_col: str,
        models_dir: Path,
    ) -> None:
        """XGBoost validation ROC-AUC must be >= 0.82 (champion performance gate)."""
        pipe = _load_pipeline_if_exists(models_dir / "pipeline_xgb.joblib")
        X_val = val_data.drop(columns=[target_col])
        y_val = val_data[target_col].values
        auc = self._roc_auc(pipe, X_val, y_val)
        assert auc >= MIN_CHAMPION_VAL_AUC, (
            f"Champion XGB val AUC {auc:.4f} is below required minimum {MIN_CHAMPION_VAL_AUC}. "
            "Check training or detect potential data quality issues."
        )

    @pytest.mark.parametrize("model_file", [
        "pipeline_lr.joblib",
        "pipeline_rf.joblib",
        "pipeline_xgb.joblib",
    ])
    def test_no_leakage_val_auc_below_ceiling(
        self,
        model_file: str,
        val_data: pd.DataFrame,
        target_col: str,
        models_dir: Path,
    ) -> None:
        """Validation AUC must be < 0.90 (Hard Rule #10 leakage guard)."""
        pipe = _load_pipeline_if_exists(models_dir / model_file)
        X_val = val_data.drop(columns=[target_col])
        y_val = val_data[target_col].values
        auc = self._roc_auc(pipe, X_val, y_val)
        assert auc < MAX_ALLOWED_AUC, (
            f"{model_file} validation AUC={auc:.4f} exceeds leakage threshold {MAX_ALLOWED_AUC}. "
            "HALT: investigate potential data leakage."
        )

    def test_calibrated_xgb_val_auc_consistent(
        self,
        val_data: pd.DataFrame,
        target_col: str,
        models_dir: Path,
    ) -> None:
        """Calibration must not degrade ROC-AUC by more than 0.01 (isotonic is rank-preserving)."""
        xgb_pipe = _load_pipeline_if_exists(models_dir / "pipeline_xgb.joblib")
        cal_pipe = _load_pipeline_if_exists(models_dir / "pipeline_calibrated_xgboost.joblib")

        X_val = val_data.drop(columns=[target_col])
        y_val = val_data[target_col].values

        auc_raw = self._roc_auc(xgb_pipe, X_val, y_val)
        auc_cal = self._roc_auc(cal_pipe, X_val, y_val)

        assert abs(auc_raw - auc_cal) < 0.01, (
            f"Calibration changed AUC by {abs(auc_raw - auc_cal):.4f} "
            f"(raw={auc_raw:.4f}, calibrated={auc_cal:.4f}). "
            "Isotonic calibration is rank-preserving — large AUC change indicates a bug."
        )


# ---------------------------------------------------------------------------
# Tests: evaluation utilities
# ---------------------------------------------------------------------------

class TestEvaluationUtilities:
    """Unit tests for metric computation and table-building functions."""

    def test_compute_ks_statistic(self) -> None:
        """KS statistic should be non-negative and at most 1."""
        from src.models.evaluate import compute_ks_statistic
        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=1000)
        y_prob = np.clip(rng.normal(0.4 + 0.2 * y_true, 0.15), 0, 1)
        ks = compute_ks_statistic(y_true, y_prob)
        assert 0.0 <= ks <= 1.0

    def test_compute_metrics_returns_all_keys(self) -> None:
        """compute_metrics must return all six required metric keys."""
        from src.models.evaluate import compute_metrics
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 2, size=500)
        y_prob = np.clip(rng.normal(0.3 + 0.3 * y_true, 0.15), 1e-6, 1 - 1e-6)
        metrics = compute_metrics(y_true, y_prob, "test_model")
        for key in ["roc_auc", "pr_auc", "ks", "gini", "brier", "log_loss"]:
            assert key in metrics, f"Missing metric: {key}"

    def test_gini_equals_two_auc_minus_one(self) -> None:
        """Gini coefficient must equal 2*AUC - 1."""
        from sklearn.metrics import roc_auc_score

        from src.models.evaluate import compute_metrics
        rng = np.random.default_rng(1)
        y_true = rng.integers(0, 2, size=500)
        y_prob = np.clip(rng.normal(0.35 + 0.25 * y_true, 0.15), 1e-6, 1 - 1e-6)
        metrics = compute_metrics(y_true, y_prob)
        expected_gini = round(2.0 * roc_auc_score(y_true, y_prob) - 1.0, 6)
        assert abs(metrics["gini"] - expected_gini) < 1e-5

    def test_decile_lift_table_shape_and_content(self) -> None:
        """Decile lift table must have 10 rows and non-negative default rates."""
        from src.models.evaluate import build_decile_lift_table
        rng = np.random.default_rng(7)
        y_true = rng.integers(0, 2, size=1000)
        y_prob = np.clip(rng.uniform(0, 1, size=1000), 1e-6, 1 - 1e-6)
        lift_df = build_decile_lift_table(y_true, y_prob)
        assert len(lift_df) == 10
        assert (lift_df["default_rate"] >= 0).all()
        assert (lift_df["cum_default_capture_rate"] <= 1.0).all()
        assert lift_df["n_obs"].sum() == 1000
