"""Tests for src/monitoring/psi.py and drift_report.py.

Critical assertions:
  - PSI of identical distributions ~ 0 (< 0.01).
  - PSI of strongly shifted distributions > 0.25 (alert threshold).
  - KS test: identical data gives p-value close to 1 (no drift evidence).
  - KS test: shifted data gives small p-value (significant drift).
  - Retrain trigger fires when >= 2 key features exceed PSI alert threshold.
  - Retrain trigger does NOT fire on stable data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift_report import evaluate_retrain_trigger
from src.monitoring.psi import (
    PSI_STABLE,
    PSI_WARNING,
    chi2_test,
    compute_dataset_psi,
    ks_test,
    psi_categorical,
    psi_numeric,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def reference_normal(rng):
    return rng.normal(loc=0.0, scale=1.0, size=2000)


@pytest.fixture
def same_normal(rng):
    """New draw from the same distribution — expect near-zero PSI."""
    return rng.normal(loc=0.0, scale=1.0, size=2000)


@pytest.fixture
def shifted_normal(rng):
    """Heavily shifted distribution — mean +4 — expect high PSI."""
    return rng.normal(loc=4.0, scale=1.0, size=2000)


@pytest.fixture
def reference_df():
    """A small reference DataFrame with known feature distributions."""
    rng = np.random.default_rng(0)
    n = 1000
    return pd.DataFrame({
        "income": rng.normal(5000, 1500, n).clip(500),
        "age":    rng.normal(45, 10, n).clip(18, 90),
        "debt_ratio": rng.beta(2, 8, n),
        "binary_flag": rng.choice([0, 1], n, p=[0.9, 0.1]).astype(float),
    })


@pytest.fixture
def same_df(reference_df):
    """Same distributions as reference — should yield near-zero PSI."""
    rng = np.random.default_rng(1)
    n = len(reference_df)
    return pd.DataFrame({
        "income": rng.normal(5000, 1500, n).clip(500),
        "age":    rng.normal(45, 10, n).clip(18, 90),
        "debt_ratio": rng.beta(2, 8, n),
        "binary_flag": rng.choice([0, 1], n, p=[0.9, 0.1]).astype(float),
    })


@pytest.fixture
def shifted_df(reference_df):
    """Heavily shifted — should trigger alerts on most features."""
    rng = np.random.default_rng(2)
    n = len(reference_df)
    return pd.DataFrame({
        "income":      rng.normal(2500, 800, n).clip(100),      # lower income
        "age":         rng.normal(65, 8, n).clip(18, 90),        # older cohort
        "debt_ratio":  rng.beta(8, 2, n),                        # much higher debt
        "binary_flag": rng.choice([0, 1], n, p=[0.5, 0.5]).astype(float),  # 50/50 vs 90/10
    })


# ---------------------------------------------------------------------------
# PSI Numeric Tests
# ---------------------------------------------------------------------------

class TestPSINumeric:

    def test_identical_distribution_psi_near_zero(self, reference_normal, same_normal):
        """PSI of exact identical data must be 0, and same distribution draw ~ 0 (< 0.02)."""
        psi_exact, _ = psi_numeric(reference_normal, reference_normal, n_bins=10)
        assert psi_exact < 1e-5, f"PSI of exact identical data should be ~0, got {psi_exact}"

        psi_val, detail = psi_numeric(reference_normal, same_normal, n_bins=10)
        assert psi_val < 0.02, f"PSI of same distribution draw should be < 0.02, got {psi_val:.4f}"
        assert isinstance(detail, pd.DataFrame)
        assert len(detail) > 0

    def test_shifted_distribution_psi_above_alert(self, reference_normal, shifted_normal):
        """PSI of strongly shifted distribution must exceed the alert threshold (0.25)."""
        psi_val, _ = psi_numeric(reference_normal, shifted_normal, n_bins=10)
        assert psi_val >= PSI_WARNING, (
            f"PSI of shifted distribution should be >= {PSI_WARNING}, got {psi_val:.4f}"
        )

    def test_psi_non_negative(self, reference_normal, shifted_normal):
        psi_val, _ = psi_numeric(reference_normal, shifted_normal, n_bins=10)
        assert psi_val >= 0.0, "PSI must always be non-negative"

    def test_psi_detail_has_expected_columns(self, reference_normal, same_normal):
        _, detail = psi_numeric(reference_normal, same_normal, n_bins=10)
        for col in ["ref_count", "cur_count", "ref_pct", "cur_pct", "psi_contrib"]:
            assert col in detail.columns, f"Missing column '{col}' in PSI detail DataFrame"

    def test_psi_detail_sums_to_total(self, reference_normal, shifted_normal):
        psi_val, detail = psi_numeric(reference_normal, shifted_normal, n_bins=10)
        assert np.isclose(detail["psi_contrib"].sum(), psi_val, atol=1e-5), (
            "Sum of per-bin PSI contributions must equal total PSI"
        )

    def test_psi_with_nans(self):
        """PSI should handle NaN values gracefully (NaN rows excluded from bins)."""
        ref = np.array([1.0, 2.0, np.nan, 3.0, 4.0, 5.0] * 200)
        cur = np.array([6.0, 7.0, np.nan, 8.0, 9.0, 10.0] * 200)
        psi_val, _ = psi_numeric(ref, cur, n_bins=5)
        assert psi_val >= PSI_WARNING, "Clearly shifted distributions (NaN present) should still yield high PSI"

    def test_epsilon_prevents_division_by_zero(self):
        """A current dataset with an empty bin should not produce NaN/inf PSI."""
        ref = np.linspace(0, 1, 1000)
        cur = np.linspace(0.5, 1.5, 1000)  # some bins of ref are empty in cur
        psi_val, _ = psi_numeric(ref, cur, n_bins=10)
        assert np.isfinite(psi_val), "PSI must be finite even with empty bins (epsilon guard)"


# ---------------------------------------------------------------------------
# PSI Categorical Tests
# ---------------------------------------------------------------------------

class TestPSICategorical:

    def test_identical_categorical_psi_near_zero(self):
        ref = np.array(["A"] * 800 + ["B"] * 200)
        cur = np.array(["A"] * 790 + ["B"] * 210)
        psi_val, _ = psi_categorical(ref, cur)
        assert psi_val < 0.01, f"PSI of near-identical categoricals should be ~0, got {psi_val:.4f}"

    def test_shifted_categorical_psi_above_alert(self):
        ref = np.array(["A"] * 900 + ["B"] * 100)   # 90 / 10 split
        cur = np.array(["A"] * 100 + ["B"] * 900)   # inverted to 10 / 90
        psi_val, _ = psi_categorical(ref, cur)
        assert psi_val >= PSI_WARNING, (
            f"Inverted category distribution PSI should be >= {PSI_WARNING}, got {psi_val:.4f}"
        )


# ---------------------------------------------------------------------------
# KS test helpers
# ---------------------------------------------------------------------------

class TestKSTest:

    def test_identical_distribution_high_pvalue(self, reference_normal, same_normal):
        """KS test on same distribution should give large p-value (no drift)."""
        stat, pval = ks_test(reference_normal, same_normal)
        assert pval > 0.05, f"KS p-value should be > 0.05 for same distribution, got {pval:.4f}"

    def test_shifted_distribution_low_pvalue(self, reference_normal, shifted_normal):
        """KS test on shifted distribution should give small p-value (drift detected)."""
        stat, pval = ks_test(reference_normal, shifted_normal)
        assert pval < 0.001, f"KS p-value should be < 0.001 for shifted distribution, got {pval:.6f}"
        assert stat > 0.5, f"KS statistic should be large for clearly shifted data, got {stat:.4f}"


# ---------------------------------------------------------------------------
# Chi-square test helper
# ---------------------------------------------------------------------------

class TestChi2Test:

    def test_no_drift_high_pvalue(self):
        ref = np.array([0] * 900 + [1] * 100)
        cur = np.array([0] * 895 + [1] * 105)
        chi2, pval = chi2_test(ref, cur)
        assert pval > 0.05, f"Chi2 p-value should be > 0.05 for near-identical, got {pval:.4f}"

    def test_drift_low_pvalue(self):
        ref = np.array([0] * 900 + [1] * 100)
        cur = np.array([0] * 100 + [1] * 900)
        chi2, pval = chi2_test(ref, cur)
        assert pval < 0.001, f"Chi2 p-value should be tiny for inverted distribution, got {pval:.6f}"


# ---------------------------------------------------------------------------
# Dataset-level PSI scan
# ---------------------------------------------------------------------------

class TestDatasetPSI:

    def test_stable_dataset_all_features_below_warning(self, reference_df, same_df):
        psi_df = compute_dataset_psi(reference_df, same_df)
        assert "psi" in psi_df.columns
        assert "severity" in psi_df.columns
        max_psi = psi_df["psi"].max()
        assert max_psi < PSI_WARNING, (
            f"All features from same distribution should have PSI < {PSI_WARNING}, max={max_psi:.4f}"
        )

    def test_shifted_dataset_has_alerts(self, reference_df, shifted_df):
        psi_df = compute_dataset_psi(reference_df, shifted_df)
        n_alerts = (psi_df["severity"] == "alert").sum()
        assert n_alerts >= 2, (
            f"Strongly shifted dataset should have >= 2 alert features, got {n_alerts}"
        )

    def test_output_columns_present(self, reference_df, same_df):
        psi_df = compute_dataset_psi(reference_df, same_df)
        for col in ["feature", "psi", "severity", "test_stat", "p_value", "test_type"]:
            assert col in psi_df.columns

    def test_sorted_by_psi_descending(self, reference_df, shifted_df):
        psi_df = compute_dataset_psi(reference_df, shifted_df)
        psi_vals = psi_df["psi"].values
        assert (np.diff(psi_vals) <= 1e-9).all(), "PSI DataFrame should be sorted descending by PSI"

    def test_severity_labels_match_thresholds(self, reference_df, shifted_df):
        psi_df = compute_dataset_psi(reference_df, shifted_df)
        for _, row in psi_df.iterrows():
            if row["psi"] < PSI_STABLE:
                assert row["severity"] == "stable"
            elif row["psi"] < PSI_WARNING:
                assert row["severity"] == "warning"
            else:
                assert row["severity"] == "alert"


# ---------------------------------------------------------------------------
# Retrain trigger logic
# ---------------------------------------------------------------------------

class TestRetrainTrigger:

    def _make_psi_df(self, feature_psis):
        rows = []
        for feat, psi in feature_psis.items():
            sev = "alert" if psi >= PSI_WARNING else ("warning" if psi >= PSI_STABLE else "stable")
            rows.append({"feature": feat, "psi": psi, "severity": sev})
        return pd.DataFrame(rows)

    def test_trigger_fires_on_key_feature_alerts(self):
        """Trigger should fire when >= 2 key features exceed PSI alert threshold."""
        psi_df = self._make_psi_df({
            "RevolvingUtilizationOfUnsecuredLines": 0.30,
            "DebtRatio": 0.35,
            "age": 0.05,
            "MonthlyIncome": 0.08,
        })
        trigger, reasons = evaluate_retrain_trigger(psi_df)
        assert trigger is True
        assert len(reasons) >= 1

    def test_trigger_does_not_fire_on_stable_data(self):
        """No trigger for all-stable feature PSIs."""
        psi_df = self._make_psi_df({
            "RevolvingUtilizationOfUnsecuredLines": 0.04,
            "DebtRatio": 0.06,
            "age": 0.03,
            "MonthlyIncome": 0.05,
        })
        trigger, reasons = evaluate_retrain_trigger(psi_df)
        assert trigger is False
        assert len(reasons) == 0

    def test_trigger_fires_on_auc_drop(self):
        """Trigger should fire on AUC drop alone (condition B)."""
        psi_df = self._make_psi_df({"age": 0.02, "DebtRatio": 0.03})
        trigger, reasons = evaluate_retrain_trigger(psi_df, auc_drop=0.05)
        assert trigger is True
        assert any("Condition B" in r for r in reasons)

    def test_trigger_fires_on_score_psi_alert(self):
        """Trigger should fire if prediction score PSI exceeds threshold (condition C)."""
        psi_df = self._make_psi_df({"age": 0.02})
        trigger, reasons = evaluate_retrain_trigger(psi_df, score_psi=0.50)
        assert trigger is True
        assert any("Condition C" in r for r in reasons)


# ---------------------------------------------------------------------------
# Artifact existence (integration: after simulate_drift.py has run)
# ---------------------------------------------------------------------------

class TestDriftArtifacts:

    @pytest.mark.parametrize("filename", [
        "psi_report_simulated_shift.csv",
        "psi_chart_simulated_shift.png",
        "evidently_drift_report.html",
    ])
    def test_artifact_exists(self, filename):
        path = Path("reports/drift") / filename
        if not path.is_file():
            pytest.skip(f"{filename} not found — run simulate_drift.py first.")
        assert path.stat().st_size > 100, f"{filename} appears unexpectedly small"

    def test_psi_report_has_alert_features(self):
        path = Path("reports/drift/psi_report_simulated_shift.csv")
        if not path.is_file():
            pytest.skip("PSI report not found — run simulate_drift.py first.")
        df = pd.read_csv(path)
        n_alerts = (df["severity"] == "alert").sum()
        assert n_alerts >= 1, f"Simulated drift PSI report should have at least 1 alert, got {n_alerts}"

    def test_shifted_dataset_psi_above_threshold(self):
        """Integration: the simulated shift must produce at least one feature PSI > 0.25."""
        path = Path("reports/drift/psi_report_simulated_shift.csv")
        if not path.is_file():
            pytest.skip("PSI report not found — run simulate_drift.py first.")
        df = pd.read_csv(path)
        assert df["psi"].max() >= PSI_WARNING, (
            f"Max PSI in simulated drift should be >= {PSI_WARNING}, got {df['psi'].max():.4f}"
        )

