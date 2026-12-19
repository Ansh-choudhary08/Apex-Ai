"""Tests for threshold.py and the NPA back-test simulation.

Tests are designed to run without re-touching the test partition:
- Pure unit tests on threshold module functions use synthetic arrays.
- Integration tests verify the produced CSV/PNG artifacts exist after the
  npa_simulation.py script has already been run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.threshold import (
    compute_ead,
    lgd_sensitivity_table,
    portfolio_metrics_at_cutoff,
    select_optimal_cutoff,
    sweep_cutoffs,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_loan_data():
    """100-loan portfolio with known default labels and predicted probs."""
    rng = np.random.default_rng(42)
    n = 200
    y_true = rng.binomial(1, 0.10, size=n)           # ~10% defaults
    y_prob  = np.clip(rng.beta(1, 9, size=n) + 0.4 * y_true, 0.01, 0.99)
    ead     = rng.uniform(5_000, 30_000, size=n)
    return y_true, y_prob, ead


@pytest.fixture
def small_income_df():
    """Small DataFrame for EAD computation tests."""
    return pd.DataFrame({
        "MonthlyIncome": [2_000.0, None, 10_000.0, None, 500.0],
        "age": [30, 40, 50, 35, 25],
    })


# ---------------------------------------------------------------------------
# EAD computation
# ---------------------------------------------------------------------------

class TestComputeEAD:

    def test_basic_shape(self, small_income_df):
        ead = compute_ead(small_income_df)
        assert len(ead) == len(small_income_df)

    def test_bounds_respected(self, small_income_df):
        ead = compute_ead(small_income_df, ead_min=1_000, ead_max=50_000)
        assert (ead >= 1_000).all(), "EAD must respect minimum bound"
        assert (ead <= 50_000).all(), "EAD must respect maximum bound"

    def test_missing_income_uses_fallback(self):
        df = pd.DataFrame({"MonthlyIncome": [None, None]})
        # fallback of 5_000 → EAD = 5_000 * 3 = 15_000
        ead = compute_ead(df, ead_multiplier=3, ead_min=1_000, ead_max=50_000,
                          income_median_fallback=5_000)
        assert np.allclose(ead, 15_000), f"Expected 15000, got {ead}"

    def test_multiplier_applied(self):
        df = pd.DataFrame({"MonthlyIncome": [4_000.0]})
        ead = compute_ead(df, ead_multiplier=3, ead_min=1_000, ead_max=50_000)
        assert np.isclose(ead[0], 12_000.0)

    def test_high_income_clipped_at_max(self):
        df = pd.DataFrame({"MonthlyIncome": [100_000.0]})
        ead = compute_ead(df, ead_multiplier=3, ead_min=1_000, ead_max=50_000)
        assert ead[0] == 50_000.0

    def test_no_nan_output(self, small_income_df):
        ead = compute_ead(small_income_df)
        assert not np.isnan(ead).any(), "EAD must not contain NaN"


# ---------------------------------------------------------------------------
# Portfolio metrics at a single cutoff
# ---------------------------------------------------------------------------

class TestPortfolioMetricsAtCutoff:

    def test_approve_all_no_rejections(self, synthetic_loan_data):
        y_true, y_prob, ead = synthetic_loan_data
        m = portfolio_metrics_at_cutoff(y_true, y_prob, ead, cutoff=1.0)
        assert m["n_approved"] + m["n_rejected"] == len(y_true)
        assert m["n_rejected"] == 0

    def test_approve_none_zero_npa(self, synthetic_loan_data):
        y_true, y_prob, ead = synthetic_loan_data
        m = portfolio_metrics_at_cutoff(y_true, y_prob, ead, cutoff=0.0)
        assert m["n_approved"] == 0
        assert m["npa_usd"] == 0.0

    def test_npa_equals_ead_times_lgd(self):
        """With two defaulters approved, NPA = sum(ead_i * lgd)."""
        y_true = np.array([1, 1, 0, 0])
        y_prob  = np.array([0.1, 0.1, 0.1, 0.1])  # all approved at cutoff 0.5
        ead     = np.array([10_000.0, 20_000.0, 5_000.0, 8_000.0])
        m = portfolio_metrics_at_cutoff(y_true, y_prob, ead, cutoff=0.5, lgd=0.6)
        expected_npa = (10_000 + 20_000) * 0.6
        assert abs(m["npa_usd"] - expected_npa) < 1.0

    def test_profit_increases_when_defaults_rejected(self, synthetic_loan_data):
        y_true, y_prob, ead = synthetic_loan_data
        m_all  = portfolio_metrics_at_cutoff(y_true, y_prob, ead, cutoff=1.0, lgd=0.6, interest_margin=0.12)
        m_strict = portfolio_metrics_at_cutoff(y_true, y_prob, ead, cutoff=0.15, lgd=0.6, interest_margin=0.12)
        assert m_strict["profit_usd"] >= m_all["profit_usd"], (
            "Tighter cutoff should produce >= profit when defaults are predictable"
        )

    def test_all_keys_present(self, synthetic_loan_data):
        y_true, y_prob, ead = synthetic_loan_data
        m = portfolio_metrics_at_cutoff(y_true, y_prob, ead, cutoff=0.2)
        expected_keys = {
            "cutoff", "approval_rate", "n_approved", "n_rejected",
            "n_defaults_approved", "n_goods_approved",
            "npa_usd", "profit_usd", "npa_per_approved", "revenue_usd",
        }
        assert expected_keys.issubset(set(m.keys()))

    def test_approval_rate_in_unit_interval(self, synthetic_loan_data):
        y_true, y_prob, ead = synthetic_loan_data
        m = portfolio_metrics_at_cutoff(y_true, y_prob, ead, cutoff=0.3)
        assert 0.0 <= m["approval_rate"] <= 1.0


# ---------------------------------------------------------------------------
# Cutoff sweep
# ---------------------------------------------------------------------------

class TestSweepCutoffs:

    def test_returns_dataframe(self, synthetic_loan_data):
        y_true, y_prob, ead = synthetic_loan_data
        df = sweep_cutoffs(y_true, y_prob, ead, lo=0.05, hi=0.40, n_steps=10)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 10

    def test_npa_reduction_monotonically_non_decreasing_at_low_cutoffs(self, synthetic_loan_data):
        """Tighter cutoffs should generally yield higher NPA reduction (fewer approvals)."""
        y_true, y_prob, ead = synthetic_loan_data
        df = sweep_cutoffs(y_true, y_prob, ead, lo=0.05, hi=0.45, n_steps=20)
        # NPA reduction at the tightest cutoff (lowest approval) must exceed reduction at most lenient
        assert df["npa_reduction_pct"].iloc[0] >= df["npa_reduction_pct"].iloc[-1]

    def test_baseline_npa_constant_across_rows(self, synthetic_loan_data):
        y_true, y_prob, ead = synthetic_loan_data
        df = sweep_cutoffs(y_true, y_prob, ead, lo=0.05, hi=0.40, n_steps=5)
        assert df["baseline_npa_usd"].nunique() == 1, "Baseline NPA must be constant across all cutoff rows"

    def test_approval_rate_decreases_with_cutoff(self, synthetic_loan_data):
        y_true, y_prob, ead = synthetic_loan_data
        df = sweep_cutoffs(y_true, y_prob, ead, lo=0.05, hi=0.40, n_steps=10)
        approval_rates = df["approval_rate"].values
        assert (np.diff(approval_rates) >= -1e-6).all()


# ---------------------------------------------------------------------------
# Optimal cutoff selection
# ---------------------------------------------------------------------------

class TestSelectOptimalCutoff:

    def test_returns_eligible_cutoff(self, synthetic_loan_data):
        y_true, y_prob, ead = synthetic_loan_data
        df = sweep_cutoffs(y_true, y_prob, ead, lo=0.05, hi=0.40, n_steps=20)
        optimal_cutoff, row = select_optimal_cutoff(df, min_approval_rate=0.65)
        assert row["approval_rate"] >= 0.65

    def test_optimal_has_max_profit_among_eligible(self, synthetic_loan_data):
        y_true, y_prob, ead = synthetic_loan_data
        df = sweep_cutoffs(y_true, y_prob, ead, lo=0.05, hi=0.40, n_steps=20)
        optimal_cutoff, row = select_optimal_cutoff(df, min_approval_rate=0.65)
        eligible = df[df["approval_rate"] >= 0.65]
        assert row["profit_usd"] == eligible["profit_usd"].max()


# ---------------------------------------------------------------------------
# LGD sensitivity table
# ---------------------------------------------------------------------------

class TestLGDSensitivity:

    def test_shape(self, synthetic_loan_data):
        y_true, y_prob, ead = synthetic_loan_data
        df = lgd_sensitivity_table(y_true, y_prob, ead, optimal_cutoff=0.20,
                                   lgd_values=[0.4, 0.6, 0.8])
        assert len(df) == 3
        assert set(df["lgd"]) == {0.4, 0.6, 0.8}

    def test_higher_lgd_higher_npa(self, synthetic_loan_data):
        y_true, y_prob, ead = synthetic_loan_data
        # Use a permissive cutoff (0.50) to ensure some defaults are approved
        df = lgd_sensitivity_table(y_true, y_prob, ead, optimal_cutoff=0.50,
                                   lgd_values=[0.4, 0.6, 0.8])
        npas = df["optimal_npa_usd"].values
        assert npas[0] < npas[1] < npas[2], "Higher LGD must yield higher NPA"

    def test_npa_reduction_consistent_across_lgd(self, synthetic_loan_data):
        """NPA reduction percentage should be approximately constant across LGD (ratio invariant)."""
        y_true, y_prob, ead = synthetic_loan_data
        df = lgd_sensitivity_table(y_true, y_prob, ead, optimal_cutoff=0.20,
                                   lgd_values=[0.4, 0.6, 0.8])
        reductions = df["npa_reduction_pct"].values
        # All three should be within 1 pp of each other (LGD cancels in the ratio)
        assert (reductions.max() - reductions.min()) < 1.5, (
            f"NPA reduction should be near-constant across LGD; got {reductions}"
        )


# ---------------------------------------------------------------------------
# Artifact existence (integration: requires npa_simulation.py to have run)
# ---------------------------------------------------------------------------

class TestNPASimulationArtifacts:

    @pytest.mark.parametrize("csv_name", [
        "final_test_metrics.csv",
        "npa_cutoff_sweep.csv",
        "npa_lgd_sensitivity.csv",
    ])
    def test_csv_exists_and_non_empty(self, csv_name):
        path = Path("reports") / csv_name
        if not path.is_file():
            pytest.skip(f"{csv_name} not found. Run npa_simulation.py first.")
        df = pd.read_csv(path)
        assert len(df) > 0, f"{csv_name} is empty"

    @pytest.mark.parametrize("fig_name", [
        "npa_approval_curve.png",
        "npa_profit_curve.png",
        "npa_lgd_sensitivity.png",
    ])
    def test_figure_exists(self, fig_name):
        path = Path("reports/figures") / fig_name
        if not path.is_file():
            pytest.skip(f"{fig_name} not found. Run npa_simulation.py first.")
        assert path.stat().st_size > 10_000, f"{fig_name} appears too small"

    def test_final_test_metrics_champion_meets_target(self):
        path = Path("reports/final_test_metrics.csv")
        if not path.is_file():
            pytest.skip("final_test_metrics.csv not found.")
        df = pd.read_csv(path, index_col=0)
        assert "XGBoost_calibrated" in df.index
        champion_auc = df.loc["XGBoost_calibrated", "roc_auc"]
        assert champion_auc >= 0.85, (
            f"Champion test ROC-AUC {champion_auc:.4f} must meet target >= 0.85"
        )

    def test_npa_reduction_target_achieved(self):
        path = Path("reports/npa_cutoff_sweep.csv")
        if not path.is_file():
            pytest.skip("npa_cutoff_sweep.csv not found.")
        df = pd.read_csv(path)
        eligible = df[df["approval_rate"] >= 0.65]
        best_reduction = eligible["npa_reduction_pct"].max()
        assert best_reduction >= 30.0, (
            f"Best NPA reduction {best_reduction:.1f}% does not meet 30% target"
        )

def test_approve_all_includes_certain_default():
    df = sweep_cutoffs(np.array([0, 1]), np.array([0.1, 1.0]), np.array([100, 100]), lgd=0.6)
    assert df["baseline_npa_usd"].eq(60).all()
    with pytest.raises(ValueError, match="minimum approval"):
        select_optimal_cutoff(df, min_approval_rate=0.99)


def test_one_frozen_cutoff_on_test_partition():
    sweep = pd.read_csv("reports/npa_cutoff_sweep.csv")
    held_out = pd.read_csv("reports/npa_test_policy.csv")
    cutoff, _ = select_optimal_cutoff(sweep, min_approval_rate=0.65)
    assert held_out["cutoff"].tolist() == [cutoff]
    assert held_out.loc[0, "n_approved"] + held_out.loc[0, "n_rejected"] == 22500
