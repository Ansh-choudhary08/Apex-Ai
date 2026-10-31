"""Cost-sensitive decision threshold optimiser for loan default prediction.

**SIMULATION DISCLAIMER**
--------------------------
The "Give Me Some Credit" (GMSC) dataset contains no loan amount field.
Exposure at Default (EAD) is therefore SYNTHETIC:

    EAD_i = clip( MonthlyIncome_i * 3 , 1 000, 50 000 )

where missing ``MonthlyIncome`` values are replaced with the *training-set
median* (loaded from config) before the clip, using a fixed random seed (42).
All NPA figures, profit estimates, and cost curves derived here are
**illustrative simulations** under the stated assumptions and should not be
interpreted as real portfolio projections.

Business model (per loan application):
  - Approved + good payer  → profit = EAD_i × interest_margin
  - Approved + defaulter   → loss   = EAD_i × LGD
  - Rejected               → outcome = 0  (no revenue, no loss)

NPA (Non-Performing Assets) in this simulation is defined as the sum of
EAD × LGD over all *approved* loans that subsequently default.

The optimal cutoff τ* maximises total portfolio profit subject to
approval_rate ≥ min_approval_rate (default 65 %).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.utils import setup_logger

logger = setup_logger("src.models.threshold")


# ---------------------------------------------------------------------------
# EAD generation
# ---------------------------------------------------------------------------

def compute_ead(
    raw_df: pd.DataFrame,
    income_col: str = "MonthlyIncome",
    ead_multiplier: float = 3.0,
    ead_min: float = 1_000.0,
    ead_max: float = 50_000.0,
    income_median_fallback: float | None = None,
) -> np.ndarray:
    """Compute synthetic Exposure at Default for each applicant.

    EAD = clip( MonthlyIncome * ead_multiplier , ead_min , ead_max )

    Missing ``MonthlyIncome`` is filled with ``income_median_fallback`` when
    provided, otherwise with the column's own median (uses only the supplied
    DataFrame — not the training set — so this is appropriate when ``raw_df``
    IS the test split; pass the training median explicitly to avoid leakage
    in a production setting).

    Args:
        raw_df: DataFrame containing raw borrower features (including target col is okay).
        income_col: Name of the monthly income column.
        ead_multiplier: Scalar to convert monthly income → approximate loan size.
        ead_min: Floor for EAD (USD).
        ead_max: Ceiling for EAD (USD).
        income_median_fallback: Pre-computed training-set median for imputation.
            Pass the training-set median to ensure no leakage when called on
            val/test partitions.

    Returns:
        NumPy array of EAD values, shape (n_samples,).
    """
    income = raw_df[income_col].copy() if income_col in raw_df.columns else pd.Series(
        np.nan, index=raw_df.index
    )

    fill_val = income_median_fallback if income_median_fallback is not None else float(income.median())
    income_filled = income.fillna(fill_val)

    ead = np.clip(income_filled.values * ead_multiplier, ead_min, ead_max)
    logger.debug(
        "EAD computed: min=%.1f  median=%.1f  max=%.1f",
        float(ead.min()), float(np.median(ead)), float(ead.max()),
    )
    return ead.astype(float)


# ---------------------------------------------------------------------------
# Portfolio metrics at a single cutoff
# ---------------------------------------------------------------------------

def portfolio_metrics_at_cutoff(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ead: np.ndarray,
    cutoff: float,
    lgd: float = 0.6,
    interest_margin: float = 0.12,
) -> dict[str, float]:
    """Compute portfolio-level business metrics for one decision cutoff.

    A loan is *approved* when predicted_default_probability < cutoff.

    Args:
        y_true: Binary ground-truth labels (1 = default).
        y_prob: Predicted default probabilities from the calibrated model.
        ead: Synthetic exposure at default for each applicant (USD).
        cutoff: Decision threshold (approve if y_prob < cutoff).
        lgd: Loss Given Default fraction (e.g. 0.60 → 60 % of EAD lost).
        interest_margin: Annual net interest margin on EAD for good loans.

    Returns:
        Dictionary with keys:
        - cutoff, approval_rate, n_approved, n_rejected
        - n_true_defaults_in_approved, n_true_goods_in_approved
        - npa_usd   : sum of EAD*LGD over approved defaulters
        - profit_usd: sum of EAD*margin over approved good payers
                      minus sum of EAD*LGD over approved defaulters
        - npa_per_approved: NPA / n_approved (intensity measure)
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    ead = np.asarray(ead, dtype=float)

    approved_mask = y_prob < cutoff
    n_total = len(y_true)
    n_approved = int(approved_mask.sum())
    n_rejected = n_total - n_approved
    approval_rate = n_approved / n_total if n_total > 0 else 0.0

    approved_defaults = (y_true[approved_mask] == 1)
    approved_goods = (y_true[approved_mask] == 0)

    n_def = int(approved_defaults.sum())
    n_good = int(approved_goods.sum())

    ead_approved = ead[approved_mask]
    npa = float((ead_approved[approved_defaults] * lgd).sum())
    revenue = float((ead_approved[approved_goods] * interest_margin).sum())
    profit = revenue - npa

    npa_per_approved = npa / n_approved if n_approved > 0 else 0.0

    return {
        "cutoff": round(float(cutoff), 4),
        "approval_rate": round(approval_rate, 4),
        "n_approved": n_approved,
        "n_rejected": n_rejected,
        "n_defaults_approved": n_def,
        "n_goods_approved": n_good,
        "npa_usd": round(npa, 2),
        "profit_usd": round(profit, 2),
        "npa_per_approved": round(npa_per_approved, 2),
        "revenue_usd": round(revenue, 2),
    }


# ---------------------------------------------------------------------------
# Full threshold sweep
# ---------------------------------------------------------------------------

def sweep_cutoffs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ead: np.ndarray,
    lgd: float = 0.6,
    interest_margin: float = 0.12,
    lo: float = 0.01,
    hi: float = 0.50,
    n_steps: int = 100,
) -> pd.DataFrame:
    """Sweep decision thresholds and compute portfolio metrics at each.

    Args:
        y_true: Ground-truth labels.
        y_prob: Calibrated default probabilities.
        ead: Exposure at Default array.
        lgd: Loss Given Default fraction.
        interest_margin: Net interest margin for good payers.
        lo: Minimum cutoff value.
        hi: Maximum cutoff value.
        n_steps: Number of evenly-spaced cutoff values to evaluate.

    Returns:
        DataFrame with one row per cutoff, sorted ascending by cutoff.
    """
    cutoffs = np.linspace(lo, hi, n_steps)
    rows: list[dict[str, float]] = []

    # Approve-all baseline (cutoff=1.0: approve everyone)
    baseline = portfolio_metrics_at_cutoff(y_true, y_prob, ead, cutoff=1.0, lgd=lgd, interest_margin=interest_margin)
    baseline_npa = baseline["npa_usd"]
    baseline_profit = baseline["profit_usd"]
    logger.info(
        "Approve-all baseline → NPA=$%.0f  Profit=$%.0f  DefaultRate=%.2f%%",
        baseline_npa, baseline_profit, 100 * y_true.mean(),
    )

    for c in cutoffs:
        m = portfolio_metrics_at_cutoff(y_true, y_prob, ead, cutoff=c, lgd=lgd, interest_margin=interest_margin)
        npa_reduction = (baseline_npa - m["npa_usd"]) / baseline_npa if baseline_npa > 0 else 0.0
        m["npa_reduction_pct"] = round(100.0 * npa_reduction, 2)
        m["profit_vs_baseline_pct"] = round(100.0 * (m["profit_usd"] - baseline_profit) / abs(baseline_profit), 2) if baseline_profit != 0 else 0.0
        rows.append(m)

    df = pd.DataFrame(rows)
    df["baseline_npa_usd"] = baseline_npa
    df["baseline_profit_usd"] = baseline_profit
    return df


# ---------------------------------------------------------------------------
# Optimal cutoff selection
# ---------------------------------------------------------------------------

def select_optimal_cutoff(
    sweep_df: pd.DataFrame,
    min_approval_rate: float = 0.65,
    optimize: str = "profit_usd",
) -> tuple[float, pd.Series]:
    """Select the cutoff that maximises ``optimize`` subject to approval_rate >= min_approval_rate.

    Args:
        sweep_df: DataFrame output from ``sweep_cutoffs()``.
        min_approval_rate: Minimum acceptable approval rate (Hard constraint).
        optimize: Column name to maximise (default: ``profit_usd``).

    Returns:
        Tuple of (optimal_cutoff, row_series_with_all_metrics).
    """
    eligible = sweep_df[sweep_df["approval_rate"] >= min_approval_rate]
    if eligible.empty:
        logger.warning(
            "No cutoff satisfies approval_rate >= %.2f — relaxing to all cutoffs.", min_approval_rate
        )
        eligible = sweep_df

    best_idx = eligible[optimize].idxmax()
    best_row = eligible.loc[best_idx]
    logger.info(
        "Optimal cutoff τ*=%.4f → approval_rate=%.1f%%  NPA=$%.0f  NPA-reduction=%.1f%%  Profit=$%.0f",
        best_row["cutoff"],
        best_row["approval_rate"] * 100,
        best_row["npa_usd"],
        best_row["npa_reduction_pct"],
        best_row["profit_usd"],
    )
    return float(best_row["cutoff"]), best_row


# ---------------------------------------------------------------------------
# LGD sensitivity analysis
# ---------------------------------------------------------------------------

def lgd_sensitivity_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ead: np.ndarray,
    optimal_cutoff: float,
    lgd_values: Sequence[float] = (0.4, 0.6, 0.8),
    interest_margin: float = 0.12,
) -> pd.DataFrame:
    """Compute portfolio metrics at the optimal cutoff across different LGD assumptions.

    This documents how sensitive the NPA figures and profit estimates are to
    the LGD assumption, which is inherently uncertain in GMSC (synthetic EAD).

    Args:
        y_true: Ground-truth labels.
        y_prob: Calibrated probabilities.
        ead: EAD array.
        optimal_cutoff: Selected decision threshold τ*.
        lgd_values: Sequence of LGD fractions to evaluate.
        interest_margin: Interest margin for revenue calculation.

    Returns:
        DataFrame with one row per LGD value showing key portfolio metrics.
    """
    rows = []
    for lgd in lgd_values:
        baseline = portfolio_metrics_at_cutoff(y_true, y_prob, ead, cutoff=1.0, lgd=lgd, interest_margin=interest_margin)
        m = portfolio_metrics_at_cutoff(y_true, y_prob, ead, cutoff=optimal_cutoff, lgd=lgd, interest_margin=interest_margin)
        npa_reduction = (baseline["npa_usd"] - m["npa_usd"]) / baseline["npa_usd"] if baseline["npa_usd"] > 0 else 0.0
        rows.append({
            "lgd": lgd,
            "baseline_npa_usd": round(baseline["npa_usd"], 0),
            "optimal_npa_usd": round(m["npa_usd"], 0),
            "npa_reduction_pct": round(npa_reduction * 100, 2),
            "optimal_profit_usd": round(m["profit_usd"], 0),
            "approval_rate": m["approval_rate"],
        })
    return pd.DataFrame(rows)

