"""NPA Simulation & Final Test-Set Evaluation Script.

This script performs two tasks that require touching the held-out test set:

1.  FINAL MODEL METRICS  (first and only evaluation on the test partition)
    -----------------------------------------------------------------------
    ROC-AUC, PR-AUC, KS statistic, Gini, Brier score, and Log-Loss for
    all three trained models (LR, RF, XGBoost calibrated), saved to
    ``reports/final_test_metrics.csv``.

    Leakage guard: if any model AUC > 0.90 execution halts immediately.

2.  NPA BACK-TEST SIMULATION  (on the calibrated XGBoost champion)
    -----------------------------------------------------------------------
    Using a fully documented synthetic EAD (see assumption block below),
    sweeps decision cutoffs 0.01–0.50, computes at each:
      - Approval rate, NPA (= sum EAD*LGD over approved defaulters),
        revenue, expected portfolio profit, NPA reduction vs approve-all.
    Selects τ* maximising profit subject to approval_rate ≥ 65 %.
    Produces:
      - ``reports/npa_cutoff_sweep.csv``   – full sweep table
      - ``reports/npa_lgd_sensitivity.csv``– sensitivity over LGD ∈ {0.4, 0.6, 0.8}
      - ``reports/figures/npa_approval_curve.png``
      - ``reports/figures/npa_profit_curve.png``
      - ``reports/figures/npa_lgd_sensitivity.png``

=== ASSUMPTIONS (document faithfully per Hard Rule #8) ======================
EAD:  MonthlyIncome * 3, clipped to [1 000, 50 000].
      Missing income → training-set median (loaded from the TRAINING split
      to avoid any test-set leakage in the imputation step).
LGD:  0.60 (base case); sensitivity over {0.40, 0.60, 0.80}.
Margin: 12 % of EAD earned on each approved, non-defaulting loan.
NPA:  Defined as Σ (EAD_i × LGD) for approved loans where y_i = 1.
Baseline: approve-all policy (cutoff = 1.0).
Interpretation: all NPA and profit figures are SIMULATED. They do not
represent actual portfolio losses and should not be used for real
financial decisions without actuarial validation.
=============================================================================
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from src.models.threshold import (
    compute_ead,
    lgd_sensitivity_table,
    select_optimal_cutoff,
    sweep_cutoffs,
)
from src.utils import load_config, set_seed, setup_logger

logger = setup_logger("src.models.npa_simulation")

LEAKAGE_AUC_CEILING = 0.90


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compute_ks(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    pos = y_prob[y_true == 1]
    neg = y_prob[y_true == 0]
    stat, _ = ks_2samp(pos, neg)
    return float(stat)


def _load_pipeline(path: Path) -> Any:
    if not path.is_file():
        logger.error("Model artifact not found: %s", path)
        return None
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Final test-set metrics
# ---------------------------------------------------------------------------

def evaluate_on_test(
    model_paths: dict[str, Path],
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> pd.DataFrame:
    """Evaluate all models on the held-out test set. Called ONCE.

    Args:
        model_paths: Mapping of model name → path to .joblib pipeline.
        X_test: Raw test features (no target column).
        y_test: Ground-truth binary labels.

    Returns:
        DataFrame with one row per model, indexed by model name.

    Raises:
        SystemExit: If any model AUC exceeds LEAKAGE_AUC_CEILING (Hard Rule #10).
    """
    records: list[dict[str, Any]] = []
    for name, path in model_paths.items():
        pipe = _load_pipeline(path)
        if pipe is None:
            logger.warning("Skipping %s – pipeline file missing.", name)
            continue

        y_prob = pipe.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc  = average_precision_score(y_test, y_prob)
        ks      = _compute_ks(y_test, y_prob)
        gini    = 2.0 * roc_auc - 1.0
        brier   = brier_score_loss(y_test, y_prob)
        logloss = log_loss(y_test, y_prob)

        logger.info(
            "[TEST] %s → ROC-AUC=%.4f  PR-AUC=%.4f  KS=%.4f  Gini=%.4f  Brier=%.4f  LogLoss=%.4f",
            name, roc_auc, pr_auc, ks, gini, brier, logloss,
        )

        if roc_auc >= LEAKAGE_AUC_CEILING:
            logger.error(
                "HALT: %s test AUC=%.4f exceeds leakage ceiling %.2f. "
                "Investigate for data leakage immediately.",
                name, roc_auc, LEAKAGE_AUC_CEILING,
            )
            sys.exit(1)

        records.append({
            "model": name,
            "roc_auc": round(roc_auc, 6),
            "pr_auc": round(pr_auc, 6),
            "ks": round(ks, 6),
            "gini": round(gini, 6),
            "brier": round(brier, 6),
            "log_loss": round(logloss, 6),
        })

    df = pd.DataFrame(records).set_index("model")
    return df


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _fmt_millions(x: float, _pos: Any) -> str:
    return f"${x/1e6:.1f}M" if abs(x) >= 1e6 else f"${x/1e3:.0f}K"


def plot_npa_approval_curve(
    sweep_df: pd.DataFrame,
    optimal_cutoff: float,
    output_path: Path,
) -> None:
    """NPA reduction (%) and approval rate (%) vs decision cutoff."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax1 = plt.subplots(figsize=(10, 5), dpi=200)
    ax2 = ax1.twinx()

    ax1.plot(sweep_df["cutoff"], sweep_df["npa_reduction_pct"],
             color="#d95f02", lw=2.2, label="NPA Reduction (%)")
    ax2.plot(sweep_df["cutoff"], sweep_df["approval_rate"] * 100,
             color="#2b5c8f", lw=2.2, linestyle="--", label="Approval Rate (%)")

    ax1.axvline(optimal_cutoff, color="#1b9e77", lw=1.8, linestyle=":",
                label=f"Optimal τ*={optimal_cutoff:.3f}")
    ax1.axhline(30, color="#d95f02", lw=0.9, linestyle="--", alpha=0.5, label="30 % NPA target")
    ax2.axhline(65, color="#2b5c8f", lw=0.9, linestyle="--", alpha=0.5, label="65 % min approval")

    ax1.set_xlabel("Decision Cutoff (P[default] threshold)", fontsize=11)
    ax1.set_ylabel("NPA Reduction vs Approve-All (%)", color="#d95f02", fontsize=11)
    ax2.set_ylabel("Approval Rate (%)", color="#2b5c8f", fontsize=11)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="center left")

    plt.title(
        "NPA Reduction & Approval Rate vs Decision Cutoff\n"
        "(Simulated — see ASSUMPTIONS in script header)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    logger.info("Saved NPA/approval curve → %s", output_path)


def plot_profit_curve(
    sweep_df: pd.DataFrame,
    optimal_cutoff: float,
    output_path: Path,
) -> None:
    """Portfolio profit vs cutoff with optimal point highlighted."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=200)
    color_eligible = np.where(sweep_df["approval_rate"] >= 0.65, "#2b5c8f", "#aaaaaa")

    for i in range(len(sweep_df) - 1):
        ax.plot(
            sweep_df["cutoff"].iloc[i:i+2],
            sweep_df["profit_usd"].iloc[i:i+2],
            color=color_eligible[i], lw=2,
        )

    opt_row = sweep_df[sweep_df["cutoff"].round(4) == round(optimal_cutoff, 4)]
    if not opt_row.empty:
        ax.scatter(opt_row["cutoff"], opt_row["profit_usd"],
                   color="#d95f02", zorder=5, s=80, label=f"Optimal τ*={optimal_cutoff:.3f}")

    baseline_profit = float(sweep_df["baseline_profit_usd"].iloc[0])
    ax.axhline(baseline_profit, color="grey", lw=1.2, linestyle="--",
               label=f"Approve-all baseline (${baseline_profit:,.0f})")

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="#2b5c8f", lw=2, label="Approval rate ≥ 65% (eligible)"),
        Line2D([0], [0], color="#aaaaaa", lw=2, label="Approval rate < 65% (ineligible)"),
        Line2D([0], [0], color="grey", lw=1.2, linestyle="--", label=f"Approve-all (${baseline_profit:,.0f})"),
        Line2D([0], [0], color="#d95f02", marker="o", lw=0, markersize=8, label=f"Optimal τ*={optimal_cutoff:.3f}"),
    ]
    ax.legend(handles=legend_elements, fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_millions))
    ax.set_xlabel("Decision Cutoff (P[default] threshold)", fontsize=11)
    ax.set_ylabel("Expected Portfolio Profit (USD)", fontsize=11)
    plt.title(
        "Expected Portfolio Profit vs Decision Cutoff\n"
        "(Simulated — EAD=clip(Income×3,1K,50K), LGD=0.60, margin=12%)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    logger.info("Saved profit curve → %s", output_path)


def plot_lgd_sensitivity(
    lgd_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Bar chart of NPA and profit across LGD sensitivity scenarios."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lgd_labels = [f"LGD={v:.0%}" for v in lgd_df["lgd"]]
    x = np.arange(len(lgd_labels))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=200)

    # NPA: baseline vs optimal
    axes[0].bar(x - width/2, lgd_df["baseline_npa_usd"] / 1e6, width,
                label="Approve-all (baseline)", color="#aaaaaa", edgecolor="white")
    axes[0].bar(x + width/2, lgd_df["optimal_npa_usd"] / 1e6, width,
                label="At optimal τ*", color="#d95f02", edgecolor="white")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(lgd_labels, fontsize=10)
    axes[0].set_ylabel("Simulated NPA ($ millions)", fontsize=11)
    axes[0].set_title("NPA by LGD Scenario", fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=9)
    for i, (_b, o, r) in enumerate(zip(
        lgd_df["baseline_npa_usd"], lgd_df["optimal_npa_usd"], lgd_df["npa_reduction_pct"], strict=False
    )):
        axes[0].text(i + width/2, o / 1e6 + 0.05, f"−{r:.1f}%", ha="center", fontsize=8, color="#d95f02")

    # Profit at optimal τ*
    axes[1].bar(x, lgd_df["optimal_profit_usd"] / 1e6, color="#2b5c8f", edgecolor="white")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(lgd_labels, fontsize=10)
    axes[1].set_ylabel("Simulated Portfolio Profit ($ millions)", fontsize=11)
    axes[1].set_title("Profit at Optimal τ* by LGD Scenario", fontsize=12, fontweight="bold")

    fig.suptitle(
        "LGD Sensitivity Analysis — Simulated NPA & Profit\n"
        r"(EAD = clip(MonthlyIncome×3, \$1K–\$50K))",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    logger.info("Saved LGD sensitivity chart → %s", output_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run final test evaluation and NPA simulation. Touches test set ONCE."""
    parser = argparse.ArgumentParser(description="Final test evaluation + NPA back-test simulation.")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = config["reproducibility"]["seed"]
    set_seed(seed)

    # ---- Paths ----------------------------------------------------------
    models_dir  = Path(config["models"]["artifacts_dir"])
    figures_dir = Path(config["explainability"]["reports_dir"])
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    target_col   = config["data"]["target_column"]
    income_col   = "MonthlyIncome"

    cost_cfg     = config["cost_evaluation"]
    ead_mult     = float(cost_cfg["ead_multiplier"])
    ead_min      = float(cost_cfg["ead_min"])
    ead_max      = float(cost_cfg["ead_max"])
    lgd_base     = float(cost_cfg["lgd"])
    margin       = float(cost_cfg["interest_margin"])
    min_appr     = float(cost_cfg["min_approval_rate"])
    lgd_vals     = [float(v) for v in cost_cfg["lgd_sensitivity"]]
    sweep_lo     = float(cost_cfg["cutoff_sweep_lo"])
    sweep_hi     = float(cost_cfg["cutoff_sweep_hi"])
    sweep_steps  = int(cost_cfg["cutoff_sweep_steps"])
    target_npa_r = float(cost_cfg["target_npa_reduction_pct"])

    # ---- Load training set (for income median fallback) -----------------
    logger.info("Loading training split for income median computation …")
    train_df = pd.read_parquet(config["data"]["train_path"])
    income_median = float(train_df[income_col].median())
    logger.info("Training-set income median = $%.0f (used for EAD imputation on test)", income_median)

    # ---- Load test set (FIRST AND ONLY TIME) ----------------------------
    logger.info("=" * 70)
    logger.info("LOADING HELD-OUT TEST SET — this is the first and only access.")
    logger.info("=" * 70)
    test_df = pd.read_parquet(config["data"]["test_path"])
    X_test  = test_df.drop(columns=[target_col])
    y_test  = test_df[target_col].values
    logger.info(
        "Test set: %d rows, %.2f%% default rate",
        len(test_df), 100 * y_test.mean(),
    )

    # ---- Compute EAD for test set (training median imputation) ----------
    ead = compute_ead(
        X_test,
        income_col=income_col,
        ead_multiplier=ead_mult,
        ead_min=ead_min,
        ead_max=ead_max,
        income_median_fallback=income_median,
    )
    logger.info("EAD stats: min=$%.0f  median=$%.0f  mean=$%.0f  max=$%.0f",
                ead.min(), np.median(ead), ead.mean(), ead.max())

    # ---- Final test-set metrics for all models --------------------------
    model_paths = {
        "LogisticRegression": models_dir / "pipeline_lr.joblib",
        "RandomForest":       models_dir / "pipeline_rf.joblib",
        "XGBoost_calibrated": models_dir / "pipeline_calibrated_xgboost.joblib",
    }
    logger.info("Evaluating all models on the test set …")
    test_metrics_df = evaluate_on_test(model_paths, X_test, y_test)
    metrics_path = reports_dir / "final_test_metrics.csv"
    test_metrics_df.to_csv(metrics_path)
    logger.info("Final test metrics saved → %s", metrics_path)
    print("\n=== FINAL TEST-SET METRICS (HELD-OUT — NEVER SEEN BEFORE) ===")
    print(test_metrics_df.to_string())

    # Check target
    champion_auc = test_metrics_df.loc["XGBoost_calibrated", "roc_auc"]
    if champion_auc >= 0.85:
        logger.info("✓ Champion test ROC-AUC=%.4f meets target ≥ 0.85", champion_auc)
    else:
        logger.warning("✗ Champion test ROC-AUC=%.4f BELOW target 0.85", champion_auc)

    # ---- NPA simulation (calibrated XGBoost champion) -------------------
    cal_pipe_path = models_dir / "pipeline_calibrated_xgboost.joblib"
    if not cal_pipe_path.is_file():
        logger.error("Calibrated XGBoost pipeline missing at %s — cannot run NPA simulation.", cal_pipe_path)
        sys.exit(1)

    cal_pipe = joblib.load(cal_pipe_path)
    y_prob_cal = cal_pipe.predict_proba(X_test)[:, 1]

    logger.info("Running cutoff sweep [%.2f, %.2f] with %d steps …", sweep_lo, sweep_hi, sweep_steps)
    sweep_df = sweep_cutoffs(
        y_test, y_prob_cal, ead,
        lgd=lgd_base, interest_margin=margin,
        lo=sweep_lo, hi=sweep_hi, n_steps=sweep_steps,
    )

    # Save sweep table
    sweep_path = reports_dir / "npa_cutoff_sweep.csv"
    sweep_df.to_csv(sweep_path, index=False)
    logger.info("Cutoff sweep table saved → %s", sweep_path)

    # Select optimal cutoff
    optimal_cutoff, opt_row = select_optimal_cutoff(sweep_df, min_approval_rate=min_appr)
    baseline_npa = float(opt_row["baseline_npa_usd"])
    achieved_reduction = float(opt_row["npa_reduction_pct"])

    # Print summary table (key cutoffs)
    key_cutoffs = [0.05, 0.10, 0.15, 0.20, round(optimal_cutoff, 2), 0.30, 0.40, 0.50]
    display_rows = []
    for kc in sorted(set(key_cutoffs)):
        closest = sweep_df.iloc[(sweep_df["cutoff"] - kc).abs().argsort().iloc[0]]
        display_rows.append(closest)
    display_df = pd.DataFrame(display_rows)[
        ["cutoff", "approval_rate", "n_approved", "n_defaults_approved",
         "npa_usd", "npa_reduction_pct", "profit_usd"]
    ].drop_duplicates("cutoff").reset_index(drop=True)

    print("\n=== NPA SIMULATION - KEY CUTOFF SUMMARY (LGD=0.60, Margin=12%) ===")
    print(display_df.to_string(index=False))
    print(f"\n  Optimal cutoff = {optimal_cutoff:.4f}")
    print(f"  Approval rate  = {opt_row['approval_rate']*100:.1f}%")
    print(f"  NPA            = ${opt_row['npa_usd']:,.0f}  (vs approve-all baseline ${baseline_npa:,.0f})")
    print(f"  NPA reduction  = {achieved_reduction:.1f}%  (target >= {target_npa_r:.0f}%)")
    print(f"  Portfolio profit = ${opt_row['profit_usd']:,.0f}")
    if achieved_reduction >= target_npa_r:
        print(f"  [PASS] Target NPA reduction of {target_npa_r:.0f}% ACHIEVED")
    else:
        print(f"  [NOTE] NPA reduction of {target_npa_r:.0f}% not met with >=65% approval constraint")

    # ---- LGD sensitivity ------------------------------------------------
    lgd_df = lgd_sensitivity_table(
        y_test, y_prob_cal, ead, optimal_cutoff,
        lgd_values=lgd_vals, interest_margin=margin,
    )
    lgd_path = reports_dir / "npa_lgd_sensitivity.csv"
    lgd_df.to_csv(lgd_path, index=False)
    logger.info("LGD sensitivity table saved -> %s", lgd_path)
    print("\n=== LGD SENSITIVITY AT OPTIMAL CUTOFF ===")
    print(lgd_df.to_string(index=False))

    # ---- Plots ----------------------------------------------------------
    plot_npa_approval_curve(sweep_df, optimal_cutoff, figures_dir / "npa_approval_curve.png")
    plot_profit_curve(sweep_df, optimal_cutoff, figures_dir / "npa_profit_curve.png")
    plot_lgd_sensitivity(lgd_df, figures_dir / "npa_lgd_sensitivity.png")

    print(f"\nAll outputs written to {reports_dir}/ and {figures_dir}/")


if __name__ == "__main__":
    main()
