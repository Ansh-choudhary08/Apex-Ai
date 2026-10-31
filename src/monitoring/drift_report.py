"""Drift reporting module: compares reference vs current dataset distributions.

Produces:
  1. Per-feature PSI table with severity labels (stable / warning / alert).
  2. Prediction-score PSI (requires a scoring pipeline to be supplied).
  3. Retrain-trigger decision based on configurable thresholds.
  4. Summary console output and CSV report.

DISCLAIMER: Drift analysis in this project is demonstrated on *simulated* data
shifts. Real-world usage requires genuine production scoring traffic.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.monitoring.psi import PSI_STABLE, PSI_WARNING, compute_dataset_psi, psi_numeric
from src.utils import load_config, setup_logger

logger = setup_logger("src.monitoring.drift_report")


# ---------------------------------------------------------------------------
# Key feature list for retrain-trigger logic
# ---------------------------------------------------------------------------

KEY_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTimes90DaysLate",
    "DebtRatio",
    "MonthlyIncome",
    "age",
    "TotalPastDue",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
]


# ---------------------------------------------------------------------------
# Retrain trigger logic
# ---------------------------------------------------------------------------

def evaluate_retrain_trigger(
    psi_df: pd.DataFrame,
    score_psi: float | None = None,
    auc_drop: float | None = None,
    key_features: list[str] | None = None,
    psi_alert_threshold: float = PSI_WARNING,
    min_alerted_key_features: int = 2,
    auc_drop_threshold: float = 0.03,
) -> tuple[bool, list[str]]:
    """Evaluate whether the drift signal warrants a model retraining trigger.

    Trigger fires if ANY of the following conditions is met:
      (A) PSI > psi_alert_threshold on >= min_alerted_key_features key features.
      (B) auc_drop > auc_drop_threshold (champion AUC on current data dropped).

    Args:
        psi_df: Output of ``compute_dataset_psi``.
        score_psi: Optional PSI of the model's predicted probability scores.
        auc_drop: Optional drop in AUC from baseline (positive = AUC decreased).
        key_features: Business-critical features to monitor for trigger (A).
        psi_alert_threshold: PSI level considered an alert for trigger (A).
        min_alerted_key_features: Minimum number of key features above threshold.
        auc_drop_threshold: AUC drop threshold for trigger (B).

    Returns:
        Tuple of (trigger_fired: bool, reasons: List[str]).
    """
    if key_features is None:
        key_features = KEY_FEATURES

    reasons: list[str] = []

    # Condition A: key feature PSI alerts
    key_psi = psi_df[psi_df["feature"].isin(key_features)]
    alerted_features = key_psi[key_psi["psi"] >= psi_alert_threshold]["feature"].tolist()
    if len(alerted_features) >= min_alerted_key_features:
        reasons.append(
            f"Condition A: PSI >= {psi_alert_threshold} on {len(alerted_features)} key features: "
            f"{alerted_features}"
        )

    # Condition B: AUC drop
    if auc_drop is not None and auc_drop > auc_drop_threshold:
        reasons.append(
            f"Condition B: AUC drop {auc_drop:.4f} > threshold {auc_drop_threshold}"
        )

    # Condition C: prediction score PSI alert
    if score_psi is not None and score_psi >= psi_alert_threshold:
        reasons.append(
            f"Condition C: Prediction score PSI {score_psi:.4f} >= {psi_alert_threshold}"
        )

    trigger_fired = len(reasons) > 0

    if trigger_fired:
        logger.warning("RETRAIN TRIGGER FIRED: %d condition(s) met.", len(reasons))
        for r in reasons:
            logger.warning("  -> %s", r)
    else:
        logger.info("No retrain trigger: drift within acceptable bounds.")

    return trigger_fired, reasons


# ---------------------------------------------------------------------------
# Scoring PSI helper
# ---------------------------------------------------------------------------

def compute_score_psi(
    pipeline,
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    target_col: str,
    n_bins: int = 10,
) -> float:
    """Compute PSI on the model's predicted probabilities.

    Comparing the predicted score distributions detects concept drift
    (the model perceives the populations as different) even before
    evaluating against true labels.

    Args:
        pipeline: Fitted sklearn Pipeline with ``predict_proba``.
        reference_df: Reference DataFrame (includes target col, which is dropped).
        current_df: Current DataFrame (includes target col, which is dropped).
        target_col: Name of the target column to exclude.
        n_bins: Number of quantile bins.

    Returns:
        Scalar PSI of predicted probability distributions.
    """
    X_ref = reference_df.drop(columns=[target_col], errors="ignore")
    X_cur = current_df.drop(columns=[target_col], errors="ignore")

    ref_scores = pipeline.predict_proba(X_ref)[:, 1]
    cur_scores = pipeline.predict_proba(X_cur)[:, 1]

    score_psi, _ = psi_numeric(ref_scores, cur_scores, n_bins=n_bins)
    logger.info("Prediction score PSI = %.4f", score_psi)
    return score_psi


# ---------------------------------------------------------------------------
# PSI bar chart
# ---------------------------------------------------------------------------

def plot_psi_summary(
    psi_df: pd.DataFrame,
    output_path: Path,
    score_psi: float | None = None,
    top_n: int = 15,
) -> None:
    """Horizontal bar chart of PSI values, colour-coded by severity."""
    display = psi_df.head(top_n).copy().iloc[::-1]  # top PSI at top of chart

    colors = {
        "stable":  "#2b9348",
        "warning": "#f4a261",
        "alert":   "#d62828",
    }
    bar_colors = [colors[s] for s in display["severity"]]

    fig, ax = plt.subplots(figsize=(10, max(5, len(display) * 0.45)), dpi=180)
    bars = ax.barh(display["feature"], display["psi"], color=bar_colors, edgecolor="white")

    # Threshold lines
    ax.axvline(PSI_STABLE,  color="orange", lw=1.4, linestyle="--", label=f"Warning threshold ({PSI_STABLE})")
    ax.axvline(PSI_WARNING, color="red",    lw=1.4, linestyle="--", label=f"Alert threshold ({PSI_WARNING})")

    # Labels
    for bar, val in zip(bars, display["psi"], strict=False):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8)

    if score_psi is not None:
        ax.axvline(score_psi, color="#6a0dad", lw=1.8, linestyle=":",
                   label=f"Score PSI={score_psi:.3f}")

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=colors["stable"],  label="Stable (PSI < 0.10)"),
        Patch(facecolor=colors["warning"], label="Warning (0.10 - 0.25)"),
        Patch(facecolor=colors["alert"],   label="Alert (PSI > 0.25)"),
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc="lower right")
    ax.set_xlabel("PSI Value", fontsize=11)
    ax.set_title(
        "Population Stability Index by Feature\n(Simulated Drift Scenario)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    logger.info("PSI summary plot saved -> %s", output_path)


# ---------------------------------------------------------------------------
# Main drift report orchestrator
# ---------------------------------------------------------------------------

def generate_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    config: dict[str, Any],
    pipeline=None,
    auc_drop: float | None = None,
    output_dir: Path | None = None,
    label: str = "simulated_drift",
) -> dict[str, Any]:
    """Full drift report: PSI scan, score PSI, retrain trigger, plots, CSV.

    Args:
        reference_df: Training (reference) DataFrame including target column.
        current_df: Current / shifted DataFrame including target column.
        config: Project config dictionary.
        pipeline: Optional fitted serving pipeline for score-PSI computation.
        auc_drop: Optional AUC drop relative to training baseline (positive = worse).
        output_dir: Directory for CSV and plot outputs.
        label: Short string appended to output file names.

    Returns:
        Dictionary with keys: psi_df, score_psi, trigger_fired, trigger_reasons.
    """
    target_col = config["data"]["target_column"]
    monitoring_cfg = config.get("monitoring", {})

    if output_dir is None:
        output_dir = Path(monitoring_cfg.get("report_output_dir", "reports/drift"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Feature columns only (drop target for PSI)
    feature_cols = [c for c in reference_df.columns if c != target_col]
    ref_features = reference_df[feature_cols]
    cur_features = current_df[[c for c in feature_cols if c in current_df.columns]]

    # PSI scan
    logger.info("Running PSI scan over %d features …", len(feature_cols))
    psi_df = compute_dataset_psi(ref_features, cur_features)

    # Prediction score PSI
    score_psi: float | None = None
    if pipeline is not None:
        try:
            score_psi = compute_score_psi(pipeline, reference_df, current_df, target_col)
        except Exception as exc:
            logger.warning("Could not compute score PSI: %s", exc)

    # Retrain trigger
    trigger_fired, trigger_reasons = evaluate_retrain_trigger(
        psi_df,
        score_psi=score_psi,
        auc_drop=auc_drop,
    )

    # Save CSV
    csv_path = output_dir / f"psi_report_{label}.csv"
    psi_df.to_csv(csv_path, index=False)
    logger.info("PSI report saved -> %s", csv_path)

    # Plot
    plot_path = output_dir / f"psi_chart_{label}.png"
    plot_psi_summary(psi_df, plot_path, score_psi=score_psi)

    # Print summary
    print(f"\n=== DRIFT REPORT: {label.upper()} ===")
    print(f"  Reference rows : {len(reference_df):,}")
    print(f"  Current rows   : {len(current_df):,}")
    print("\n  Top 10 features by PSI:")
    print(psi_df.head(10)[["feature", "psi", "severity", "test_type", "p_value"]].to_string(index=False))
    if score_psi is not None:
        print(f"\n  Prediction Score PSI : {score_psi:.4f} "
              f"({'ALERT' if score_psi >= PSI_WARNING else 'WARNING' if score_psi >= PSI_STABLE else 'stable'})")
    print(f"\n  RETRAIN TRIGGER: {'YES — ' + str(len(trigger_reasons)) + ' condition(s)' if trigger_fired else 'NO'}")
    for r in trigger_reasons:
        print(f"    -> {r}")

    return {
        "psi_df": psi_df,
        "score_psi": score_psi,
        "trigger_fired": trigger_fired,
        "trigger_reasons": trigger_reasons,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI entry point for drift reporting."""
    parser = argparse.ArgumentParser(description="Generate drift report comparing reference vs current data.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--current", default=None,
                        help="Path to current dataset parquet. Defaults to simulate_drift output.")
    parser.add_argument("--label", default="drift_report")
    args = parser.parse_args()

    config = load_config(args.config)

    reference_df = pd.read_parquet(config["monitoring"]["reference_data_path"])
    current_path = args.current or "data/interim/shifted_test.parquet"
    current_df   = pd.read_parquet(current_path)

    model_path = Path(config["api"]["model_path"])
    pipeline = joblib.load(model_path) if model_path.is_file() else None
    if pipeline is None:
        logger.warning("No pipeline found at %s — score PSI skipped.", model_path)

    generate_drift_report(
        reference_df, current_df, config,
        pipeline=pipeline,
        label=args.label,
    )


if __name__ == "__main__":
    main()

