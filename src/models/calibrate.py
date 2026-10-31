"""Calibration module: apply isotonic regression to the champion XGBoost pipeline
and produce a reliability (calibration) curve before vs after calibration.

Isotonic calibration is fitted on the *validation* set using ``cv='prefit'``,
which treats the incoming pipeline as already-trained and only learns a
monotone mapping from raw predicted probabilities to calibrated probabilities.
This is the correct approach when: (a) the model is already trained, and (b) we
have a dedicated held-out partition (val) for calibration.

IMPORTANT: The *test* set is NOT used here.  Calibration is fit on val only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.pipeline import Pipeline

from src.utils import load_config, setup_logger

logger = setup_logger("src.models.calibrate")


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def calibrate_model(
    pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    method: str = "isotonic",
) -> CalibratedClassifierCV:
    """Wrap the supplied pipeline in an isotonic (or sigmoid) calibrator and
    fit on the validation partition.

    The ``CalibratedClassifierCV`` with ``cv='prefit'`` treats the base
    estimator as already fitted and only learns the calibration mapping from
    the validation data.

    Args:
        pipeline: Already-fitted sklearn Pipeline (preprocessor + classifier).
        X_val: Raw validation features (NOT pre-transformed).
        y_val: Validation binary target array.
        method: Calibration method — ``"isotonic"`` (non-parametric, preferred
            for large datasets) or ``"sigmoid"`` (Platt scaling).

    Returns:
        Fitted ``CalibratedClassifierCV`` that wraps the full pipeline.
        Calling ``.predict_proba(X_raw)`` on it returns calibrated probabilities.
    """
    logger.info(
        "Fitting %s calibration on %d validation rows …", method.upper(), len(X_val)
    )
    calibrated = CalibratedClassifierCV(pipeline, cv="prefit", method=method)
    calibrated.fit(X_val, y_val)
    logger.info("Calibration complete.")
    return calibrated


# ---------------------------------------------------------------------------
# Reliability curve
# ---------------------------------------------------------------------------

def plot_reliability_curve(
    y_true: np.ndarray,
    y_prob_raw: np.ndarray,
    y_prob_calibrated: np.ndarray,
    model_name: str,
    output_path: Path,
    n_bins: int = 15,
) -> None:
    """Plot reliability (calibration) curves before and after isotonic calibration.

    A perfectly calibrated model lies on the diagonal y = x.  Points above the
    diagonal indicate under-confidence; points below indicate over-confidence.

    Args:
        y_true: Ground-truth binary labels.
        y_prob_raw: Uncalibrated predicted probabilities.
        y_prob_calibrated: Post-calibration predicted probabilities.
        model_name: Label for plot title.
        output_path: Destination PNG path.
        n_bins: Number of calibration bins.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=200)

    # --- Panel 1: Reliability diagram ---
    ax = axes[0]
    frac_pos_raw, mean_pred_raw = calibration_curve(y_true, y_prob_raw, n_bins=n_bins, strategy="uniform")
    frac_pos_cal, mean_pred_cal = calibration_curve(y_true, y_prob_calibrated, n_bins=n_bins, strategy="uniform")

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
    ax.plot(mean_pred_raw, frac_pos_raw, "o-", color="#d95f02", lw=2, ms=5, label="Before calibration")
    ax.plot(mean_pred_cal, frac_pos_cal, "s-", color="#2b5c8f", lw=2, ms=5, label="After isotonic calibration")

    ax.set_xlabel("Mean Predicted Probability", fontsize=11)
    ax.set_ylabel("Fraction of Positives (Actual)", fontsize=11)
    ax.set_title(f"Reliability Diagram — {model_name}", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    # --- Panel 2: Score distribution histograms ---
    ax2 = axes[1]
    bins = np.linspace(0, 1, 40)
    ax2.hist(y_prob_raw[y_true == 0], bins=bins, alpha=0.55, color="#2b5c8f", label="Non-default (raw)", density=True)
    ax2.hist(y_prob_raw[y_true == 1], bins=bins, alpha=0.55, color="#d95f02", label="Default (raw)", density=True)
    ax2.hist(y_prob_calibrated[y_true == 1], bins=bins, alpha=0.35, color="#1b9e77",
             label="Default (calibrated)", density=True, linestyle="--", edgecolor="green")

    ax2.set_xlabel("Predicted Default Probability", fontsize=11)
    ax2.set_ylabel("Density", fontsize=11)
    ax2.set_title("Score Distribution by True Class", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9)

    plt.suptitle(f"Calibration Analysis — {model_name} on Validation Set", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    logger.info("Reliability curve saved → %s", output_path)


# ---------------------------------------------------------------------------
# Main calibration workflow
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI entry point: calibrate the champion XGBoost pipeline on the val set."""
    parser = argparse.ArgumentParser(description="Calibrate the champion model with isotonic regression.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--model",
        default=None,
        help="Path to the champion pipeline joblib (defaults to config api.model_path).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    models_dir = Path(config["models"]["artifacts_dir"])
    figures_dir = Path(config["explainability"]["reports_dir"])
    target_col = config["data"]["target_column"]

    # Load the best (uncalibrated) XGB pipeline
    xgb_path = models_dir / "pipeline_xgb.joblib"
    logger.info("Loading champion model from: %s", xgb_path)
    pipeline = joblib.load(xgb_path)

    # Load validation data
    val_df = pd.read_parquet(config["data"]["val_path"])
    X_val = val_df.drop(columns=[target_col])
    y_val = val_df[target_col].values

    # Uncalibrated predictions
    y_prob_raw = pipeline.predict_proba(X_val)[:, 1]

    # Fit isotonic calibration
    calibrated_model = calibrate_model(pipeline, X_val, y_val, method="isotonic")

    # Calibrated predictions
    y_prob_cal = calibrated_model.predict_proba(X_val)[:, 1]

    # Metrics comparison
    from src.models.evaluate import compute_metrics
    raw_metrics = compute_metrics(y_val, y_prob_raw, "XGB-Uncalibrated")
    cal_metrics = compute_metrics(y_val, y_prob_cal, "XGB-Calibrated")

    print("\n=== Calibration Impact (Validation Set) ===")
    print(f"{'Metric':<15} {'Before':>12} {'After':>12}")
    print("-" * 40)
    for key in ["roc_auc", "pr_auc", "ks", "brier", "log_loss"]:
        print(f"{key:<15} {raw_metrics[key]:>12.6f} {cal_metrics[key]:>12.6f}")

    # Save calibrated model (this is the production-serving artifact)
    cal_path = models_dir / "pipeline_calibrated_xgboost.joblib"
    joblib.dump(calibrated_model, cal_path)
    logger.info("Calibrated champion pipeline saved → %s", cal_path)

    # Plot reliability curve
    plot_reliability_curve(
        y_val, y_prob_raw, y_prob_cal,
        model_name="XGBoost",
        output_path=figures_dir / "reliability_curve.png",
    )


if __name__ == "__main__":
    main()
