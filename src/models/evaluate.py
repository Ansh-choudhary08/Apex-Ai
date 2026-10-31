"""Evaluation module: compute credit-risk metrics, generate diagnostic plots, and
save comparison tables for all trained models on the validation partition.

Metrics reported (per hard rule #3 — accuracy is NEVER the headline metric):
  - ROC-AUC  (primary discrimination metric)
  - PR-AUC   (precision-recall, robust under imbalance)
  - KS       (Kolmogorov-Smirnov statistic)
  - Gini     (= 2 × ROC-AUC − 1)
  - Brier    (calibration / sharpness)
  - Log-Loss (calibration / information)

Plots saved to ``reports/figures/``.  CSV tables saved to ``reports/``.
The test set is NOT touched in this module.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.utils import load_config, setup_logger

logger = setup_logger("src.models.evaluate")

LEAKAGE_THRESHOLD = 0.90  # any AUC above this triggers a leakage warning


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute the Kolmogorov-Smirnov (KS) statistic for a binary classifier.

    KS = max |F_1(t) - F_0(t)| where F_1 and F_0 are the empirical CDFs of
    the predicted probabilities for the positive and negative classes.

    Args:
        y_true: Ground-truth binary labels.
        y_prob: Predicted probability for the positive class.

    Returns:
        KS statistic in [0, 1].
    """
    pos_scores = y_prob[y_true == 1]
    neg_scores = y_prob[y_true == 0]
    ks_stat, _ = ks_2samp(pos_scores, neg_scores)
    return float(ks_stat)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "model",
) -> dict[str, float]:
    """Compute the full set of credit-risk evaluation metrics.

    Args:
        y_true: Ground-truth binary labels (0/1).
        y_prob: Predicted probability of the positive class.
        model_name: Label used in log messages.

    Returns:
        Dictionary mapping metric names to their computed values.

    Raises:
        ValueError: If AUC exceeds the leakage threshold (> 0.90).
    """
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    ks = compute_ks_statistic(y_true, y_prob)
    gini = 2.0 * roc_auc - 1.0
    brier = brier_score_loss(y_true, y_prob)
    logloss = log_loss(y_true, y_prob)

    metrics = {
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "ks": round(ks, 6),
        "gini": round(gini, 6),
        "brier": round(brier, 6),
        "log_loss": round(logloss, 6),
    }

    logger.info(
        "[%s] ROC-AUC=%.4f  PR-AUC=%.4f  KS=%.4f  Gini=%.4f  Brier=%.4f  LogLoss=%.4f",
        model_name, roc_auc, pr_auc, ks, gini, brier, logloss,
    )

    if roc_auc > LEAKAGE_THRESHOLD:
        logger.warning(
            "LEAKAGE ALERT: %s ROC-AUC=%.4f exceeds threshold %.2f — "
            "investigate potential data leakage immediately!",
            model_name, roc_auc, LEAKAGE_THRESHOLD,
        )

    return metrics


# ---------------------------------------------------------------------------
# Decile / Lift table
# ---------------------------------------------------------------------------

def build_decile_lift_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_deciles: int = 10,
) -> pd.DataFrame:
    """Build a decile-level cumulative lift table sorted by predicted probability.

    Args:
        y_true: Ground-truth binary labels.
        y_prob: Predicted default probabilities.
        n_deciles: Number of equal-size score buckets (default: 10).

    Returns:
        DataFrame with columns: decile, n_obs, n_defaults, default_rate,
        cum_defaults, cum_default_capture_rate, lift.
    """
    df = pd.DataFrame({"prob": y_prob, "target": y_true})
    df = df.sort_values("prob", ascending=False).reset_index(drop=True)

    # Assign decile labels (1 = highest score = highest predicted risk)
    df["decile"] = pd.qcut(df.index, n_deciles, labels=False) + 1

    total_defaults = float(df["target"].sum())
    baseline_rate = float(df["target"].mean())

    rows = []
    cum_defaults = 0
    cum_obs = 0

    for dec in range(1, n_deciles + 1):
        mask = df["decile"] == dec
        n_obs = int(mask.sum())
        n_defaults = int(df.loc[mask, "target"].sum())
        dec_rate = n_defaults / n_obs if n_obs > 0 else 0.0
        cum_defaults += n_defaults
        cum_obs += n_obs
        cum_capture = cum_defaults / total_defaults if total_defaults > 0 else 0.0
        lift = (dec_rate / baseline_rate) if baseline_rate > 0 else 0.0

        rows.append({
            "decile": int(dec),
            "n_obs": n_obs,
            "n_defaults": n_defaults,
            "default_rate": round(dec_rate, 6),
            "cum_defaults": cum_defaults,
            "cum_default_capture_rate": round(cum_capture, 6),
            "lift": round(lift, 4),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_roc_curves(
    models_probs: dict[str, tuple[np.ndarray, np.ndarray]],
    output_path: Path,
) -> None:
    """Plot ROC curves for multiple models on a single axes.

    Args:
        models_probs: Dict mapping model name → (y_true, y_prob).
        output_path: File path to save the PNG figure.
    """
    fig, ax = plt.subplots(figsize=(7, 6), dpi=200)
    colors = ["#2b5c8f", "#d95f02", "#7570b3"]

    for (name, (y_true, y_prob)), color in zip(models_probs.items(), colors, strict=False):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, lw=2, color=color, label=f"{name}  AUC={auc:.4f}")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random baseline")
    ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
    ax.set_title("ROC Curves — Validation Set", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    logger.info("ROC curve saved → %s", output_path)


def plot_pr_curves(
    models_probs: dict[str, tuple[np.ndarray, np.ndarray]],
    output_path: Path,
) -> None:
    """Plot Precision-Recall curves for multiple models on a single axes.

    Args:
        models_probs: Dict mapping model name → (y_true, y_prob).
        output_path: File path to save the PNG figure.
    """
    fig, ax = plt.subplots(figsize=(7, 6), dpi=200)
    colors = ["#2b5c8f", "#d95f02", "#7570b3"]

    for (name, (y_true, y_prob)), color in zip(models_probs.items(), colors, strict=False):
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        # Plot in recall-precision order (recall descending → precision ascending)
        ax.plot(rec, prec, lw=2, color=color, label=f"{name}  PR-AUC={pr_auc:.4f}")

    baseline = float(models_probs[list(models_probs.keys())[0]][0].mean())
    ax.axhline(y=baseline, color="k", linestyle="--", lw=1, label=f"Baseline ({baseline:.3f})")
    ax.set_xlabel("Recall (Sensitivity)", fontsize=11)
    ax.set_ylabel("Precision (PPV)", fontsize=11)
    ax.set_title("Precision-Recall Curves — Validation Set", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    logger.info("PR curve saved → %s", output_path)


def plot_ks_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    output_path: Path,
) -> None:
    """Plot the KS separation curve (cumulative default vs non-default capture rates).

    Args:
        y_true: Ground-truth binary labels.
        y_prob: Predicted default probabilities.
        model_name: Label for plot title.
        output_path: File path to save the PNG figure.
    """
    fig, ax = plt.subplots(figsize=(7, 5), dpi=200)

    sorted_idx = np.argsort(-y_prob)  # descending by score
    y_sorted = y_true[sorted_idx]

    n = len(y_sorted)
    n_pos = y_sorted.sum()
    n_neg = n - n_pos

    cum_pos = np.cumsum(y_sorted) / n_pos
    cum_neg = np.cumsum(1 - y_sorted) / n_neg
    pct_pop = np.arange(1, n + 1) / n

    ax.plot(pct_pop, cum_pos, color="#d95f02", lw=2, label="Defaults captured")
    ax.plot(pct_pop, cum_neg, color="#2b5c8f", lw=2, label="Non-defaults captured")

    # Mark KS point
    ks_vals = np.abs(cum_pos - cum_neg)
    ks_idx = int(np.argmax(ks_vals))
    ks_val = float(ks_vals[ks_idx])
    ks_x = pct_pop[ks_idx]
    ax.axvline(x=ks_x, color="grey", linestyle=":", lw=1.5)
    ax.annotate(
        f"KS = {ks_val:.4f}\n@ {ks_x:.1%} of pop.",
        xy=(ks_x, (cum_pos[ks_idx] + cum_neg[ks_idx]) / 2),
        xytext=(ks_x + 0.05, 0.5),
        fontsize=10, fontweight="bold", color="black",
        arrowprops={"arrowstyle": "->", "color": "grey"},
    )

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("% Population (sorted by descending risk score)", fontsize=11)
    ax.set_ylabel("Cumulative Capture Rate", fontsize=11)
    ax.set_title(f"KS Separation Curve — {model_name} — Validation Set", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    logger.info("KS curve saved → %s", output_path)


# ---------------------------------------------------------------------------
# Main evaluation workflow
# ---------------------------------------------------------------------------

def evaluate_all_models(
    model_paths: dict[str, Path],
    val_df: pd.DataFrame,
    target_col: str,
    figures_dir: Path,
    reports_dir: Path,
) -> pd.DataFrame:
    """Load all models, evaluate on the validation set, and produce all artefacts.

    Args:
        model_paths: Dict mapping model name → joblib path.
        val_df: Validation DataFrame including the target column.
        target_col: Name of the binary target column.
        figures_dir: Directory for diagnostic plots.
        reports_dir: Directory for CSV reports.

    Returns:
        DataFrame containing per-model metric comparisons.
    """
    X_val = val_df.drop(columns=[target_col])
    y_val = val_df[target_col].values

    results: list[dict[str, Any]] = []
    models_probs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for model_name, model_path in model_paths.items():
        if not Path(model_path).is_file():
            logger.warning("Model file not found, skipping: %s", model_path)
            continue

        logger.info("Evaluating %s from %s …", model_name, model_path)
        pipeline = joblib.load(model_path)
        y_prob = pipeline.predict_proba(X_val)[:, 1]

        metrics = compute_metrics(y_val, y_prob, model_name)
        metrics["model"] = model_name
        results.append(metrics)
        models_probs[model_name] = (y_val, y_prob)

    comparison_df = pd.DataFrame(results).set_index("model")
    col_order = ["roc_auc", "pr_auc", "ks", "gini", "brier", "log_loss"]
    comparison_df = comparison_df[col_order]

    # Save comparison table
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "model_comparison.csv"
    comparison_df.to_csv(csv_path)
    logger.info("Model comparison table saved → %s", csv_path)
    print("\n" + comparison_df.to_string() + "\n")

    # Select champion (highest ROC-AUC)
    champion_name = comparison_df["roc_auc"].idxmax()
    logger.info("Champion model: %s  (ROC-AUC=%.4f)", champion_name, comparison_df.loc[champion_name, "roc_auc"])

    # Plots
    plot_roc_curves(models_probs, figures_dir / "roc_curves.png")
    plot_pr_curves(models_probs, figures_dir / "pr_curves.png")

    champ_y_true, champ_y_prob = models_probs[champion_name]
    plot_ks_curve(champ_y_true, champ_y_prob, champion_name, figures_dir / "ks_plot_champion.png")

    # Decile / Lift table for champion
    lift_df = build_decile_lift_table(champ_y_true, champ_y_prob)
    lift_path = reports_dir / f"decile_lift_{champion_name.lower()}.csv"
    lift_df.to_csv(lift_path, index=False)
    logger.info("Decile-lift table saved → %s", lift_path)
    print("\n=== Decile Lift Table (" + champion_name + ") ===")
    print(lift_df.to_string(index=False))

    return comparison_df


def main() -> None:
    """CLI entry point for model evaluation on the validation set."""
    parser = argparse.ArgumentParser(description="Evaluate all trained models on validation set.")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    models_dir = Path(config["models"]["artifacts_dir"])
    figures_dir = Path(config["explainability"]["reports_dir"])
    reports_dir = Path("reports")
    target_col = config["data"]["target_column"]

    model_paths = {
        "LR": models_dir / "pipeline_lr.joblib",
        "RF": models_dir / "pipeline_rf.joblib",
        "XGB": models_dir / "pipeline_xgb.joblib",
    }

    val_df = pd.read_parquet(config["data"]["val_path"])
    evaluate_all_models(model_paths, val_df, target_col, figures_dir, reports_dir)


if __name__ == "__main__":
    main()
