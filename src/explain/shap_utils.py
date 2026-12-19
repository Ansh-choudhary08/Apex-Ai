"""SHAP Explainability Module: TreeExplainer analysis and Reason Codes for Credit Risk.

This module provides model explainability for the champion XGBoost model:
- Global feature importance (beeswarm summary plot, mean |SHAP| bar plot).
- Feature dependence plots for top risk drivers.
- Local sample explanation and positive SHAP contributions
  via ``get_reason_codes(row, top_k=3)``.

All transformations adhere to Hard Rule #1 (no leakage: preprocessors fit on train only).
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
import shap
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.utils import load_config, setup_logger

logger = setup_logger("src.explain.shap_utils")

# Feature names emitted by the tree preprocessing pipeline in order
EXPECTED_TREE_FEATURE_NAMES: list[str] = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
    "NumberOfTime30-59DaysPastDueNotWorse__sentinel_flag",
    "NumberOfTimes90DaysLate__sentinel_flag",
    "NumberOfTime60-89DaysPastDueNotWorse__sentinel_flag",
    "HasMissingIncome",
    "TotalPastDue",
    "HasPastDue",
    "IncomePerDependent",
    "DebtToIncomeProxy",
]

# Describe the measured contribution without inferring personal circumstances.
REASON_CODE_MAPPINGS = {
    "RevolvingUtilizationOfUnsecuredLines": "Revolving credit utilization",
    "TotalPastDue": "Total late payment count",
    "HasPastDue": "Late payment indicator",
    "NumberOfTimes90DaysLate": "Payments late by 90 days or more",
    "NumberOfTime30-59DaysPastDueNotWorse": "Payments late by 30–59 days",
    "NumberOfTime60-89DaysPastDueNotWorse": "Payments late by 60–89 days",
    "DebtRatio": "Reported debt ratio",
    "DebtToIncomeProxy": "Income-adjusted debt ratio",
    "age": "Age in years",
    "MonthlyIncome": "Monthly income",
    "HasMissingIncome": "Missing income indicator",
    "IncomePerDependent": "Income per household member",
    "NumberOfOpenCreditLinesAndLoans": "Open credit lines and loans",
    "NumberRealEstateLoansOrLines": "Real estate loan count",
    "NumberOfDependents": "Dependent count",
    "NumberOfTimes90DaysLate__sentinel_flag": "90+ day reporting flag",
    "NumberOfTime30-59DaysPastDueNotWorse__sentinel_flag": "30–59 day reporting flag",
    "NumberOfTime60-89DaysPastDueNotWorse__sentinel_flag": "60–89 day reporting flag",
}


def load_champion_pipeline(model_path: str | Path | None = None) -> Pipeline:
    """Load the trained XGBoost champion Pipeline (preprocessor + classifier).

    Args:
        model_path: Optional path to .joblib file. Defaults to models/pipeline_xgb.joblib.

    Returns:
        Fitted sklearn Pipeline.
    """
    if model_path is None:
        model_path = Path("models/pipeline_xgb.joblib")
    else:
        model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact not found at: {model_path.resolve()}")

    pipeline: Pipeline = joblib.load(model_path)
    logger.info("Loaded champion pipeline from: %s", model_path)
    return pipeline


def get_feature_names(preprocessor: Pipeline, sample_df: pd.DataFrame) -> list[str]:
    """Retrieve column names resulting from the preprocessor pipeline.

    Args:
        preprocessor: Fitted preprocessor pipeline.
        sample_df: Sample raw DataFrame before transformation.

    Returns:
        List of feature name strings.
    """
    # If custom transformer stores feature names:
    try:
        # Run up to feature_engineer step if present
        cur = sample_df.copy()
        for _name, step in preprocessor.steps:
            if hasattr(step, "transform"):
                out = step.transform(cur)
                if isinstance(out, pd.DataFrame):
                    cur = out
        if isinstance(cur, pd.DataFrame):
            return list(cur.columns)
    except Exception as exc:
        logger.debug("Falling back to EXPECTED_TREE_FEATURE_NAMES: %s", exc)

    return EXPECTED_TREE_FEATURE_NAMES


# ---------------------------------------------------------------------------
# SHAP Computation
# ---------------------------------------------------------------------------

def compute_shap_explanations(
    pipeline: Pipeline,
    raw_df: pd.DataFrame,
    sample_size: int = 1000,
    seed: int = 42,
) -> tuple[shap.Explanation, pd.DataFrame, shap.TreeExplainer]:
    """Compute TreeExplainer SHAP values for a sample of the input data.

    Args:
        pipeline: Fitted Pipeline with 'preprocessor' and 'classifier' steps.
        raw_df: DataFrame containing raw features (without target column).
        sample_size: Number of rows to sample for SHAP calculation.
        seed: Random seed for sampling reproducibility.

    Returns:
        Tuple of (shap.Explanation object, transformed DataFrame, TreeExplainer).
    """
    if len(raw_df) > sample_size:
        sample_df = raw_df.sample(n=sample_size, random_state=seed).copy()
    else:
        sample_df = raw_df.copy()

    preprocessor: Pipeline = pipeline.named_steps["preprocessor"]
    classifier: XGBClassifier = pipeline.named_steps["classifier"]

    # Obtain feature names
    feature_names = get_feature_names(preprocessor, sample_df)

    # Transform through pipeline preprocessor
    X_transformed_arr = preprocessor.transform(sample_df)
    X_transformed_df = pd.DataFrame(X_transformed_arr, columns=feature_names, index=sample_df.index)

    logger.info(
        "Computing SHAP values using TreeExplainer for %d samples across %d features …",
        len(X_transformed_df),
        X_transformed_df.shape[1],
    )
    explainer = shap.TreeExplainer(classifier)
    explanation = explainer(X_transformed_df)

    return explanation, X_transformed_df, explainer


# ---------------------------------------------------------------------------
# Diagnostic Plots
# ---------------------------------------------------------------------------

def generate_shap_plots(
    explanation: shap.Explanation,
    transformed_df: pd.DataFrame,
    output_dir: str | Path = "reports/figures",
    top_k_dependence: int = 5,
) -> dict[str, Path]:
    """Generate and save beeswarm summary, mean |SHAP| bar, and top-k dependence plots.

    Args:
        explanation: shap.Explanation object.
        transformed_df: DataFrame of preprocessed features.
        output_dir: Directory where plots will be saved.
        top_k_dependence: Number of top features to produce dependence plots for.

    Returns:
        Dictionary mapping plot identifiers to generated file paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_plots: dict[str, Path] = {}

    # Rank features by mean |SHAP|
    mean_abs_shap = np.abs(explanation.values).mean(axis=0)
    ranked_indices = np.argsort(mean_abs_shap)[::-1]
    feature_names = transformed_df.columns.tolist()
    ranked_features = [feature_names[i] for i in ranked_indices]

    logger.info("Top %d features by mean |SHAP|: %s", top_k_dependence, ranked_features[:top_k_dependence])

    # 1. Beeswarm summary plot
    beeswarm_path = output_dir / "shap_beeswarm.png"
    plt.figure(figsize=(10, 6), dpi=200)
    shap.plots.beeswarm(explanation, max_display=12, show=False)
    plt.title("SHAP Beeswarm Summary Plot — XGBoost Champion", fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(beeswarm_path, bbox_inches="tight")
    plt.close()
    generated_plots["beeswarm"] = beeswarm_path
    logger.info("Saved beeswarm plot → %s", beeswarm_path)

    # 2. Mean |SHAP| bar plot
    bar_path = output_dir / "shap_bar.png"
    plt.figure(figsize=(10, 6), dpi=200)
    shap.plots.bar(explanation, max_display=12, show=False)
    plt.title("Feature Importance (Mean |SHAP|) — XGBoost Champion", fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(bar_path, bbox_inches="tight")
    plt.close()
    generated_plots["bar"] = bar_path
    logger.info("Saved mean |SHAP| bar plot → %s", bar_path)

    # 3. Dependence plots for top 5 features (both individual and combined 5-panel)
    top_features = ranked_features[:top_k_dependence]
    for idx, feat in enumerate(top_features, start=1):
        dep_path = output_dir / f"shap_dependence_{idx}_{feat}.png"
        plt.figure(figsize=(8, 5), dpi=200)
        shap.plots.scatter(explanation[:, feat], color=explanation, show=False)
        plt.title(f"SHAP Dependence: {feat}", fontsize=12, fontweight="bold", pad=12)
        plt.tight_layout()
        plt.savefig(dep_path, bbox_inches="tight")
        plt.close()
        generated_plots[f"dependence_{feat}"] = dep_path
        logger.info("Saved dependence plot for %s → %s", feat, dep_path)

    # Combined top-5 multi-panel dependence figure for executive summary
    combined_dep_path = output_dir / "shap_dependence_top5.png"
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), dpi=200)
    axes_flat = axes.flatten()

    for i, feat in enumerate(top_features):
        plt.sca(axes_flat[i])
        shap.plots.scatter(explanation[:, feat], color=explanation, ax=axes_flat[i], show=False)
        axes_flat[i].set_title(f"Rank {i+1}: {feat}", fontsize=11, fontweight="bold")

    # Hide extra subplot in 2x3 grid
    if len(top_features) < len(axes_flat):
        for j in range(len(top_features), len(axes_flat)):
            fig.delaxes(axes_flat[j])

    fig.suptitle("Top 5 Feature Dependence Plots — XGBoost Champion", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(combined_dep_path, bbox_inches="tight")
    plt.close()
    generated_plots["dependence_top5"] = combined_dep_path
    logger.info("Saved combined top 5 dependence plot → %s", combined_dep_path)

    return generated_plots


# ---------------------------------------------------------------------------
# Regulatory Adverse Action Reason Codes
# ---------------------------------------------------------------------------

def get_reason_codes(
    row: pd.DataFrame | pd.Series | dict[str, Any],
    pipeline: Pipeline | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Compute top positive SHAP contributions for a credit applicant.

    Evaluates local SHAP values for the borrower row and selects the top-k
    risk-increasing features (SHAP > 0, highest positive contribution to default probability),
    mapping them to human-readable plain language messages.

    Args:
        row: Input record (single-row DataFrame, Series, or dictionary of raw features).
        pipeline: Optional fitted Pipeline. If None, loads models/pipeline_xgb.joblib.
        top_k: Number of adverse action reason codes to return.

    Returns:
        List of dictionaries with reason code details:
        [
            {
                "rank": 1,
                "feature": "RevolvingUtilizationOfUnsecuredLines",
                "shap_value": 1.245,
                "feature_value": 0.98,
                "reason_code": "High credit line utilization on revolving unsecured accounts"
            },
            ...
        ]
    """
    if pipeline is None:
        pipeline = load_champion_pipeline()

    preprocessor: Pipeline = pipeline.named_steps["preprocessor"]
    classifier: XGBClassifier = pipeline.named_steps["classifier"]

    # Normalize row input into single-row DataFrame
    if isinstance(row, dict):
        df_row = pd.DataFrame([row])
    elif isinstance(row, pd.Series):
        df_row = pd.DataFrame([row.to_dict()])
    elif isinstance(row, pd.DataFrame):
        df_row = row.head(1).copy()
    else:
        raise TypeError(f"Expected dict, pd.Series, or pd.DataFrame; received {type(row)}")

    feature_names = get_feature_names(preprocessor, df_row)
    X_t = preprocessor.transform(df_row)
    X_t_df = pd.DataFrame(X_t, columns=feature_names)

    explainer = shap.TreeExplainer(classifier)
    explanation = explainer(X_t_df)

    shap_vals = explanation.values[0]
    feat_vals = X_t_df.iloc[0].values

    return rank_risk_factors(feature_names, shap_vals, feat_vals, top_k)


def rank_risk_factors(
    feature_names: list[str], shap_vals: np.ndarray, feat_vals: np.ndarray, top_k: int,
) -> list[dict[str, Any]]:
    """Return up to top_k positive contributions at the displayed precision."""
    factors = [
        (name, round(float(score), 4), float(value))
        for name, score, value in zip(feature_names, shap_vals, feat_vals, strict=True)
        if round(float(score), 4) > 0
    ]
    risk_contributions = sorted(factors, key=lambda item: item[1], reverse=True)[:top_k]
    results: list[dict[str, Any]] = []
    for rank, (feat, s_val, f_val) in enumerate(risk_contributions, start=1):
        message = REASON_CODE_MAPPINGS.get(
            feat,
            f"Elevated risk associated with {feat.replace('_', ' ')}",
        )
        results.append({
            "rank": rank,
            "feature": feat,
            "shap_value": round(s_val, 4),
            "feature_value": round(f_val, 4) if not np.isnan(f_val) else None,
            "reason_code": message,
        })

    return results


# ---------------------------------------------------------------------------
# CLI Entrypoint & Markdown Documentation Generator
# ---------------------------------------------------------------------------

def write_feature_importance_note(
    ranked_features: list[tuple[str, float]],
    output_path: Path,
) -> None:
    """Report measured rankings without assuming a particular model or order."""
    lines = [
        "# XGBoost feature importance",
        "",
        "Mean absolute SHAP values on the validation sample measure average impact "
        "on the raw model score in log-odds. They do not show direction or causation.",
        "",
        "| Rank | Feature | Mean absolute SHAP |",
        "| ---: | --- | ---: |",
    ]
    lines.extend(
        f"| {i} | {name} | {value:.4f} |"
        for i, (name, value) in enumerate(ranked_features, 1)
    )
    content = "\n".join(lines) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    logger.info("Saved feature importance note → %s", output_path)


def main() -> None:
    """CLI entrypoint: generate all SHAP artifacts and plots."""
    parser = argparse.ArgumentParser(description="Generate SHAP plots and feature importance note.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--sample-size", type=int, default=1000)
    args = parser.parse_args()

    config = load_config(args.config)
    val_path = config["data"]["val_path"]
    target_col = config["data"]["target_column"]
    figures_dir = Path(config["explainability"].get("reports_dir", "reports/figures"))
    sample_size = args.sample_size or config["explainability"].get("shap_sample_size", 1000)

    logger.info("Loading validation data from %s …", val_path)
    val_df = pd.read_parquet(val_path)
    X_val = val_df.drop(columns=[target_col])

    pipeline = load_champion_pipeline()
    explanation, transformed_df, _ = compute_shap_explanations(
        pipeline=pipeline,
        raw_df=X_val,
        sample_size=sample_size,
        seed=config["reproducibility"]["seed"],
    )

    # Generate plots
    generate_shap_plots(explanation, transformed_df, output_dir=figures_dir, top_k_dependence=5)

    # Compute ranked features
    mean_abs_shap = np.abs(explanation.values).mean(axis=0)
    ranked_indices = np.argsort(mean_abs_shap)[::-1]
    feature_names = transformed_df.columns.tolist()
    ranked_features = [(feature_names[i], float(mean_abs_shap[i])) for i in ranked_indices]

    # Write note
    note_path = Path("reports/feature_importance_note.md")
    write_feature_importance_note(ranked_features, note_path)

    # Demo reason codes on high-risk applicant
    sample_high_risk = X_val[X_val["NumberOfTimes90DaysLate"] >= 2].head(1)
    if len(sample_high_risk) > 0:
        rc = get_reason_codes(sample_high_risk.iloc[0], pipeline=pipeline, top_k=3)
        print("\n=== Sample Adverse Action Reason Codes (High-Risk Borrower) ===")
        for item in rc:
            print(f"Rank {item['rank']}: {item['reason_code']} (SHAP: +{item['shap_value']:.4f})")
    print(f"\nAll SHAP plots and documentation generated in {figures_dir} and {note_path}")


if __name__ == "__main__":
    main()

