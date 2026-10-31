"""Drift simulation script: creates a demographically and financially shifted copy of
the test dataset, runs the custom PSI drift report, and generates an Evidently AI
HTML data-drift report.

=== SIMULATION DISCLAIMER =====================================================
This script applies *manual, documented* distribution shifts to the held-out
test data to simulate a plausible macroeconomic stress / population shift
scenario. The goal is to demonstrate that the monitoring pipeline correctly
detects these shifts. The shifts applied are:

  1. OLDER AGE: Add Gaussian noise (mean=+8, std=4) to `age`, capped at 90.
     Rationale: Ageing borrower population in the current cohort.

  2. HIGHER DebtRatio: Scale up by factor 2.0, capped at 99th-percentile training value.
     Rationale: Macroeconomic stress increasing household leverage.

  3. MORE DELINQUENCIES: Increase the three past-due count columns by
     adding Poisson-sampled increments (lambda=0.5 per column), converting
     some zero-delinquency borrowers to having 1-2 late payments.
     Rationale: Economic downturn increasing payment difficulties.

  4. LOWER INCOME: Scale MonthlyIncome down by factor 0.75.
     Rationale: Wage pressure / unemployment increase in current cohort.

All shifts use a fixed seed (42) for reproducibility.
These are ILLUSTRATIVE SIMULATIONS and should not be interpreted as real
portfolio stress tests.
================================================================================
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.monitoring.drift_report import generate_drift_report
from src.utils import load_config, set_seed, setup_logger

logger = setup_logger("src.monitoring.simulate_drift")


# ---------------------------------------------------------------------------
# Shift generator
# ---------------------------------------------------------------------------

def create_shifted_dataset(
    test_df: pd.DataFrame,
    seed: int = 42,
    age_shift_mean: float = 8.0,
    age_shift_std: float = 4.0,
    debt_ratio_scale: float = 2.0,
    delinquency_lambda: float = 0.5,
    income_scale: float = 0.75,
    train_99th_debt_ratio: float | None = None,
) -> pd.DataFrame:
    """Apply documented distribution shifts to a copy of the test dataset.

    Args:
        test_df: Original test DataFrame (with target column is fine — it is preserved).
        seed: Random seed for all stochastic transformations.
        age_shift_mean: Mean of Gaussian added to age (positive = older cohort).
        age_shift_std: Std of Gaussian age perturbation.
        debt_ratio_scale: Multiplicative scale factor for DebtRatio.
        delinquency_lambda: Poisson lambda for additional delinquency increments.
        income_scale: Multiplicative scale factor for MonthlyIncome (< 1 = lower income).
        train_99th_debt_ratio: 99th percentile cap for DebtRatio from training data.
            If None, no cap is applied (raw scaled values used).

    Returns:
        Shifted copy of test_df with the same schema.
    """
    rng = np.random.default_rng(seed)
    shifted = test_df.copy()

    # 1. Older age distribution
    if "age" in shifted.columns:
        age_noise = rng.normal(age_shift_mean, age_shift_std, size=len(shifted))
        shifted["age"] = (shifted["age"] + age_noise).clip(18, 90).round().astype(float)
        logger.info("Shift #1 applied: age += Normal(%.1f, %.1f)  new median=%.1f",
                    age_shift_mean, age_shift_std, shifted["age"].median())

    # 2. Higher DebtRatio
    if "DebtRatio" in shifted.columns:
        shifted["DebtRatio"] = shifted["DebtRatio"] * debt_ratio_scale
        if train_99th_debt_ratio is not None:
            shifted["DebtRatio"] = shifted["DebtRatio"].clip(upper=train_99th_debt_ratio)
        logger.info("Shift #2 applied: DebtRatio x%.1f  new median=%.4f",
                    debt_ratio_scale, shifted["DebtRatio"].median())

    # 3. More delinquencies (Poisson increments)
    delinquency_cols = [
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
        "NumberOfTime60-89DaysPastDueNotWorse",
    ]
    for col in delinquency_cols:
        if col in shifted.columns:
            increments = rng.poisson(delinquency_lambda, size=len(shifted)).astype(float)
            shifted[col] = (shifted[col].fillna(0) + increments).clip(lower=0)
    logger.info("Shift #3 applied: delinquency columns += Poisson(%.1f)", delinquency_lambda)

    # 4. Lower income
    if "MonthlyIncome" in shifted.columns:
        shifted["MonthlyIncome"] = shifted["MonthlyIncome"] * income_scale
        logger.info("Shift #4 applied: MonthlyIncome x%.2f  new median=$%.0f",
                    income_scale, shifted["MonthlyIncome"].median())

    return shifted


# ---------------------------------------------------------------------------
# Evidently AI HTML report
# ---------------------------------------------------------------------------

def generate_evidently_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    target_col: str,
    output_path: Path,
) -> None:
    """Generate an Evidently AI HTML data-drift report.

    Uses the DataDriftPreset (column-level drift tests) and
    DataQualityPreset (missing values, distribution summaries).

    DISCLAIMER: This report is generated on simulated drift data.
    Treat it as a template for real monitoring, not a real alert.

    Args:
        reference_df: Training / reference DataFrame.
        current_df: Shifted / current DataFrame.
        target_col: Name of the target column (excluded from drift tests).
        output_path: Full path for the output HTML file.
    """
    try:
        from evidently.legacy.metric_preset import DataDriftPreset, DataQualityPreset
        from evidently.legacy.pipeline.column_mapping import ColumnMapping
        from evidently.legacy.report import Report
    except ImportError:
        try:
            from evidently import ColumnMapping
            from evidently.metric_preset import DataDriftPreset, DataQualityPreset
            from evidently.report import Report
        except ImportError as exc:
            logger.error("Evidently is not installed: %s. Skipping HTML report.", exc)
            return

    feature_cols = [c for c in reference_df.columns if c != target_col]
    ref_feat = reference_df[feature_cols].copy()
    cur_feat = current_df[[c for c in feature_cols if c in current_df.columns]].copy()

    # Evidently ColumnMapping: no text columns in GMSC
    column_mapping = ColumnMapping(
        target=None,
        prediction=None,
    )

    report = Report(metrics=[
        DataDriftPreset(),
        DataQualityPreset(),
    ])

    report.run(
        reference_data=ref_feat,
        current_data=cur_feat,
        column_mapping=column_mapping,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(output_path))
    logger.info("Evidently HTML report saved -> %s", output_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI entry point: simulate drift, run PSI report, generate Evidently HTML."""
    parser = argparse.ArgumentParser(description="Simulate feature drift and generate monitoring reports.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--no-evidently", action="store_true",
                        help="Skip Evidently HTML report generation.")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = config["reproducibility"]["seed"]
    set_seed(seed)

    target_col = config["data"]["target_column"]
    drift_dir  = Path(config["monitoring"]["report_output_dir"])
    drift_dir.mkdir(parents=True, exist_ok=True)

    # Load reference (training) and test data
    logger.info("Loading reference (train) data …")
    reference_df = pd.read_parquet(config["monitoring"]["reference_data_path"])

    logger.info("Loading test data to shift …")
    test_df = pd.read_parquet(config["data"]["test_path"])

    # Compute 99th percentile DebtRatio from training set (for capping)
    train_99th_dr = float(reference_df["DebtRatio"].quantile(0.99)) if "DebtRatio" in reference_df.columns else None

    # Create shifted dataset
    logger.info("Applying documented distribution shifts …")
    shifted_df = create_shifted_dataset(
        test_df,
        seed=seed,
        train_99th_debt_ratio=train_99th_dr,
    )

    # Save shifted dataset for reuse
    shifted_path = Path("data/interim/shifted_test.parquet")
    shifted_path.parent.mkdir(parents=True, exist_ok=True)
    shifted_df.to_parquet(shifted_path, index=False)
    logger.info("Shifted test dataset saved -> %s", shifted_path)

    # Log shift summary
    for col in ["age", "DebtRatio", "MonthlyIncome",
                "NumberOfTimes90DaysLate", "NumberOfTime30-59DaysPastDueNotWorse"]:
        if col in test_df.columns and col in shifted_df.columns:
            orig_med = test_df[col].median()
            shift_med = shifted_df[col].median()
            logger.info("  %s: original median=%.3f  shifted median=%.3f  delta=%.3f",
                        col, orig_med, shift_med, shift_med - orig_med)

    # Load calibrated model for score PSI
    model_path = Path(config["api"]["model_path"])
    pipeline = None
    if model_path.is_file():
        pipeline = joblib.load(model_path)
        logger.info("Loaded scoring pipeline from %s", model_path)
    else:
        logger.warning("Model not found at %s — score PSI will be skipped.", model_path)

    # Custom PSI drift report
    logger.info("Generating custom PSI drift report …")
    result = generate_drift_report(
        reference_df=reference_df,
        current_df=shifted_df,
        config=config,
        pipeline=pipeline,
        label="simulated_shift",
        output_dir=drift_dir,
    )

    # Evidently HTML report
    if not args.no_evidently:
        logger.info("Generating Evidently AI HTML report …")
        evidently_path = drift_dir / "evidently_drift_report.html"
        generate_evidently_report(
            reference_df=reference_df,
            current_df=shifted_df,
            target_col=target_col,
            output_path=evidently_path,
        )
    else:
        logger.info("Skipping Evidently report (--no-evidently flag set).")

    # Final console summary
    psi_df = result["psi_df"]
    n_alert   = (psi_df["severity"] == "alert").sum()
    n_warning = (psi_df["severity"] == "warning").sum()
    n_stable  = (psi_df["severity"] == "stable").sum()

    print("\n=== DRIFT MONITORING SUMMARY ===")
    print(f"  Features stable  : {n_stable}")
    print(f"  Features warning : {n_warning}")
    print(f"  Features ALERT   : {n_alert}")
    print(f"  Score PSI        : {result['score_psi']:.4f}" if result["score_psi"] else "  Score PSI        : N/A")
    print(f"  Retrain trigger  : {'YES' if result['trigger_fired'] else 'NO'}")
    for r in result["trigger_reasons"]:
        print(f"    -> {r}")

    print(f"\nReports saved to: {drift_dir}/")


if __name__ == "__main__":
    main()
