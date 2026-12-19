"""Unit and integration tests for model explainability and reason codes (Phase 4).

Validates:
- TreeExplainer SHAP computation on the champion model.
- Generation of regulatory Adverse Action reason codes.
- Domain logic consistency:
    - More past-due delinquencies must result in higher SHAP risk contribution.
    - Higher credit utilization must yield higher SHAP risk contribution.
- Robust input handling (dict, pd.Series, pd.DataFrame).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.explain.shap_utils import (
    EXPECTED_TREE_FEATURE_NAMES,
    compute_shap_explanations,
    get_reason_codes,
    load_champion_pipeline,
)


@pytest.fixture(scope="module")
def champion_pipeline():
    """Load the champion model pipeline once for all tests."""
    model_path = Path("models/pipeline_xgb.joblib")
    if not model_path.is_file():
        pytest.skip(f"Champion model not found at {model_path}. Run training first.")
    return load_champion_pipeline(model_path)


@pytest.fixture(scope="module")
def val_data() -> pd.DataFrame:
    """Load validation partition."""
    path = Path("data/processed/val.parquet")
    if not path.is_file():
        pytest.skip(f"Validation data not found at {path}.")
    return pd.read_parquet(path)


@pytest.fixture
def baseline_clean_applicant() -> dict[str, Any]:
    """A prime, low-risk borrower profile with zero delinquencies and low utilization."""
    return {
        "RevolvingUtilizationOfUnsecuredLines": 0.08,
        "age": 48,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.22,
        "MonthlyIncome": 8500.0,
        "NumberOfOpenCreditLinesAndLoans": 8,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 1,
    }


@pytest.fixture
def delinquent_applicant(baseline_clean_applicant: dict[str, Any]) -> dict[str, Any]:
    """High-risk borrower profile with severe delinquency history."""
    applicant = baseline_clean_applicant.copy()
    applicant["NumberOfTimes90DaysLate"] = 3
    applicant["NumberOfTime30-59DaysPastDueNotWorse"] = 2
    applicant["NumberOfTime60-89DaysPastDueNotWorse"] = 1
    return applicant


@pytest.fixture
def maxed_out_applicant(baseline_clean_applicant: dict[str, Any]) -> dict[str, Any]:
    """High-risk borrower profile with maxed-out revolving credit lines."""
    applicant = baseline_clean_applicant.copy()
    applicant["RevolvingUtilizationOfUnsecuredLines"] = 0.98
    return applicant


# ---------------------------------------------------------------------------
# Reason Code Tests
# ---------------------------------------------------------------------------

class TestReasonCodes:
    """Validate Adverse Action reason code extraction and formatting."""

    def test_reason_codes_for_high_risk_applicant(
        self,
        delinquent_applicant: dict[str, Any],
        champion_pipeline,
    ) -> None:
        """Adverse action reason codes must be returned with correct metadata."""
        reason_codes = get_reason_codes(delinquent_applicant, pipeline=champion_pipeline, top_k=3)

        assert len(reason_codes) == 3, f"Expected 3 reason codes, got {len(reason_codes)}"

        for item in reason_codes:
            assert "rank" in item
            assert "feature" in item
            assert "shap_value" in item
            assert "feature_value" in item
            assert "reason_code" in item
            assert isinstance(item["reason_code"], str)
            assert len(item["reason_code"]) > 10, "Reason code description is too short"
            assert item["shap_value"] > 0, "Adverse action reason codes must be risk-increasing (SHAP > 0)"

        # Check descending order of SHAP contribution
        shap_scores = [rc["shap_value"] for rc in reason_codes]
        assert shap_scores == sorted(shap_scores, reverse=True), "Reason codes must be ranked descending by SHAP"

    @pytest.mark.parametrize("input_type", ["dict", "series", "dataframe"])
    def test_reason_codes_input_types(
        self,
        input_type: str,
        delinquent_applicant: dict[str, Any],
        champion_pipeline,
    ) -> None:
        """get_reason_codes should handle dict, Series, or single-row DataFrame."""
        if input_type == "dict":
            row_data = delinquent_applicant
        elif input_type == "series":
            row_data = pd.Series(delinquent_applicant)
        else:
            row_data = pd.DataFrame([delinquent_applicant])

        reason_codes = get_reason_codes(row_data, pipeline=champion_pipeline, top_k=2)
        assert len(reason_codes) == 2
        assert reason_codes[0]["rank"] == 1


# ---------------------------------------------------------------------------
# Domain Logic / SHAP Direction Consistency
# ---------------------------------------------------------------------------

class TestDomainLogicConsistency:
    """Ensure SHAP attributions adhere strictly to retail credit risk physics."""

    def test_past_due_increases_default_risk(
        self,
        baseline_clean_applicant: dict[str, Any],
        delinquent_applicant: dict[str, Any],
        champion_pipeline,
    ) -> None:
        """Domain rule: more past-due delinquencies must strictly increase risk (higher SHAP)."""
        df_clean = pd.DataFrame([baseline_clean_applicant])
        df_delinq = pd.DataFrame([delinquent_applicant])

        _, _, explainer = compute_shap_explanations(champion_pipeline, df_clean, sample_size=1)

        preprocessor = champion_pipeline.named_steps["preprocessor"]
        clean_t = pd.DataFrame(preprocessor.transform(df_clean), columns=EXPECTED_TREE_FEATURE_NAMES)
        delinq_t = pd.DataFrame(preprocessor.transform(df_delinq), columns=EXPECTED_TREE_FEATURE_NAMES)

        exp_clean = explainer(clean_t)
        exp_delinq = explainer(delinq_t)

        # Check NumberOfTimes90DaysLate and TotalPastDue
        idx_90 = EXPECTED_TREE_FEATURE_NAMES.index("NumberOfTimes90DaysLate")
        idx_total = EXPECTED_TREE_FEATURE_NAMES.index("TotalPastDue")

        shap_90_clean = exp_clean.values[0, idx_90]
        shap_90_delinq = exp_delinq.values[0, idx_90]
        assert shap_90_delinq > shap_90_clean, (
            f"Delinquent applicant 90-day SHAP ({shap_90_delinq:.4f}) should be higher than clean ({shap_90_clean:.4f})"
        )

        shap_total_clean = exp_clean.values[0, idx_total]
        shap_total_delinq = exp_delinq.values[0, idx_total]
        assert shap_total_delinq > shap_total_clean, (
            f"Delinquent applicant TotalPastDue SHAP ({shap_total_delinq:.4f}) should exceed clean ({shap_total_clean:.4f})"
        )

    def test_revolving_utilization_increases_default_risk(
        self,
        baseline_clean_applicant: dict[str, Any],
        maxed_out_applicant: dict[str, Any],
        champion_pipeline,
    ) -> None:
        """Domain rule: higher revolving line utilization must increase risk contribution."""
        df_low = pd.DataFrame([baseline_clean_applicant])
        df_high = pd.DataFrame([maxed_out_applicant])

        _, _, explainer = compute_shap_explanations(champion_pipeline, df_low, sample_size=1)

        preprocessor = champion_pipeline.named_steps["preprocessor"]
        low_t = pd.DataFrame(preprocessor.transform(df_low), columns=EXPECTED_TREE_FEATURE_NAMES)
        high_t = pd.DataFrame(preprocessor.transform(df_high), columns=EXPECTED_TREE_FEATURE_NAMES)

        idx_util = EXPECTED_TREE_FEATURE_NAMES.index("RevolvingUtilizationOfUnsecuredLines")
        shap_low = explainer(low_t).values[0, idx_util]
        shap_high = explainer(high_t).values[0, idx_util]

        assert shap_high > shap_low, (
            f"High utilization SHAP ({shap_high:.4f}) should be higher than low utilization ({shap_low:.4f})"
        )


# ---------------------------------------------------------------------------
# Generated Artifact Validation
# ---------------------------------------------------------------------------

class TestSHAPArtifacts:
    """Validate that the required explainability reports and figures exist."""

    @pytest.mark.parametrize("fig_name", [
        "shap_beeswarm.png",
        "shap_bar.png",
        "shap_dependence_top5.png",
    ])
    def test_plot_artifacts_exist(self, fig_name: str) -> None:
        fig_path = Path("reports/figures") / fig_name
        assert fig_path.is_file(), f"Expected plot {fig_name} was not found in reports/figures."
        assert fig_path.stat().st_size > 5000, f"Plot file {fig_name} is unexpectedly small or empty."

    def test_feature_importance_note_exists(self) -> None:
        note_path = Path("reports/feature_importance_note.md")
        assert note_path.is_file(), "Feature importance note markdown file missing."
        content = note_path.read_text(encoding="utf-8")
        assert "RevolvingUtilizationOfUnsecuredLines" in content
        assert "TotalPastDue" in content

def test_reasons_exclude_protective_and_rounded_zero_values():
    from src.explain.shap_utils import rank_risk_factors

    result = rank_risk_factors(
        ["age", "DebtRatio", "MonthlyIncome"],
        pd.Series([-1.0, 0.3, 0.000001]).values,
        pd.Series([35, 0.6, 5000]).values,
        top_k=3,
    )
    assert [item["feature"] for item in result] == ["DebtRatio"]
