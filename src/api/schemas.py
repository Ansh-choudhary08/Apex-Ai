"""Pydantic schemas for the loan default prediction API.

Defines strict input validation schemas with clear field constraints,
types, and error messaging, as well as response schemas for the simulator.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class LoanApplication(BaseModel):
    """Input payload representing a single retail loan credit application.

    Accepts field names in either exact GMSC raw format (e.g.
    `NumberOfTime30-59DaysPastDueNotWorse`) or snake_case equivalents.
    """

    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "RevolvingUtilizationOfUnsecuredLines": 0.28,
                "age": 45,
                "NumberOfTime30-59DaysPastDueNotWorse": 0,
                "DebtRatio": 0.35,
                "MonthlyIncome": 6500.0,
                "NumberOfOpenCreditLinesAndLoans": 8,
                "NumberOfTimes90DaysLate": 0,
                "NumberRealEstateLoansOrLines": 1,
                "NumberOfTime60-89DaysPastDueNotWorse": 0,
                "NumberOfDependents": 2,
            }
        },
    )

    revolving_utilization: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        alias="RevolvingUtilizationOfUnsecuredLines",
        description="Total balance on credit cards and personal lines divided by credit limits (ratio)",
    )
    age: int = Field(
        ...,
        ge=18,
        le=120,
        alias="age",
        description="Age of the borrower in years (must be at least 18)",
    )
    num_30_59_days_past_due: int = Field(
        ...,
        ge=0,
        le=98,
        alias="NumberOfTime30-59DaysPastDueNotWorse",
        description="Number of times borrower has been 30-59 days past due (96/98 are sentinels)",
    )
    debt_ratio: float = Field(
        ...,
        ge=0.0,
        le=500000.0,
        alias="DebtRatio",
        description="Monthly debt payments, alimony, living costs divided by gross monthly income",
    )
    monthly_income: float | None = Field(
        default=None,
        ge=0.0,
        alias="MonthlyIncome",
        description="Gross monthly income in USD (optional; imputed by pipeline if omitted)",
    )
    num_open_credit_lines: int = Field(
        ...,
        ge=0,
        le=100,
        alias="NumberOfOpenCreditLinesAndLoans",
        description="Number of open credit loans (installment like car/student or revolving)",
    )
    num_90_days_late: int = Field(
        ...,
        ge=0,
        le=98,
        alias="NumberOfTimes90DaysLate",
        description="Number of times borrower has been 90 or more days past due (96/98 are sentinels)",
    )
    num_real_estate_loans: int = Field(
        ...,
        ge=0,
        le=50,
        alias="NumberRealEstateLoansOrLines",
        description="Number of mortgage and real estate loans including home equity lines",
    )
    num_60_89_days_past_due: int = Field(
        ...,
        ge=0,
        le=98,
        alias="NumberOfTime60-89DaysPastDueNotWorse",
        description="Number of times borrower has been 60-89 days past due (96/98 are sentinels)",
    )
    number_of_dependents: float | None = Field(
        default=None,
        ge=0.0,
        le=20.0,
        alias="NumberOfDependents",
        description="Number of dependents in family excluding applicant (optional; imputed if omitted)",
    )

    def to_raw_dict(self) -> dict[str, Any]:
        """Convert to dictionary matching the raw GMSC dataset column names."""
        return {
            "RevolvingUtilizationOfUnsecuredLines": self.revolving_utilization,
            "age": self.age,
            "NumberOfTime30-59DaysPastDueNotWorse": self.num_30_59_days_past_due,
            "DebtRatio": self.debt_ratio,
            "MonthlyIncome": self.monthly_income,
            "NumberOfOpenCreditLinesAndLoans": self.num_open_credit_lines,
            "NumberOfTimes90DaysLate": self.num_90_days_late,
            "NumberRealEstateLoansOrLines": self.num_real_estate_loans,
            "NumberOfTime60-89DaysPastDueNotWorse": self.num_60_89_days_past_due,
            "NumberOfDependents": self.number_of_dependents,
        }


class BatchLoanApplication(BaseModel):
    """Batch input payload containing multiple loan applications."""

    applications: list[LoanApplication] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="List of loan applications to score in a single batch request",
    )


class ReasonCode(BaseModel):
    """Adverse action reason code identifying top risk-increasing factors."""

    rank: int = Field(..., ge=1, le=10, description="Rank order of impact (1 = largest risk contribution)")
    feature: str = Field(..., description="Name of the model feature")
    shap_value: float = Field(..., description="Local SHAP value contribution (> 0 increases default risk)")
    feature_value: float | None = Field(None, description="Applicant value for this feature")
    reason_code: str = Field(..., description="Plain-language adverse action explanation")


class PredictionResponse(BaseModel):
    """Scoring response returned for a single loan application."""

    pd: float = Field(..., ge=0.0, le=1.0, description="Calibrated Probability of Default (PD)")
    risk_band: str = Field(..., description="Risk category: Low, Medium, High, Very High")
    decision: str = Field(..., description="Credit decision: approve, review, or reject")
    reason_codes: list[ReasonCode] | None = Field(
        default=None,
        description="Top adverse action reason codes (populated when explain=true)",
    )
    model_version: str = Field(..., description="Production model artifact semantic version")
    request_id: str | None = Field(default=None, description="Unique correlation ID for this request")


class BatchPredictionResponse(BaseModel):
    """Response returned for batch scoring requests."""

    total_count: int = Field(..., ge=1, description="Total number of applications processed")
    predictions: list[PredictionResponse] = Field(..., description="Scoring results in request order")
    request_id: str | None = Field(default=None, description="Unique correlation ID for this batch request")


class HealthResponse(BaseModel):
    """Service health status response."""

    status: str = Field(..., description="Service status: healthy or degraded")
    model_loaded: bool = Field(..., description="Whether scoring pipeline is loaded in memory")
    explainer_loaded: bool = Field(..., description="Whether SHAP TreeExplainer is initialized")
    model_version: str = Field(..., description="Active model version")


class ModelInfoResponse(BaseModel):
    """Metadata describing the active production scoring pipeline."""

    model_name: str
    model_version: str
    calibration_method: str
    decision_threshold: float
    review_threshold: float
    risk_bands: dict[str, float]
    features_count: int
    engineered_features: list[str]

