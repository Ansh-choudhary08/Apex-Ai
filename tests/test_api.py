"""Integration and unit tests for the FastAPI credit scoring service.

Tests:
- /health and /model-info diagnostics.
- /predict with valid prime, borderline, and high-risk applicants.
- /predict?explain=true returning regulatory adverse action reason codes.
- /predict/batch processing multiple applicants.
- 422 validation errors for invalid age (<18), negative values, and forbidden extra fields.
- Edge cases: null income, sentinel values 96/98, zero dependents.
- X-Request-ID propagation and audit logging to predictions.jsonl.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.api.main import app


@pytest.fixture(autouse=True)
def audit_file(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "PREDICTIONS_LOG_FILE", tmp_path / "audit.jsonl")


@pytest.fixture(scope="module")
def client():
    """Create a TestClient with startup lifespan executed."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def prime_applicant() -> dict[str, Any]:
    """A low-risk borrower profile."""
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
def subprime_applicant() -> dict[str, Any]:
    """A high-risk borrower profile with multiple delinquencies and maxed credit."""
    return {
        "RevolvingUtilizationOfUnsecuredLines": 0.98,
        "age": 25,
        "NumberOfTime30-59DaysPastDueNotWorse": 2,
        "DebtRatio": 0.75,
        "MonthlyIncome": 2500.0,
        "NumberOfOpenCreditLinesAndLoans": 4,
        "NumberOfTimes90DaysLate": 3,
        "NumberRealEstateLoansOrLines": 0,
        "NumberOfTime60-89DaysPastDueNotWorse": 1,
        "NumberOfDependents": 3,
    }


# ---------------------------------------------------------------------------
# Diagnostics Endpoints
# ---------------------------------------------------------------------------

class TestDiagnostics:

    def test_underwriting_portal_served(self, client: TestClient):
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "Apex Underwrite AI" in response.text

    def test_health_check(self, client: TestClient):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
        assert data["explainer_loaded"] is True
        assert "model_version" in data

    def test_model_info(self, client: TestClient):
        response = client.get("/model-info")
        assert response.status_code == 200
        data = response.json()
        assert "XGBoost" in data["model_name"]
        assert data["decision_threshold"] == client.app.state.config["api"]["decision_threshold"]
        assert data["features_count"] == 18
        assert "TotalPastDue" in data["engineered_features"]


# ---------------------------------------------------------------------------
# Single Prediction (/predict)
# ---------------------------------------------------------------------------

class TestSinglePrediction:

    def test_predict_prime_borrower(self, client: TestClient, prime_applicant: dict[str, Any]):
        response = client.post("/predict", json=prime_applicant)
        assert response.status_code == 200
        data = response.json()

        assert 0.0 <= data["pd"] <= 1.0
        assert data["pd"] < client.app.state.predictor.decision_threshold, f"Prime borrower PD should be low, got {data['pd']}"
        assert data["decision"] == "approve"
        assert data["risk_band"] in ("Low", "Medium")
        assert data["reason_codes"] is None
        assert "model_version" in data
        assert "X-Request-ID" in response.headers

    def test_predict_subprime_borrower(self, client: TestClient, subprime_applicant: dict[str, Any]):
        response = client.post("/predict", json=subprime_applicant)
        assert response.status_code == 200
        data = response.json()

        assert data["pd"] >= client.app.state.predictor.decision_threshold, f"Subprime borrower PD should exceed cutoff, got {data['pd']}"
        assert data["decision"] in ("review", "reject")
        assert data["risk_band"] in ("High", "Very High")

    def test_predict_with_explainability(self, client: TestClient, subprime_applicant: dict[str, Any]):
        response = client.post("/predict?explain=true&top_k=3", json=subprime_applicant)
        assert response.status_code == 200
        data = response.json()

        assert data["reason_codes"] is not None
        assert len(data["reason_codes"]) == 3
        top_reason = data["reason_codes"][0]
        assert top_reason["rank"] == 1
        assert top_reason["shap_value"] > 0
        assert isinstance(top_reason["reason_code"], str)
        assert len(top_reason["reason_code"]) > 10


# ---------------------------------------------------------------------------
# Edge Cases
# ---------------------------------------------------------------------------

class TestEdgeCases:

    def test_missing_income_handled(self, client: TestClient, prime_applicant: dict[str, Any]):
        applicant = prime_applicant.copy()
        applicant["MonthlyIncome"] = None
        response = client.post("/predict", json=applicant)
        assert response.status_code == 200
        assert 0.0 <= response.json()["pd"] <= 1.0

    def test_sentinel_delinquency_values_handled(self, client: TestClient, prime_applicant: dict[str, Any]):
        applicant = prime_applicant.copy()
        applicant["NumberOfTimes90DaysLate"] = 98
        applicant["NumberOfTime30-59DaysPastDueNotWorse"] = 96
        response = client.post("/predict", json=applicant)
        assert response.status_code == 200
        assert 0.0 <= response.json()["pd"] <= 1.0

    def test_zero_dependents_and_zero_lines(self, client: TestClient, prime_applicant: dict[str, Any]):
        applicant = prime_applicant.copy()
        applicant["NumberOfDependents"] = 0
        applicant["NumberOfOpenCreditLinesAndLoans"] = 0
        applicant["NumberRealEstateLoansOrLines"] = 0
        response = client.post("/predict", json=applicant)
        assert response.status_code == 200
        assert 0.0 <= response.json()["pd"] <= 1.0


# ---------------------------------------------------------------------------
# Validation Errors (422)
# ---------------------------------------------------------------------------

class TestValidationErrors:

    def test_underage_borrower_rejected(self, client: TestClient, prime_applicant: dict[str, Any]):
        applicant = prime_applicant.copy()
        applicant["age"] = 16  # below minimum age 18
        response = client.post("/predict", json=applicant)
        assert response.status_code == 422
        body = response.json()
        assert "age" in json.dumps(body)

    def test_negative_debt_ratio_rejected(self, client: TestClient, prime_applicant: dict[str, Any]):
        applicant = prime_applicant.copy()
        applicant["DebtRatio"] = -0.5
        response = client.post("/predict", json=applicant)
        assert response.status_code == 422

    def test_negative_utilization_rejected(self, client: TestClient, prime_applicant: dict[str, Any]):
        applicant = prime_applicant.copy()
        applicant["RevolvingUtilizationOfUnsecuredLines"] = -0.1
        response = client.post("/predict", json=applicant)
        assert response.status_code == 422

    def test_forbidden_extra_fields_rejected(self, client: TestClient, prime_applicant: dict[str, Any]):
        applicant = prime_applicant.copy()
        applicant["unknown_fraud_score"] = 999.0
        response = client.post("/predict", json=applicant)
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# Batch Prediction (/predict/batch)
# ---------------------------------------------------------------------------

class TestBatchPrediction:

    def test_batch_scoring(
        self,
        client: TestClient,
        prime_applicant: dict[str, Any],
        subprime_applicant: dict[str, Any],
    ):
        payload = {"applications": [prime_applicant, subprime_applicant, prime_applicant]}
        response = client.post("/predict/batch?explain=true", json=payload)
        assert response.status_code == 200
        data = response.json()

        assert data["total_count"] == 3
        assert len(data["predictions"]) == 3
        assert data["predictions"][0]["decision"] == "approve"
        assert data["predictions"][1]["decision"] in ("review", "reject")
        assert len(data["predictions"][1]["reason_codes"]) == 3


# ---------------------------------------------------------------------------
# Audit Trail & Middleware
# ---------------------------------------------------------------------------

class TestAuditTrail:

    def test_request_id_and_audit_log(self, client: TestClient, prime_applicant: dict[str, Any]):
        custom_req_id = "test-corr-id-12345"
        response = client.post(
            "/predict",
            json=prime_applicant,
            headers={"X-Request-ID": custom_req_id},
        )
        assert response.status_code == 200
        assert response.headers["X-Request-ID"] == custom_req_id
        assert "X-Process-Time-Ms" in response.headers

        # Check log file
        assert main.PREDICTIONS_LOG_FILE.is_file()
        with open(main.PREDICTIONS_LOG_FILE, encoding="utf-8") as f:
            lines = f.readlines()
        assert len(lines) > 0
        last_entry = json.loads(lines[-1])
        assert "timestamp" in last_entry
        assert "latency_ms" in last_entry
        assert last_entry["input"] == {"batch_size": 1}
        assert last_entry["output"] == {"total_scored": 1}

def test_decision_boundaries(client):
    predictor = client.app.state.predictor
    classify = predictor._determine_risk_band_and_decision
    assert classify(predictor.decision_threshold - 0.000001) == ("Medium", "approve")
    assert classify(predictor.decision_threshold) == ("High", "review")
    assert classify(predictor.review_threshold) == ("Very High", "reject")


def test_same_score_single_batch_and_missing_values(client, prime_applicant):
    prime_applicant.pop("NumberOfDependents")
    prime_applicant.pop("MonthlyIncome")
    single = client.post("/predict?explain=true", json=prime_applicant).json()
    batch = client.post("/predict/batch?explain=true", json={"applications": [prime_applicant]}).json()
    for field in ("pd", "decision", "reason_codes", "risk_band"):
        assert single[field] == batch["predictions"][0][field]
    assert all(item["shap_value"] > 0 for item in single["reason_codes"])
