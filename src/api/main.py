"""FastAPI application for real-time credit default prediction and explainability.

Features:
- Sub-100ms real-time scoring endpoint (`POST /predict`) with calibrated probabilities.
- Regulatory adverse action reason codes via SHAP TreeExplainer (`?explain=true`).
- Vectorized batch scoring endpoint (`POST /predict/batch`).
- Model and system health diagnostics (`GET /health`, `GET /model-info`).
- Request ID correlation middleware (`X-Request-ID`).
- Structured JSON logging to `logs/predictions.jsonl` for drift monitoring.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from src.api.predictor import LoanPredictor
from src.api.schemas import (
    BatchLoanApplication,
    BatchPredictionResponse,
    HealthResponse,
    LoanApplication,
    ModelInfoResponse,
    PredictionResponse,
)
from src.utils import load_config, setup_logger

logger = setup_logger("src.api.main")

# Ensure logs directory exists for prediction audit trail
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_LOG_FILE = LOGS_DIR / "predictions.jsonl"


# ---------------------------------------------------------------------------
# Lifespan context manager (Loads model artifacts ONCE at startup)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Startup and shutdown lifecycle manager."""
    logger.info("Initializing Loan Default Scoring Service …")
    config = load_config("configs/config.yaml")
    app.state.config = config
    app.state.predictor = LoanPredictor(config_path="configs/config.yaml")
    logger.info("Scoring pipeline and SHAP TreeExplainer ready for requests.")
    yield
    logger.info("Shutting down Loan Default Scoring Service.")


# ---------------------------------------------------------------------------
# FastAPI Application Definition
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Loan Default Prediction & Risk Scoring API",
    description=(
        "Production ML credit scoring service powering loan underwriting decisions, "
        "calibrated default probability (PD) estimation, and regulatory adverse action "
        "reason code disclosures via SHAP TreeExplainer."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware for cross-origin API consumers
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request Correlation & Audit Trail Middleware
# ---------------------------------------------------------------------------

@app.middleware("http")
async def correlation_and_logging_middleware(request: Request, call_next) -> Response:
    """Assign or propagate X-Request-ID and track request latency."""
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    request.state.request_id = request_id

    start_time = time.perf_counter()
    response: Response = await call_next(request)
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{latency_ms:.2f}"
    return response


def log_prediction_audit_trail(
    request_id: str,
    endpoint: str,
    input_data: Any,
    output_data: Any,
    latency_ms: float,
) -> None:
    """Asynchronously append input payload and prediction output to JSONL log."""
    log_record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "request_id": request_id,
        "endpoint": endpoint,
        "latency_ms": round(latency_ms, 2),
        "input": input_data,
        "output": output_data,
    }
    try:
        with open(PREDICTIONS_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_record) + "\n")
    except Exception as exc:
        logger.error("Failed to write prediction audit log: %s", exc)


# ---------------------------------------------------------------------------
# Exception Handlers
# ---------------------------------------------------------------------------

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Format input validation errors with human-readable error messages."""
    errors = []
    for err in exc.errors():
        loc = " -> ".join(str(p) for p in err.get("loc", []))
        msg = err.get("msg", "Validation error")
        errors.append({"field": loc, "message": msg, "type": err.get("type")})

    request_id = getattr(request.state, "request_id", None)
    logger.warning("Validation error on %s [request_id=%s]: %s", request.url.path, request_id, errors)

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Unprocessable Entity",
            "message": "Input validation failed. Please check field ranges and types.",
            "details": errors,
            "request_id": request_id,
        },
    )


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

STATIC_INDEX_FILE = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/", response_class=HTMLResponse, tags=["Portal"], include_in_schema=False)
def serve_portal() -> HTMLResponse:
    """Serve the interactive web underwriting portal for live demos."""
    if not STATIC_INDEX_FILE.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Underwriting portal UI template not found.",
        )
    return HTMLResponse(content=STATIC_INDEX_FILE.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse, tags=["Diagnostics"])
def health_check(request: Request) -> HealthResponse:
    """Liveness and readiness health probe for container orchestration."""
    predictor: LoanPredictor | None = getattr(request.app.state, "predictor", None)
    is_loaded = predictor is not None
    is_explainer_loaded = is_loaded and getattr(predictor, "explainer", None) is not None

    return HealthResponse(
        status="healthy" if is_loaded else "degraded",
        model_loaded=is_loaded,
        explainer_loaded=is_explainer_loaded,
        model_version=predictor.model_version if is_loaded else "unknown",
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Diagnostics"])
def model_info(request: Request) -> ModelInfoResponse:
    """Return model metadata, operational thresholds, and active feature definitions."""
    predictor: LoanPredictor = request.app.state.predictor
    cfg = request.app.state.config

    return ModelInfoResponse(
        model_name="XGBoost Classifier (Isotonic Calibrated)",
        model_version=predictor.model_version,
        calibration_method="isotonic",
        decision_threshold=predictor.decision_threshold,
        review_threshold=predictor.review_threshold,
        risk_bands={
            "Low (<)": predictor.low_upper,
            "Medium (<)": predictor.medium_upper,
            "High (<)": predictor.high_upper,
            "Very High (>=)": predictor.high_upper,
        },
        features_count=len(predictor.feature_names),
        engineered_features=cfg.get("features", {}).get("engineered_features", []),
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Scoring"],
)
def predict_single(
    application: LoanApplication,
    request: Request,
    explain: bool = Query(
        default=False,
        description="Whether to generate SHAP adverse action reason codes for this borrower",
    ),
    top_k: int = Query(
        default=3,
        ge=1,
        le=5,
        description="Number of adverse action reason codes to return when explain=true",
    ),
) -> PredictionResponse:
    """Score a single retail loan application and return calibrated default probability.

    - **pd**: Calibrated probability of default in [0, 1].
    - **risk_band**: Low, Medium, High, or Very High.
    - **decision**: `approve` (PD < optimal threshold), `review` (borderline), or `reject`.
    - **reason_codes**: Top risk drivers formatted for FCRA/ECOA disclosures (when `?explain=true`).
    """
    start_time = time.perf_counter()
    request_id = getattr(request.state, "request_id", None)
    predictor: LoanPredictor = request.app.state.predictor

    try:
        prediction = predictor.predict(
            application=application,
            explain=explain,
            top_k=top_k,
            request_id=request_id,
        )
    except Exception as exc:
        logger.error("Scoring failed for request %s: %s", request_id, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference execution failed: {str(exc)}",
        ) from exc

    latency_ms = (time.perf_counter() - start_time) * 1000.0

    # Write prediction audit trail for continuous drift monitoring
    log_prediction_audit_trail(
        request_id=request_id,
        endpoint="/predict",
        input_data=application.to_raw_dict(),
        output_data=prediction.model_dump(exclude_none=True),
        latency_ms=latency_ms,
    )

    return prediction


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Scoring"],
)
def predict_batch(
    batch_payload: BatchLoanApplication,
    request: Request,
    explain: bool = Query(
        default=False,
        description="Whether to compute SHAP adverse action reason codes for all applicants",
    ),
    top_k: int = Query(
        default=3,
        ge=1,
        le=5,
        description="Number of reason codes per applicant when explain=true",
    ),
) -> BatchPredictionResponse:
    """Score a batch of up to 1,000 loan applications in vectorized mode."""
    start_time = time.perf_counter()
    request_id = getattr(request.state, "request_id", None)
    predictor: LoanPredictor = request.app.state.predictor

    try:
        predictions = predictor.predict_batch(
            applications=batch_payload.applications,
            explain=explain,
            top_k=top_k,
            request_id=request_id,
        )
    except Exception as exc:
        logger.error("Batch scoring failed for request %s: %s", request_id, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch inference failed: {str(exc)}",
        ) from exc

    latency_ms = (time.perf_counter() - start_time) * 1000.0

    log_prediction_audit_trail(
        request_id=request_id,
        endpoint="/predict/batch",
        input_data={"batch_size": len(batch_payload.applications)},
        output_data={"total_scored": len(predictions)},
        latency_ms=latency_ms,
    )

    return BatchPredictionResponse(
        total_count=len(predictions),
        predictions=predictions,
        request_id=request_id,
    )

