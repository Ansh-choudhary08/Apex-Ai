"""Production model prediction and explainability engine.

Loads the calibrated pipeline and pre-computes the TreeExplainer once at startup.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.api.schemas import LoanApplication, PredictionResponse, ReasonCode
from src.explain.shap_utils import (
    rank_risk_factors,
)
from src.utils import load_config, setup_logger

logger = setup_logger("src.api.predictor")


class LoanPredictor:
    """Thread-safe prediction and explainability engine for retail loan default scoring."""

    def __init__(self, config_path: str | Path = "configs/config.yaml") -> None:
        """Initialize the predictor, loading pipeline artifacts and setting up the SHAP explainer."""
        self.config = load_config(config_path)
        self.api_cfg = self.config.get("api", {})

        model_path = Path(self.api_cfg.get("model_path", "models/pipeline_calibrated_xgboost.joblib"))
        if not model_path.is_file():
            raise FileNotFoundError(f"Production model artifact not found at: {model_path.resolve()}")

        logger.info("Loading production scoring pipeline from: %s", model_path)
        self.calibrated_pipeline = joblib.load(model_path)

        # Extract base Pipeline (preprocessor + classifier) for TreeExplainer
        if hasattr(self.calibrated_pipeline, "estimator") and self.calibrated_pipeline.estimator is not None:
            self.base_pipeline: Pipeline = self.calibrated_pipeline.estimator
        elif hasattr(self.calibrated_pipeline, "calibrated_classifiers_"):
            self.base_pipeline = self.calibrated_pipeline.calibrated_classifiers_[0].estimator
        else:
            uncal_path = Path(self.api_cfg.get("uncalibrated_model_path", "models/pipeline_xgb.joblib"))
            self.base_pipeline = joblib.load(uncal_path)

        self.preprocessor: Pipeline = self.base_pipeline.named_steps["preprocessor"]
        self.classifier = self.base_pipeline.named_steps["classifier"]

        # Feature names emitted by preprocessor
        self.feature_names = list(self.preprocessor.named_steps["imputer"].feature_names_in_)

        # Pre-build SHAP TreeExplainer ONCE at startup for fast inference
        logger.info("Initializing SHAP TreeExplainer at startup …")
        self.explainer = shap.TreeExplainer(self.classifier)
        logger.info("SHAP TreeExplainer initialized successfully.")

        # Thresholds and risk bands
        self.model_version: str = self.api_cfg.get("model_version", "1.0.0")
        self.decision_threshold: float = float(self.api_cfg["decision_threshold"])
        self.review_threshold: float = float(self.api_cfg.get("review_threshold", 0.3000))

        risk_bands = self.api_cfg.get("risk_bands", {})
        self.low_upper: float = float(risk_bands.get("low_upper", 0.05))
        self.medium_upper: float = self.decision_threshold
        self.high_upper: float = self.review_threshold
        if not 0 < self.low_upper < self.decision_threshold < self.review_threshold <= 1:
            raise ValueError("Invalid risk thresholds in API configuration")

        logger.info(
            "LoanPredictor ready: decision_cutoff=%.4f  review_cutoff=%.4f  model_version=%s",
            self.decision_threshold,
            self.review_threshold,
            self.model_version,
        )

    def _determine_risk_band_and_decision(self, pd_val: float) -> tuple[str, str]:
        """Map probability of default to qualitative risk band and credit decision."""
        # Risk band
        if pd_val < self.low_upper:
            risk_band = "Low"
        elif pd_val < self.medium_upper:
            risk_band = "Medium"
        elif pd_val < self.high_upper:
            risk_band = "High"
        else:
            risk_band = "Very High"

        # Credit decision
        if pd_val < self.decision_threshold:
            decision = "approve"
        elif pd_val < self.review_threshold:
            decision = "review"
        else:
            decision = "reject"

        return risk_band, decision

    def _compute_reason_codes(
        self,
        X_t_df: pd.DataFrame,
        top_k: int = 3,
    ) -> list[list[ReasonCode]]:
        """Compute top-k adverse action reason codes for transformed rows."""
        explanation = self.explainer(X_t_df)
        names = X_t_df.columns.tolist()
        return [
            [ReasonCode(**item) for item in rank_risk_factors(names, scores, values, top_k)]
            for scores, values in zip(explanation.values, X_t_df.to_numpy(), strict=True)
        ]

    def predict(
        self,
        application: LoanApplication,
        explain: bool = False,
        top_k: int = 3,
        request_id: str | None = None,
    ) -> PredictionResponse:
        """Score a single credit loan application with optional SHAP reason codes."""
        return self.predict_batch([application], explain, top_k, request_id)[0]

    def predict_batch(
        self,
        applications: list[LoanApplication],
        explain: bool = False,
        top_k: int = 3,
        request_id: str | None = None,
    ) -> list[PredictionResponse]:
        """Score a batch of loan applications efficiently in vectorized mode."""
        if not applications:
            return []

        raw_dicts = [app.to_raw_dict() for app in applications]
        df = pd.DataFrame(raw_dicts)

        # Batch probability prediction
        probs = self.calibrated_pipeline.predict_proba(df)[:, 1]

        batch_reason_codes: list[list[ReasonCode]] | None = None
        if explain:
            X_t = self.preprocessor.transform(df)
            X_t_df = pd.DataFrame(X_t, columns=self.feature_names)
            batch_reason_codes = self._compute_reason_codes(X_t_df, top_k=top_k)

        responses: list[PredictionResponse] = []
        for idx, p in enumerate(probs):
            prob = float(p)
            risk_band, decision = self._determine_risk_band_and_decision(prob)
            rc = batch_reason_codes[idx] if batch_reason_codes else None

            responses.append(
                PredictionResponse(
                    pd=prob,
                    risk_band=risk_band,
                    decision=decision,
                    reason_codes=rc,
                    model_version=self.model_version,
                    request_id=request_id,
                )
            )

        return responses

