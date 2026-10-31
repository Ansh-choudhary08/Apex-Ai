"""Production model prediction and explainability engine.

Loads the calibrated pipeline and pre-computes the TreeExplainer ONCE at startup,
guaranteeing sub-100ms response latencies during serving.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.api.schemas import LoanApplication, PredictionResponse, ReasonCode
from src.explain.shap_utils import (
    EXPECTED_TREE_FEATURE_NAMES,
    REASON_CODE_MAPPINGS,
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
        self.feature_names = EXPECTED_TREE_FEATURE_NAMES

        # Pre-build SHAP TreeExplainer ONCE at startup for fast inference
        logger.info("Initializing SHAP TreeExplainer at startup for sub-millisecond local explanations …")
        self.explainer = shap.TreeExplainer(self.classifier)
        logger.info("SHAP TreeExplainer initialized successfully.")

        # Thresholds and risk bands
        self.model_version: str = self.api_cfg.get("model_version", "1.0.0")
        self.decision_threshold: float = float(self.api_cfg.get("decision_threshold", 0.1535))
        self.review_threshold: float = float(self.api_cfg.get("review_threshold", 0.3000))

        risk_bands = self.api_cfg.get("risk_bands", {})
        self.low_upper: float = float(risk_bands.get("low_upper", 0.05))
        self.medium_upper: float = float(risk_bands.get("medium_upper", 0.1535))
        self.high_upper: float = float(risk_bands.get("high_upper", 0.3000))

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
        shap_values_matrix = explanation.values
        feature_names = X_t_df.columns.tolist()

        batch_reason_codes: list[list[ReasonCode]] = []

        for row_idx in range(len(X_t_df)):
            shap_vals = shap_values_matrix[row_idx]
            feat_vals = X_t_df.iloc[row_idx].values

            # Risk-increasing factors have positive SHAP contribution
            risk_factors = []
            for feat, s_val, f_val in zip(feature_names, shap_vals, feat_vals, strict=False):
                if s_val > 0:
                    risk_factors.append((feat, float(s_val), float(f_val)))

            # Sort descending by SHAP impact
            risk_factors.sort(key=lambda x: x[1], reverse=True)

            # If fewer than top_k positive factors, take the top relative factors
            if len(risk_factors) < top_k:
                all_sorted = sorted(
                    zip(feature_names, shap_vals, feat_vals, strict=False),
                    key=lambda x: x[1],
                    reverse=True,
                )
                risk_factors = [(f, float(s), float(v)) for f, s, v in all_sorted[:top_k]]
            else:
                risk_factors = risk_factors[:top_k]

            row_codes: list[ReasonCode] = []
            for rank, (f_name, s_val, f_val) in enumerate(risk_factors, start=1):
                msg = REASON_CODE_MAPPINGS.get(
                    f_name,
                    f"Elevated risk associated with {f_name.replace('_', ' ')}",
                )
                row_codes.append(
                    ReasonCode(
                        rank=rank,
                        feature=f_name,
                        shap_value=round(s_val, 4),
                        feature_value=round(f_val, 4) if not np.isnan(f_val) else None,
                        reason_code=msg,
                    )
                )

            batch_reason_codes.append(row_codes)

        return batch_reason_codes

    def predict(
        self,
        application: LoanApplication,
        explain: bool = False,
        top_k: int = 3,
        request_id: str | None = None,
    ) -> PredictionResponse:
        """Score a single credit loan application with optional SHAP reason codes."""
        raw_dict = application.to_raw_dict()
        df = pd.DataFrame([raw_dict])

        # Calibrated default probability
        prob = float(self.calibrated_pipeline.predict_proba(df)[0, 1])
        prob = round(prob, 4)

        risk_band, decision = self._determine_risk_band_and_decision(prob)

        reason_codes: list[ReasonCode] | None = None
        if explain:
            X_t = self.preprocessor.transform(df)
            X_t_df = pd.DataFrame(X_t, columns=self.feature_names)
            reason_codes = self._compute_reason_codes(X_t_df, top_k=top_k)[0]

        return PredictionResponse(
            pd=prob,
            risk_band=risk_band,
            decision=decision,
            reason_codes=reason_codes,
            model_version=self.model_version,
            request_id=request_id,
        )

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
            prob = round(float(p), 4)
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

