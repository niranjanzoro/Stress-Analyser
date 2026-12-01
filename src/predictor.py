"""
predictor.py
------------
Shared prediction, validation, model-loading, and explanation module
used by both the FastAPI backend (backend/main.py) and Streamlit UI (app/streamlit_app.py).

Security note:
- Serialized joblib artifacts are loaded ONLY from the trusted local MODELS_DIR
  defined in src/config.py, never from user-supplied paths.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .config import (
    MODELS_DIR,
    STRESS_FEATURES,
    STRESS_FEATURE_RANGES,
    STRESS_FEATURE_LABELS,
    STRESS_CLASSES,
    BURNOUT_FEATURES,
    BURNOUT_NUMERIC_FEATURES,
    BURNOUT_CATEGORICAL_FEATURES,
    BURNOUT_FEATURE_RANGES,
    BURNOUT_FEATURE_LABELS,
    BURNOUT_CLASSES,
    FIELD_OF_STUDY_OPTIONS,
    GENDER_OPTIONS,
)
from .loader import ModelNotReadyError, load_model_artifacts
from .validation import validate_stress_inputs, validate_burnout_inputs
from .recommendations import get_stress_recommendations, get_burnout_recommendations
from .explain import build_shap_explainer, get_top_shap_features


class InputValidationError(ValueError):
    """Raised when input validation fails."""

    def __init__(self, errors: List[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


def _empty_model_state(target: str) -> Dict[str, Any]:
    features = STRESS_FEATURES if target == "stress" else BURNOUT_FEATURES
    return {
        "pipeline": None,
        "thresholds": {},
        "feature_names": list(features),
        "meta": {},
        "load_error": None,
    }


def _target_error(code: str, message: str, details: Optional[List[str]] = None) -> Dict[str, Any]:
    error: Dict[str, Any] = {"code": code, "message": message}
    if details is not None:
        error["details"] = details
    return {"status": "error", "error": error}


class PredictorService:
    """Unified prediction service for stress and burnout models."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.models: Dict[str, Dict[str, Any]] = {
            "stress": _empty_model_state("stress"),
            "burnout": _empty_model_state("burnout"),
        }
        self.load_models()

    def load_models(self) -> None:
        """Load stress and burnout artifacts through the fail-closed loader."""
        for target in ("stress", "burnout"):
            try:
                loaded = load_model_artifacts(target, self.models_dir)
                loaded["load_error"] = None
                self.models[target] = loaded
            except ModelNotReadyError as exc:
                state = _empty_model_state(target)
                state["load_error"] = str(exc)
                self.models[target] = state
            except Exception:
                state = _empty_model_state(target)
                state["load_error"] = "Model artifacts failed validation."
                self.models[target] = state

    def health_status(self) -> Dict[str, Any]:
        """Return model readiness only (no internal paths or stack traces)."""
        stress_ready = self.models["stress"]["pipeline"] is not None
        burnout_ready = self.models["burnout"]["pipeline"] is not None
        return {
            "status": "healthy" if (stress_ready and burnout_ready) else "degraded",
            "models_ready": {
                "stress": stress_ready,
                "burnout": burnout_ready,
            },
        }

    def get_metadata(self) -> Dict[str, Any]:
        """Return saved model metadata and canonical input schemas."""
        return {
            "stress_model": self.models["stress"]["meta"],
            "burnout_model": self.models["burnout"]["meta"],
            "schemas": {
                "stress": {
                    "features": STRESS_FEATURES,
                    "ranges": {k: list(v) for k, v in STRESS_FEATURE_RANGES.items()},
                    "labels": STRESS_FEATURE_LABELS,
                    "classes": STRESS_CLASSES,
                },
                "burnout": {
                    "features": BURNOUT_FEATURES,
                    "numeric_features": BURNOUT_NUMERIC_FEATURES,
                    "categorical_features": BURNOUT_CATEGORICAL_FEATURES,
                    "ranges": {k: list(v) for k, v in BURNOUT_FEATURE_RANGES.items()},
                    "labels": BURNOUT_FEATURE_LABELS,
                    "options": {
                        "field_of_study": FIELD_OF_STUDY_OPTIONS,
                        "gender": GENDER_OPTIONS,
                    },
                    "classes": BURNOUT_CLASSES,
                },
            },
        }

    def predict_stress(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Validate inputs, predict stress level, compute optional SHAP and recommendations."""
        state = self.models["stress"]
        pipe = state["pipeline"]
        if pipe is None:
            raise ModelNotReadyError("Stress model is not loaded or trained.")

        is_valid, errors = validate_stress_inputs(inputs)
        if not is_valid:
            raise InputValidationError(errors)

        # Enforce exact feature order
        X_df = pd.DataFrame([{col: inputs[col] for col in STRESS_FEATURES}], columns=STRESS_FEATURES)

        pred_label = str(pipe.predict(X_df)[0])
        raw_probs = pipe.predict_proba(X_df)[0]
        raw_map = {str(cls): round(float(p), 4) for cls, p in zip(pipe.classes_, raw_probs)}
        prob_dict = {cls: raw_map.get(cls, 0.0) for cls in STRESS_CLASSES}

        top_factors: List[Dict[str, Any]] = []
        shap_available = False
        try:
            explainer, _ = build_shap_explainer(pipe, X_df, state["feature_names"])
            shap_pairs = get_top_shap_features(
                pipe,
                explainer,
                X_df,
                state["feature_names"],
                STRESS_CLASSES,
                pred_label,
                top_n=5,
            )
            shap_available = True
            for feat, val in shap_pairs:
                f_val = round(float(val), 4)
                top_factors.append(
                    {
                        "feature": feat,
                        "impact": f_val,
                        "direction": (
                            f"contributed toward predicting {pred_label}"
                            if f_val > 0
                            else f"contributed against predicting {pred_label}"
                        ),
                    }
                )
        except Exception:
            top_factors = []
            shap_available = False

        recs = get_stress_recommendations(
            pred_label,
            inputs,
            state["thresholds"],
            [(tf["feature"], tf["impact"]) for tf in top_factors],
        )

        meta = state["meta"]
        return {
            "target": "stress",
            "predicted_label": pred_label,
            "class_probabilities": prob_dict,
            "top_factors": top_factors,
            "shap_available": shap_available,
            "recommendations": recs,
            "is_exploratory": bool(meta.get("is_exploratory", False)),
            "model_name": meta.get("model_name", "Unknown"),
            "acceptance_status": meta.get("acceptance_status", "UNVERIFIED"),
            "acceptance_reasons": list(meta.get("acceptance_reasons", [])),
            "probability_note": "Estimated class probabilities reflect relative model scores, not clinical certainty.",
            "disclaimer": "Early-awareness screening aid only. Not a medical or psychological diagnosis.",
        }

    def predict_burnout(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Validate inputs, predict burnout risk, compute optional SHAP and recommendations."""
        state = self.models["burnout"]
        pipe = state["pipeline"]
        if pipe is None:
            raise ModelNotReadyError("Burnout model is not loaded or trained.")

        is_valid, errors = validate_burnout_inputs(inputs)
        if not is_valid:
            raise InputValidationError(errors)

        # Enforce exact feature order
        X_df = pd.DataFrame([{col: inputs[col] for col in BURNOUT_FEATURES}], columns=BURNOUT_FEATURES)

        pred_label = str(pipe.predict(X_df)[0])
        raw_probs = pipe.predict_proba(X_df)[0]
        raw_map = {str(cls): round(float(p), 4) for cls, p in zip(pipe.classes_, raw_probs)}
        prob_dict = {cls: raw_map.get(cls, 0.0) for cls in BURNOUT_CLASSES}

        top_factors: List[Dict[str, Any]] = []
        shap_available = False
        try:
            explainer, _ = build_shap_explainer(pipe, X_df, state["feature_names"])
            shap_pairs = get_top_shap_features(
                pipe,
                explainer,
                X_df,
                state["feature_names"],
                BURNOUT_CLASSES,
                pred_label,
                top_n=5,
            )
            shap_available = True
            for feat, val in shap_pairs:
                f_val = round(float(val), 4)
                top_factors.append(
                    {
                        "feature": feat,
                        "impact": f_val,
                        "direction": (
                            f"contributed toward predicting {pred_label}"
                            if f_val > 0
                            else f"contributed against predicting {pred_label}"
                        ),
                    }
                )
        except Exception:
            top_factors = []
            shap_available = False

        recs = get_burnout_recommendations(
            pred_label,
            inputs,
            state["thresholds"],
            [(tf["feature"], tf["impact"]) for tf in top_factors],
        )

        meta = state["meta"]
        return {
            "target": "burnout",
            "predicted_label": pred_label,
            "class_probabilities": prob_dict,
            "top_factors": top_factors,
            "shap_available": shap_available,
            "recommendations": recs,
            "is_exploratory": bool(meta.get("is_exploratory", True)),
            "model_name": meta.get("model_name", "Unknown"),
            "acceptance_status": meta.get("acceptance_status", "EXPLORATORY"),
            "acceptance_reasons": list(meta.get("acceptance_reasons", [])),
            "probability_note": "Exploratory uncalibrated model scores only; do not interpret as certainty or diagnosis.",
            "disclaimer": "Exploratory early-awareness screening aid only. Not a medical or psychological diagnosis.",
        }

    def predict_all(
        self,
        stress_inputs: Optional[Dict[str, Any]] = None,
        burnout_inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Run requested predictions independently.
        Returns explicit per-target status ('ok' or 'error') so a failure in one
        model never produces a misleading combined success. Each target result
        uses the same shape, with either a 'result' or a structured 'error'.
        """
        if stress_inputs is None and burnout_inputs is None:
            raise InputValidationError(["At least one of 'stress' or 'burnout' inputs must be provided."])

        results: Dict[str, Any] = {}
        if stress_inputs is not None:
            try:
                results["stress"] = {"status": "ok", "result": self.predict_stress(stress_inputs)}
            except InputValidationError as exc:
                results["stress"] = _target_error("validation_failed", "Stress input validation failed.", exc.errors)
            except ModelNotReadyError as exc:
                results["stress"] = _target_error("model_not_ready", str(exc))
            except Exception:
                results["stress"] = _target_error("prediction_failed", "Stress prediction failed.")

        if burnout_inputs is not None:
            try:
                results["burnout"] = {"status": "ok", "result": self.predict_burnout(burnout_inputs)}
            except InputValidationError as exc:
                results["burnout"] = _target_error("validation_failed", "Burnout input validation failed.", exc.errors)
            except ModelNotReadyError as exc:
                results["burnout"] = _target_error("model_not_ready", str(exc))
            except Exception:
                results["burnout"] = _target_error("prediction_failed", "Burnout prediction failed.")

        return results


def _get_singleton() -> "PredictorService":
    """Return the shared PredictorService, creating it on first call (lazy init)."""
    global _predictor_singleton
    if _predictor_singleton is None:
        _predictor_singleton = PredictorService()
    return _predictor_singleton


_predictor_singleton: "PredictorService | None" = None


def _reset_singleton_for_testing(new_service: "PredictorService | None" = None) -> None:
    """Replace the singleton — only for use in tests."""
    global _predictor_singleton
    _predictor_singleton = new_service


# Lazy proxy used by backend/main.py and streamlit_app.py
class _LazyProxy:
    """Transparent proxy that loads the real PredictorService on first attribute access."""

    def __getattr__(self, name: str):
        return getattr(_get_singleton(), name)


predictor_service = _LazyProxy()  # type: ignore[assignment]
