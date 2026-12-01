"""
tests/test_api_and_predictor.py
--------------------------------
Phase 2 tests for shared PredictorService, FastAPI endpoints, CORS,
error handling, feature ordering, SHAP failure resilience, and Streamlit import.

Design note:
- Tests that exercise model logic use the real PredictorService (loads joblib artifacts).
- Tests that only need the HTTP layer use a pre-loaded client fixture so the
  singleton is initialised once and reused across tests.
"""

import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# Ensure src/ is on the path
from src.predictor import (
    InputValidationError,
    ModelNotReadyError,
    PredictorService,
    _reset_singleton_for_testing,
)
from src.config import BURNOUT_CLASSES, STRESS_CLASSES


VALID_STRESS_PAYLOAD = {
    "anxiety_level": 14,
    "self_esteem": 15,
    "mental_health_history": 1,
    "depression": 15,
    "headache": 3,
    "blood_pressure": 2,
    "sleep_quality": 2,
    "breathing_problem": 3,
    "noise_level": 3,
    "living_conditions": 2,
    "safety": 2,
    "basic_needs": 2,
    "academic_performance": 2,
    "study_load": 4,
    "teacher_student_relationship": 2,
    "future_career_concerns": 4,
    "social_support": 2,
    "peer_pressure": 3,
    "extracurricular_activities": 2,
    "bullying": 3,
}

VALID_BURNOUT_PAYLOAD = {
    "age": 21,
    "sleep_hours": 6.0,
    "study_hours": 9.0,
    "screen_time_hrs": 7.0,
    "attendance_pct": 80,
    "physical_activity_days": 2,
    "caffeine_per_day": 3,
    "academic_workload": 4,
    "exam_pressure": 4,
    "social_support": 3,
    "year_of_study": 3,
    "field_of_study": "Engineering / Technology",
    "gender": "Female",
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_service():
    """Real PredictorService with actual joblib artifacts loaded once per module."""
    svc = PredictorService()
    return svc


@pytest.fixture(scope="module")
def api_client(real_service):
    """FastAPI TestClient backed by the real PredictorService."""
    # Inject the already-loaded service into the singleton slot
    _reset_singleton_for_testing(real_service)
    from fastapi.testclient import TestClient
    from backend.main import app
    client = TestClient(app, raise_server_exceptions=False)
    yield client
    _reset_singleton_for_testing(None)


# ---------------------------------------------------------------------------
# CORS configuration
# ---------------------------------------------------------------------------

class TestCors:
    def test_no_wildcard_when_unset(self, monkeypatch):
        monkeypatch.delenv("CORS_ORIGINS", raising=False)
        from backend.main import get_cors_origins
        origins = get_cors_origins()
        assert "*" not in origins
        assert any("127.0.0.1" in o for o in origins)

    def test_star_filtered_from_env(self, monkeypatch):
        monkeypatch.setenv("CORS_ORIGINS", "*, http://localhost:3000")
        from backend.main import get_cors_origins
        origins = get_cors_origins()
        assert "*" not in origins
        assert origins == ["http://localhost:3000"]


# ---------------------------------------------------------------------------
# Health and metadata endpoints
# ---------------------------------------------------------------------------

class TestHealthAndMetadata:
    def test_health_via_root(self, api_client):
        resp = api_client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert set(data.keys()) == {"status", "models_ready"}
        assert set(data["models_ready"].keys()) == {"stress", "burnout"}

    def test_health_via_api_prefix(self, api_client):
        resp = api_client.get("/api/health")
        assert resp.status_code == 200
        assert "models_ready" in resp.json()

    def test_metadata_returns_models_and_schemas(self, api_client):
        resp = api_client.get("/api/metadata")
        assert resp.status_code == 200
        data = resp.json()
        assert "stress_model" in data
        assert "burnout_model" in data
        assert "schemas" in data
        assert "ranges" in data["schemas"]["stress"]
        assert "ranges" in data["schemas"]["burnout"]


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

class TestInputValidation:
    def test_missing_field_returns_422(self, api_client):
        incomplete = dict(VALID_STRESS_PAYLOAD)
        incomplete.pop("anxiety_level")
        resp = api_client.post("/api/predict/stress", json=incomplete)
        assert resp.status_code == 422
        body = resp.json()
        assert "error" in body or "detail" in body

    def test_out_of_range_returns_422(self, api_client):
        bad = dict(VALID_STRESS_PAYLOAD)
        bad["anxiety_level"] = 999
        resp = api_client.post("/api/predict/stress", json=bad)
        assert resp.status_code == 422

    def test_boolean_input_rejected_by_validator(self):
        from src.validation import validate_stress_inputs
        bad = dict(VALID_STRESS_PAYLOAD)
        bad["anxiety_level"] = True
        is_valid, errors = validate_stress_inputs(bad)
        assert not is_valid
        assert any("anxiety_level" in e for e in errors)

    def test_nan_input_rejected_by_validator(self):
        from src.validation import validate_stress_inputs
        bad = dict(VALID_STRESS_PAYLOAD)
        bad["anxiety_level"] = float("nan")
        is_valid, errors = validate_stress_inputs(bad)
        assert not is_valid

    def test_invalid_category_rejected(self, api_client):
        bad = dict(VALID_BURNOUT_PAYLOAD)
        bad["field_of_study"] = "Underwater Basket Weaving"
        resp = api_client.post("/api/predict/burnout", json=bad)
        assert resp.status_code in (400, 422)


# ---------------------------------------------------------------------------
# Model-ready checks
# ---------------------------------------------------------------------------

class TestModelReadiness:
    def test_missing_stress_model_returns_503(self, api_client, real_service):
        original = real_service.models["stress"]["pipeline"]
        try:
            real_service.models["stress"]["pipeline"] = None
            resp = api_client.post("/api/predict/stress", json=VALID_STRESS_PAYLOAD)
            assert resp.status_code == 503
            body = resp.json()
            assert "not loaded" in str(body).lower()
        finally:
            real_service.models["stress"]["pipeline"] = original


# ---------------------------------------------------------------------------
# Combined endpoint partial-failure
# ---------------------------------------------------------------------------

class TestCombinedEndpoint:
    def test_all_ok_returns_single_ok_schema(self, api_client):
        resp = api_client.post(
            "/api/predict/all",
            json={"stress": VALID_STRESS_PAYLOAD, "burnout": VALID_BURNOUT_PAYLOAD},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["stress"]["status"] == "ok"
        assert data["burnout"]["status"] == "ok"
        assert data["stress"]["result"]["predicted_label"] in STRESS_CLASSES
        assert data["burnout"]["result"]["predicted_label"] in BURNOUT_CLASSES

    def test_one_requested_target_is_allowed(self, api_client):
        resp = api_client.post("/api/predict/all", json={"stress": VALID_STRESS_PAYLOAD})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["stress"]["status"] == "ok"
        assert "burnout" not in data

    def test_no_targets_returns_422(self, api_client):
        resp = api_client.post("/api/predict/all", json={})
        assert resp.status_code == 422
        body = resp.json()
        assert body["error"] == "Validation error"
        assert body["details"]

    def test_one_model_fail_returns_200_partial(self, api_client, real_service):
        original = real_service.models["burnout"]["pipeline"]
        try:
            real_service.models["burnout"]["pipeline"] = None
            resp = api_client.post(
                "/api/predict/all",
                json={"stress": VALID_STRESS_PAYLOAD, "burnout": VALID_BURNOUT_PAYLOAD},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "partial"
            assert data["stress"]["status"] == "ok"
            assert data["stress"]["result"]["predicted_label"] in STRESS_CLASSES
            assert data["burnout"]["status"] == "error"
            assert data["burnout"]["error"]["code"] == "model_not_ready"
            assert isinstance(data["burnout"]["error"]["message"], str)
        finally:
            real_service.models["burnout"]["pipeline"] = original

    def test_both_models_fail_returns_503_error_schema(self, api_client, real_service):
        original_stress = real_service.models["stress"]["pipeline"]
        original_burnout = real_service.models["burnout"]["pipeline"]
        try:
            real_service.models["stress"]["pipeline"] = None
            real_service.models["burnout"]["pipeline"] = None
            resp = api_client.post(
                "/api/predict/all",
                json={"stress": VALID_STRESS_PAYLOAD, "burnout": VALID_BURNOUT_PAYLOAD},
            )
            assert resp.status_code == 503
            data = resp.json()
            assert data["status"] == "error"
            assert data["stress"]["status"] == "error"
            assert data["burnout"]["status"] == "error"
            assert data["stress"]["error"]["code"] == "model_not_ready"
            assert data["burnout"]["error"]["code"] == "model_not_ready"
        finally:
            real_service.models["stress"]["pipeline"] = original_stress
            real_service.models["burnout"]["pipeline"] = original_burnout

    def test_prediction_failure_returns_500_error_schema(self, api_client, real_service, monkeypatch):
        def fail(_inputs):
            raise RuntimeError("unexpected")
        monkeypatch.setattr(real_service, "predict_stress", fail)
        resp = api_client.post("/api/predict/all", json={"stress": VALID_STRESS_PAYLOAD})
        assert resp.status_code == 500
        data = resp.json()
        assert data["status"] == "error"
        assert data["stress"]["error"]["code"] == "prediction_failed"

    def test_shap_failure_does_not_fail_combined_response(self, api_client):
        with patch("src.predictor.build_shap_explainer", side_effect=RuntimeError("SHAP crashed")):
            resp = api_client.post(
                "/api/predict/all",
                json={"stress": VALID_STRESS_PAYLOAD, "burnout": VALID_BURNOUT_PAYLOAD},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["stress"]["result"]["shap_available"] is False
        assert data["burnout"]["result"]["shap_available"] is False


# ---------------------------------------------------------------------------
# SHAP resilience
# ---------------------------------------------------------------------------

class TestShapResilience:
    def test_shap_failure_still_returns_prediction(self, api_client):
        with patch("src.predictor.build_shap_explainer", side_effect=RuntimeError("SHAP crashed")):
            resp = api_client.post("/api/predict/stress", json=VALID_STRESS_PAYLOAD)
        assert resp.status_code == 200
        data = resp.json()
        assert data["predicted_label"] in STRESS_CLASSES
        assert data["shap_available"] is False
        assert data["top_factors"] == []
        assert len(data["recommendations"]) > 0


# ---------------------------------------------------------------------------
# Probability mapping and feature order
# ---------------------------------------------------------------------------

class TestProbabilityAndFeatureOrder:
    def test_stress_probabilities_sum_to_one(self, real_service):
        res = real_service.predict_stress(VALID_STRESS_PAYLOAD)
        probs = res["class_probabilities"]
        assert set(probs.keys()) == set(STRESS_CLASSES)
        assert abs(sum(probs.values()) - 1.0) < 0.01

    def test_burnout_probabilities_sum_to_one(self, real_service):
        res = real_service.predict_burnout(VALID_BURNOUT_PAYLOAD)
        probs = res["class_probabilities"]
        assert set(probs.keys()) == set(BURNOUT_CLASSES)
        assert abs(sum(probs.values()) - 1.0) < 0.01

    def test_feature_order_irrelevant_to_prediction(self, real_service):
        """Reversed dict key order must produce identical prediction (enforced by STRESS_FEATURES ordering)."""
        res1 = real_service.predict_stress(VALID_STRESS_PAYLOAD)
        reversed_payload = {k: VALID_STRESS_PAYLOAD[k] for k in reversed(list(VALID_STRESS_PAYLOAD.keys()))}
        res2 = real_service.predict_stress(reversed_payload)
        assert res1["predicted_label"] == res2["predicted_label"]
        assert res1["class_probabilities"] == res2["class_probabilities"]


# ---------------------------------------------------------------------------
# Streamlit import
# ---------------------------------------------------------------------------

class TestStreamlitImport:
    def test_streamlit_module_importable(self):
        # Must import without triggering Streamlit's server startup
        import app.streamlit_app as st_app
        assert hasattr(st_app, "main")
