"""
backend/main.py
---------------
FastAPI REST backend serving the Student Stress and Burnout Predictor models.

Endpoints:
- GET  /health                : Service health and model readiness
- GET  /api/health            : Service health and model readiness (alias)
- GET  /api/metadata          : Model metadata, versions, metrics, and input schemas
- POST /api/predict/stress    : Predict stress level with probabilities, SHAP factors, recommendations
- POST /api/predict/burnout   : Predict burnout risk with probabilities, SHAP factors, recommendations
- POST /api/predict/all       : Predict both independently with explicit per-target status
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, model_validator

from src.config import STRESS_FEATURE_RANGES, BURNOUT_FEATURE_RANGES, FIELD_OF_STUDY_OPTIONS, GENDER_OPTIONS
from src.predictor import (
    InputValidationError,
    ModelNotReadyError,
    predictor_service,
)
from src.storage import ConsentRequiredError, LocalWellbeingStore

logger = logging.getLogger("wellbeing_api")
MAX_REQUEST_BYTES = 65536  # 64 KB request size limit

def get_store() -> LocalWellbeingStore:
    """Return a LocalWellbeingStore using current WELLBEING_DB_PATH."""
    return LocalWellbeingStore()

DEFAULT_CORS_ORIGINS = (
    "http://127.0.0.1:8000,"
    "http://localhost:8000,"
    "http://127.0.0.1:5500,"
    "http://localhost:5500,"
    "http://127.0.0.1:8501,"
    "http://localhost:8501"
)


def get_cors_origins() -> List[str]:
    """Parse explicit CORS origins from CORS_ORIGINS env var; never allow wildcard '*'."""
    raw = os.environ.get("CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
    origins = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
    if not origins:
        origins = [o.strip() for o in DEFAULT_CORS_ORIGINS.split(",")]
    return origins


LOCAL_BIND_HOSTS = {"127.0.0.1", "localhost", "::1"}


def validate_bind_host(host: str) -> str:
    """Enforce Decision 7: reject non-local bind hosts unless ALLOW_NON_LOCAL_BIND=true."""
    normalized = (host or "127.0.0.1").strip()
    if normalized not in LOCAL_BIND_HOSTS:
        allow = os.environ.get("ALLOW_NON_LOCAL_BIND", "").strip().lower() == "true"
        if not allow:
            raise RuntimeError(
                f"Refusing non-local bind host '{normalized}' without ALLOW_NON_LOCAL_BIND=true."
            )
        logger.warning("non_local_bind_enabled host=%s", normalized)
    return normalized


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_store().purge_expired()
    yield


app = FastAPI(
    title="Student Stress & Burnout Predictor API",
    description="Explainable ML REST API providing early-awareness screening for student stress and burnout risk.",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
)


def _apply_security_headers(response: Response) -> Response:
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.middleware("http")
async def security_and_privacy_middleware(request: Request, call_next):
    """Enforce request size limit, add security headers, and log metadata only (never bodies/notes)."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > MAX_REQUEST_BYTES:
                return _apply_security_headers(
                    JSONResponse(
                        status_code=413,
                        content={"error": "Payload too large", "detail": f"Max request size is {MAX_REQUEST_BYTES} bytes."},
                    )
                )
        except ValueError:
            return _apply_security_headers(
                JSONResponse(status_code=400, content={"error": "Invalid Content-Length header"})
            )

    chunks: List[bytes] = []
    total_bytes = 0
    async for chunk in request.stream():
        total_bytes += len(chunk)
        if total_bytes > MAX_REQUEST_BYTES:
            return _apply_security_headers(
                JSONResponse(
                    status_code=413,
                    content={"error": "Payload too large", "detail": f"Max request size is {MAX_REQUEST_BYTES} bytes."},
                )
            )
        chunks.append(chunk)
    request._body = b"".join(chunks)

    response = await call_next(request)
    logger.info("http_request method=%s path=%s status=%s", request.method, request.url.path, response.status_code)
    return _apply_security_headers(response)


# ─────────────────────────────────────────────────────────────────────────────
# Global Error Handlers (never expose stack traces or filesystem paths)
# ─────────────────────────────────────────────────────────────────────────────
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    clean_errors = [
        {"field": ".".join(str(x) for x in err.get("loc", [])), "message": err.get("msg", "Invalid value")}
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error": "Validation error", "details": clean_errors},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal server error", "detail": "An unexpected error occurred."},
    )


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Schemas (bounds imported from src/config.py)
# ─────────────────────────────────────────────────────────────────────────────
def _bounds(ranges: Dict[str, tuple], key: str) -> Dict[str, Any]:
    lo, hi = ranges[key]
    return {"ge": lo, "le": hi}


class StressInputSchema(BaseModel):
    anxiety_level: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "anxiety_level"))
    self_esteem: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "self_esteem"))
    mental_health_history: int = Field(..., **_bounds(STRESS_FEATURE_RANGES, "mental_health_history"))
    depression: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "depression"))
    headache: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "headache"))
    blood_pressure: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "blood_pressure"))
    sleep_quality: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "sleep_quality"))
    breathing_problem: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "breathing_problem"))
    noise_level: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "noise_level"))
    living_conditions: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "living_conditions"))
    safety: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "safety"))
    basic_needs: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "basic_needs"))
    academic_performance: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "academic_performance"))
    study_load: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "study_load"))
    teacher_student_relationship: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "teacher_student_relationship"))
    future_career_concerns: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "future_career_concerns"))
    social_support: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "social_support"))
    peer_pressure: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "peer_pressure"))
    extracurricular_activities: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "extracurricular_activities"))
    bullying: float = Field(..., **_bounds(STRESS_FEATURE_RANGES, "bullying"))


class BurnoutInputSchema(BaseModel):
    age: float = Field(..., **_bounds(BURNOUT_FEATURE_RANGES, "age"))
    sleep_hours: float = Field(..., **_bounds(BURNOUT_FEATURE_RANGES, "sleep_hours"))
    study_hours: float = Field(..., **_bounds(BURNOUT_FEATURE_RANGES, "study_hours"))
    screen_time_hrs: float = Field(..., **_bounds(BURNOUT_FEATURE_RANGES, "screen_time_hrs"))
    attendance_pct: float = Field(..., **_bounds(BURNOUT_FEATURE_RANGES, "attendance_pct"))
    physical_activity_days: float = Field(..., **_bounds(BURNOUT_FEATURE_RANGES, "physical_activity_days"))
    caffeine_per_day: float = Field(..., **_bounds(BURNOUT_FEATURE_RANGES, "caffeine_per_day"))
    academic_workload: float = Field(..., **_bounds(BURNOUT_FEATURE_RANGES, "academic_workload"))
    exam_pressure: float = Field(..., **_bounds(BURNOUT_FEATURE_RANGES, "exam_pressure"))
    social_support: float = Field(..., **_bounds(BURNOUT_FEATURE_RANGES, "social_support"))
    year_of_study: float = Field(..., **_bounds(BURNOUT_FEATURE_RANGES, "year_of_study"))
    field_of_study: Literal[
        "Engineering / Technology", "Science", "Commerce / Business",
        "Arts / Humanities", "Medicine / Health Sciences", "Other"
    ]
    gender: Literal["Male", "Female", "Non-binary / Third gender", "Prefer not to say"]


class UnifiedInputSchema(BaseModel):
    stress: Optional[StressInputSchema] = None
    burnout: Optional[BurnoutInputSchema] = None

    @model_validator(mode="after")
    def require_at_least_one_target(self) -> "UnifiedInputSchema":
        if self.stress is None and self.burnout is None:
            raise ValueError("At least one of 'stress' or 'burnout' inputs must be provided.")
        return self


class FactorImpact(BaseModel):
    feature: str
    impact: float
    direction: str


class PredictionResult(BaseModel):
    target: str
    predicted_label: str
    class_probabilities: Dict[str, float]
    top_factors: List[FactorImpact]
    shap_available: bool = False
    recommendations: List[str]
    is_exploratory: bool = False
    model_name: str = "Unknown"
    acceptance_status: str = "UNVERIFIED"
    acceptance_reasons: List[str] = []
    probability_note: str = ""
    disclaimer: str


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/health")
@app.get("/api/health")
def health_check():
    """Report model readiness only."""
    return predictor_service.health_status()


@app.get("/api/metadata")
def get_metadata():
    """Return saved model metadata and canonical input schemas."""
    return predictor_service.get_metadata()


@app.post("/api/predict/stress", response_model=PredictionResult)
def predict_stress(input_data: StressInputSchema):
    try:
        return predictor_service.predict_stress(input_data.model_dump())
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except InputValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"validation_errors": exc.errors},
        )


@app.post("/api/predict/burnout", response_model=PredictionResult)
def predict_burnout(input_data: BurnoutInputSchema):
    try:
        return predictor_service.predict_burnout(input_data.model_dump())
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except InputValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"validation_errors": exc.errors},
        )


def _combined_http_status(results: Dict[str, Dict[str, Any]]) -> int:
    entries = list(results.values())
    success_count = sum(1 for entry in entries if entry.get("status") == "ok")
    if success_count > 0:
        return status.HTTP_200_OK
    error_codes = {
        entry.get("error", {}).get("code")
        for entry in entries
        if entry.get("status") == "error"
    }
    if "model_not_ready" in error_codes:
        return status.HTTP_503_SERVICE_UNAVAILABLE
    if "validation_failed" in error_codes:
        return status.HTTP_422_UNPROCESSABLE_ENTITY
    return status.HTTP_500_INTERNAL_SERVER_ERROR


@app.post("/api/predict/all")
def predict_all(payload: UnifiedInputSchema):
    try:
        res = predictor_service.predict_all(
            stress_inputs=payload.stress.model_dump() if payload.stress else None,
            burnout_inputs=payload.burnout.model_dump() if payload.burnout else None,
        )
    except InputValidationError as exc:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "Validation error",
                "details": [{"field": "body", "message": error} for error in exc.errors],
            },
        )

    statuses = [entry.get("status") for entry in res.values()]
    if statuses and all(value == "ok" for value in statuses):
        overall_status = "ok"
    elif any(value == "ok" for value in statuses):
        overall_status = "partial"
    else:
        overall_status = "error"

    return JSONResponse(
        status_code=_combined_http_status(res),
        content={"status": overall_status, **res},
    )


class ConsentSchema(BaseModel):
    consented: bool


class SaveAssessmentSchema(BaseModel):
    target: str = Field(..., pattern="^(stress|burnout)$")
    predicted_label: str = Field(..., min_length=1, max_length=32)
    class_probabilities: Dict[str, float]
    acceptance_status: str = Field(default="UNVERIFIED", max_length=64)
    note: str = Field(default="", max_length=500)


class UpdateNoteSchema(BaseModel):
    note: str = Field(default="", max_length=500)


class RetentionSchema(BaseModel):
    retention_days: Optional[int] = Field(default=None, ge=1, le=3650)


@app.get("/api/privacy")
def get_privacy_info():
    """Return local-only privacy notice and current consent status."""
    store = get_store()
    return {
        "educational_only": True,
        "diagnostic_tool": False,
        "local_storage_only": True,
        "sqlite_unencrypted_notice": (
            "Saved history is stored locally in an unencrypted SQLite file. "
            "Protect your device with an OS password and disk encryption."
        ),
        "consent": store.get_consent_status(),
        "retention_days": store.get_retention_days(),
    }


@app.post("/api/user/consent")
def set_user_consent(payload: ConsentSchema):
    """Record explicit opt-in or opt-out consent with version and UTC timestamp."""
    return get_store().record_consent(payload.consented)


@app.get("/api/user/data")
def get_user_data():
    """Return all locally stored user data (consent, retention setting, saved assessments)."""
    store = get_store()
    return {
        "consent": store.get_consent_status(),
        "retention_days": store.get_retention_days(),
        "assessments": store.list_assessments(),
    }


@app.post("/api/user/data", status_code=status.HTTP_201_CREATED)
def save_user_assessment(payload: SaveAssessmentSchema):
    """Save an assessment summary locally (requires explicit opt-in consent)."""
    try:
        return get_store().save_assessment(
            target=payload.target,
            predicted_label=payload.predicted_label,
            class_probabilities=payload.class_probabilities,
            acceptance_status=payload.acceptance_status,
            note=payload.note,
        )
    except ConsentRequiredError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))


@app.patch("/api/user/data/{record_id}")
def update_user_note(record_id: int, payload: UpdateNoteSchema):
    """Update optional note on a locally saved assessment."""
    updated = get_store().update_note(record_id, payload.note)
    if not updated:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Record not found.")
    return {"updated": True, "id": record_id}


@app.delete("/api/user/data/{record_id}")
def delete_user_record(record_id: int):
    """Delete a single locally saved assessment record."""
    deleted = get_store().delete_assessment(record_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Record not found.")
    return {"deleted": True, "id": record_id}


@app.delete("/api/user/data")
def delete_all_user_data():
    """Irreversibly delete all locally stored assessments, consent records, and settings."""
    return get_store().delete_all_data()


@app.get("/api/user/export")
def export_user_data(format: str = Query(default="json", pattern="^(json|csv)$")):
    """Export locally stored user data as JSON or CSV."""
    store = get_store()
    if format == "csv":
        return PlainTextResponse(
            content=store.export_csv(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="wellbeing_history.csv"'},
        )
    return store.export_json()


@app.put("/api/user/retention")
def set_user_retention(payload: RetentionSchema):
    """Set or clear optional local retention preference in days."""
    get_store().set_retention_days(payload.retention_days)
    return {"retention_days": payload.retention_days}


if __name__ == "__main__":
    import uvicorn

    host = validate_bind_host(os.environ.get("API_HOST", "127.0.0.1"))
    port = int(os.environ.get("API_PORT", "8000"))
    uvicorn.run("backend.main:app", host=host, port=port, reload=True)
