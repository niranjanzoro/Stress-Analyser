# Phase 3 — Error Isolation and Combined Endpoint Contract

## Scope

- Removed the ambiguous `207 Multi-Status` response from `/api/predict/all`.
- Kept per-target isolation so one failed target does not block a successful target.
- Standardized each requested target entry to one success/error shape.
- Added an explicit request validator requiring at least one of `stress` or `burnout`.
- Kept SHAP/explanation failures non-fatal to each prediction.
- Updated the documented API contract in `README.md` and the stale `REPORT.md` claim.

## Contract

`POST /api/predict/all` returns a top-level `status` of `ok`, `partial`, or `error`.

Requested targets appear as `stress` and/or `burnout`. Each target has:

- success: `{"status": "ok", "result": {...}}`
- failure: `{"status": "error", "error": {"code": "...", "message": "...", "details": [...]}}`

Error codes are `validation_failed`, `model_not_ready`, and `prediction_failed`.

HTTP status mapping:

| Condition | HTTP status |
|---|---:|
| All requested targets succeed | `200` |
| At least one succeeds and at least one fails | `200` |
| All requested targets fail because models are unavailable | `503` |
| Invalid input or no target supplied | `422` |
| All requested targets fail unexpectedly | `500` |

The response never includes stack traces or filesystem paths.

## Commands run and exact summaries

Pinned runtime:

```powershell
$py = "$env:APPDATA\Python\Python311\site-packages\venv142\Scripts\python.exe"
& $py -m pytest -q
```

Result: `108 passed, 17 warnings in 5.71s`.

Mismatched system runtime:

```powershell
python -m pytest -q
```

Result: `11 failed, 97 passed, 36 warnings in 5.29s`. All failures are model-dependent tests that expect loaded artifacts and now receive `503`/`ModelNotReadyError` under system scikit-learn `1.5.2`; no incompatible model served a prediction. The new `503`, `422`, and `500` combined-endpoint tests passed.

## Regression coverage

- All requested targets succeed.
- One requested target is accepted without requiring the other.
- No target returns `422`.
- One target unavailable returns `200` with top-level `partial`.
- Both targets unavailable returns `503` with structured per-target errors.
- Unexpected prediction failure returns `500` with `prediction_failed`.
- SHAP failure does not fail either target or the combined response.

## Gate check

- No active model, pointer, metadata or companion artifact was modified.
- Existing single-target `/api/predict/stress` and `/api/predict/burnout` contracts are unchanged.
- `/api/predict/all` no longer emits `207`.
- Pinned runtime passes all tests; mismatched runtime remains fail-closed.
- Frontend does not call the combined endpoint, so no frontend code change was needed for this contract.
- Open issue: system Python on PATH remains incompatible by design; use the pinned runtime.
