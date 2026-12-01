# Phase 2 — Model Compatibility and Fail-Closed Loader

## Scope

- Pinned the runtime to the artifact-era dependency set.
- Made `src/loader.py` the single fail-closed artifact loader.
- Routed `PredictorService` through the loader.
- Removed warning suppression from predictor, API, Streamlit, explain and train code.
- Added loader tests and kept existing API/prediction tests passing in the pinned runtime.

## Commands run and exact summaries

```powershell
$py = "$env:APPDATA\Python\Python311\site-packages\venv142\Scripts\python.exe"
& $py -m pytest -q
```

First run after implementation: `1 failed, 101 passed, 17 warnings in 18.00s`. The single failure was a test-side exception identity mismatch: the test imported `ModelNotReadyError` from `src.loader` while the loader used by `src.predictor` was imported as top-level `loader`. The test was corrected to import the exception from the same module it calls.

Final pinned run: `102 passed, 16 warnings in 4.74s`. Remaining warnings are matplotlib/pyparsing and FastAPI/Starlette deprecations; no scikit-learn version warning appeared.

Mismatched system runtime check:

```powershell
python -m pytest -q
```

Result: `8 failed, 94 passed, 35 warnings in 9.06s`. All eight failures are model-ready/prediction tests that now fail closed because system scikit-learn is `1.5.2` while artifact metadata requires `1.4.2`. No prediction was served from incompatible artifacts.

## Loader validation

`src/loader.py` enforces, in order:

1. Pointer exists, is valid JSON, and has no duplicate keys.
2. `schema_version == 1`.
3. Exact pointer key set and field types/formats.
4. `target` matches directory; paths are relative, inside `models/<target>/`, and free of escaping symlinks.
5. Metadata has required keys and is consistent with pointer version, classes, feature order and configured schemas.
6. Artifact SHA-256 matches both pointer and metadata.
7. Installed scikit-learn exactly matches `metadata["sklearn_version"]`.
8. Companion `thresholds.joblib` and `feature_names.joblib` match trusted SHA-256 values from `src/config.py` before deserialization.
9. Loaded pipeline is a `Pipeline`, exposes `predict`/`predict_proba`, and has the expected class set.

`InconsistentVersionWarning` is promoted to an error only inside the loader's `joblib.load` calls. It is never ignored.

## Changes

- `requirements.txt`: exact pins for Python 3.11 / scikit-learn 1.4.2 runtime.
- `docs/ENVIRONMENT.md`: setup, verified venv, AppLocker note, no-suppression rule.
- `docs/MODEL_POINTER.md`: added artifact SHA-256 to required metadata keys and companion/class checks.
- `src/config.py`: trusted companion artifact SHA-256 constants and `COMPANION_SHA256` mapping.
- `src/loader.py`: strict fail-closed loader; no version mismatch bypass.
- `src/predictor.py`: uses the loader only; `PredictorService(models_dir=...)` added for tests; no direct `joblib.load`.
- `backend/main.py`, `app/streamlit_app.py`, `src/explain.py`, `src/train.py`: removed warning suppression.
- `tests/test_model_loader.py`: new loader/compatibility tests.
- `tests/test_acceptance_and_reliability.py`: SHA-256 test now exercises the strict loader.
- `tests/test_api_and_predictor.py`: removed sklearn warning suppression.

## Gate check

- No active artifact, pointer, metadata or companion file was modified in Phase 2.
- No stack trace, filesystem path or raw exception text is returned by the loader.
- Pinned runtime: all 102 tests pass.
- Mismatched runtime: models are degraded; no fallback prediction is produced.
- Open issue: system Python on PATH remains incompatible by design; use the pinned venv. Phase 8 must verify a clean environment.
