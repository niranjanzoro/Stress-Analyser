# Model Acceptance Criteria (`ACCEPTANCE_CRITERIA.md`)

**Written and locked prior to Phase 4 model evaluation.** Thresholds below must not be edited after viewing evaluation results.

---

## 1. Quantitative & Qualitative Gates

A candidate model must satisfy **all** of the following criteria to be accepted for standard screening use:

1. **Baseline Superiority (Macro-F1):**
   - Held-out macro-F1 must exceed `DummyClassifier(strategy="most_frequent")` held-out macro-F1 by at least **+0.10**.
   - Cross-validation stability lower bound: `CV_macro_F1_mean - CV_macro_F1_std > Dummy_CV_macro_F1_mean`.
2. **Per-Class Recall Floor:**
   - Held-out recall must be **≥ 0.50** for **every** target class (`Low`, `Medium`, `High` for stress; `Low`, `Moderate`, `High` for burnout).
3. **Target Leakage Check:**
   - Phase 3 (`reports/DATA_AUDIT.md`) must show no target-derived or leaky features in the feature matrix and zero train/test duplicate overlap.
4. **Variance & Sample Size Reporting:**
   - CV mean and standard deviation must be reported. If `CV_std` is large relative to `CV_mean` (e.g., `CV_std / CV_mean > 0.15` or sample size `< 200`), the model cannot receive unconditional `ACCEPTED`.
5. **Holdout Discipline:**
   - Held-out test set is evaluated **once** for final reporting; hyperparameter selection uses training-split stratified CV only.
6. **Calibration:**
   - Calibration (e.g., Brier score / reliability curve) is reported **only** if sample size supports it (`n_test >= 100` per dataset). For small datasets (`n_test < 100`), raw `predict_proba` values must NOT be presented as calibrated probabilities or certainty.

---

## 2. Status Labels

| Status | Meaning | UI / API Behaviour |
|---|---|---|
| `ACCEPTED` | Passes all quantitative gates, clean leakage audit, adequate sample size (`n >= 200`), low CV variance | Served as standard educational screening aid with normal disclaimer |
| `ACCEPTED WITH LIMITATIONS` | Passes all quantitative gates and leakage audit, but has documented caveats (e.g., benchmark provenance gaps or moderate CV variance) | Served with visible limitations notice |
| `EXPLORATORY` | Fails one or more quantitative gates OR sample size `< 200` / high variance, but retained strictly as an exploratory research prototype | Served ONLY with prominent `EXPLORATORY` warning, reasons, and data-need statement |
| `REJECTED` | Fails baseline superiority (`macro_F1 - dummy_macro_F1 < 0.10` or `CV_mean - CV_std <= dummy`) or fails leakage check | Not accepted for reliable screening; if exposed for academic inspection, must be flagged `EXPLORATORY` / `REJECTED` and never presented as reliable |

---

## 3. Artifact Integrity & Runtime Rules

- Every saved model directory (`models/<target>/`) must include `metadata.json` containing:
  - `model_name`, `version`, `feature_order`, `class_mapping`, `preprocessing_config`, `data_provenance`, `training_config`, `evaluation_method`, `metrics`, `acceptance_status`, `artifact_sha256` (SHA-256 of `pipeline.joblib`), `sklearn_version`, and `training_date`.
- `PredictorService.load_models()` must validate `pipeline.joblib` SHA-256 against `metadata.json["artifact_sha256"]` and verify `feature_order` matches `src/config.py`; if mismatched, refuse to serve the model (`ModelNotReadyError`).
- Inputs outside documented training ranges must be rejected or flagged as out-of-distribution (`is_ood`), never silently predicted as in-distribution.
