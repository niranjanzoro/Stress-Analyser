# ML Evaluation & Acceptance Report (`ML_EVALUATION.md`)

> **Authoritative source**: metrics for the **saved models** are taken from `models/*/metadata.json`
> (the actual training run). The comparison-run rows in the tables below are from a separate
> benchmarking run and may differ slightly from saved-model metadata due to different CV splits
> or random states. `reports/evaluation_structured.json` is the machine-readable single source of
> truth for the saved models. **Do not hand-edit this file.**

All metrics below were produced by running `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training split and evaluating once on the stratified 20% holdout split, against the pre-committed thresholds in [reports/ACCEPTANCE_CRITERIA.md](ACCEPTANCE_CRITERIA.md).

---

## 1. Stress Model Evaluation (`n_train = 880`, `n_test = 220`)

| Model | CV Macro-F1 (Mean ± Std) | CV Mean − Std | Holdout Acc | Holdout Macro-F1 | Mean Brier Score |
|---|---:|---:|---:|---:|---:|
| `DummyClassifier(most_frequent)` | 0.1691 ± 0.0008 | 0.1682 | 0.3364 | 0.1678 | 0.4424 |
| `LogisticRegression` | 0.8909 ± 0.0371 | 0.8538 | 0.8636 | 0.8646 | 0.0594 |
| **`SVC(C=10, linear)` (saved — from metadata.json)** | **0.9026 ± 0.0283** | **0.8743** | **0.8455** | **0.8459** | **0.0693** |
| `RandomForestClassifier` | 0.8903 ± 0.0192 | 0.8711 | 0.8455 | 0.8453 | 0.0500 |

> Note: the saved-model CV row was updated in Phase S5 to match `models/stress/metadata.json`
> (authoritative). A prior version of this file showed `0.9003 ± 0.0239` from a comparison-run
> variant with a different random split order; the saved model and all API responses use the
> metadata values above.

### Saved `SVC(C=10, linear)` Per-Class Holdout Report & Confusion Matrix
- **Low** (support=74): precision=0.8696, recall=0.8108, F1=0.8392
- **Medium** (support=72): precision=0.8841, recall=0.8472, F1=0.8652
- **High** (support=74): precision=0.7927, recall=0.8784, F1=0.8333
- Confusion Matrix (`rows=true, cols=pred [Low, Medium, High]`):
  ```
  [[60,  6,  8],
   [ 2, 61,  9],
   [ 7,  2, 65]]
  ```
- **Acceptance Status:** **`ACCEPTED WITH LIMITATIONS`**
  - Beats DummyClassifier macro-F1 by `+0.6781` (≥ 0.10 ✅), `CV mean - std = 0.8743 > 0.1691` ✅, all per-class recalls ≥ 0.50 ✅, leakage audit clean ✅.
  - Limitation: Kaggle benchmark provenance/demographics are `UNKNOWN` (external validation needed).

---

## 2. Burnout Model Evaluation (`n_train = 72`, `n_test = 18`)

*Note: Sample size (`n_test = 18`) is too small for calibration / Brier score reporting.*

| Model | CV Macro-F1 (Mean ± Std) | CV Mean − Std | Holdout Acc | Holdout Macro-F1 |
|---|---:|---:|---:|---:|
| `DummyClassifier(most_frequent)` | 0.2093 ± 0.0084 | 0.2009 | 0.4444 | 0.2051 |
| `LogisticRegression` | 0.3894 ± 0.0783 | 0.3110 | 0.2222 | 0.2224 |
| **`DecisionTreeClassifier(max_depth=3)` (saved — from metadata.json)** | **0.3240 ± 0.1060** | **0.2180** | **0.2778** | **0.2794** |
| `RandomForestClassifier` | 0.2859 ± 0.0747 | 0.2112 | 0.3333 | 0.1739 |

> Note: the saved-model CV row was updated in Phase S5 to match `models/burnout/metadata.json`
> (authoritative). A prior version of this file showed `0.3667 ± 0.0735` from a comparison-run
> variant; the saved model and all API responses use the metadata values above.

### Saved `DecisionTreeClassifier(max_depth=3)` Per-Class Holdout Report & Confusion Matrix
- **Low** (support=8): precision=0.2857, recall=0.2500, F1=0.2667
- **Moderate** (support=4): precision=0.3333, recall=0.2500, F1=0.2857
- **High** (support=6): precision=0.2500, recall=0.3333, F1=0.2857
- Confusion Matrix (`rows=true, cols=pred [Low, Moderate, High]`):
  ```
  [[2, 2, 4],
   [1, 1, 2],
   [4, 0, 2]]
  ```
- **Acceptance Status:** **`EXPLORATORY`**
  - Fails held-out superiority gate (`0.2794 - 0.2051 = +0.0743 < 0.10` ❌).
  - Fails per-class recall floor (`0.2500`, `0.2500`, `0.3333` — all `< 0.50` ❌).
  - Sample size `n=90 < 200` and high CV variance (`std/mean = 32.7%`).
  - Retained strictly as an exploratory prototype with prominent UI/API warnings. Requires 300–500+ genuine student responses to evaluate whether lifestyle features carry predictive signal for CBI burnout.

