# Dataset Provenance & Leakage Audit (`DATA_AUDIT.md`)

Machine-readable companion: [data/DATASET_CARD.json](../data/DATASET_CARD.json)

---

## 1. Stress Dataset (`data/raw/StressLevelDataset.csv`)

### 1.1 Provenance
- **Source:** Kaggle — `rxnach/student-stress-factors-a-comprehensive-analysis`
- **URL:** https://www.kaggle.com/datasets/rxnach/student-stress-factors-a-comprehensive-analysis
- **Licence:** Apache 2.0 (per Kaggle dataset metadata; verify upstream if redistributing)
- **Dataset type:** Public benchmark (questionnaire-based tabular dataset)
- **Collection date:** `UNKNOWN`
- **Population (who, where, age range):** Students; exact institution, country, and age range `UNKNOWN`
- **Sample size:** 1,100 rows × 21 columns (20 features + 1 target)
- **Consent / anonymisation:** Publicly released anonymised tabular dataset; contains no names, emails, IDs, or free-text PII.

### 1.2 Quality & Split Integrity
Verified by running `prepare_stress_data()` and pandas diagnostics:
- **Missing values:** 0 across all 21 columns
- **Exact duplicate rows:** 0 (feature-only duplicate rows: 0)
- **Out-of-range values:** 0 against `STRESS_FEATURE_RANGES` in `src/config.py`
- **Class distribution (`stress_level`):**
  - `0` (`Low`): 373 (33.9%)
  - `1` (`Medium`): 358 (32.5%)
  - `2` (`High`): 369 (33.5%)
- **Train / Test split:** 80/20 stratified split (`RANDOM_STATE = 42`) → **880 train / 220 test**
- **Train/Test exact row overlap:** **0**
- **Preprocessing fit:** `SimpleImputer(strategy="median")` and `StandardScaler()` are inside `sklearn.pipeline.Pipeline` and fit on `X_train` only.

### 1.3 Target Construction
- `stress_level` is a pre-existing integer column (`0, 1, 2`) mapped to `{"0": "Low", "1": "Medium", "2": "High"}` via `STRESS_LABEL_MAP` in `src/config.py`.
- Exact upstream questionnaire formula used to assign `0/1/2` in the Kaggle dataset is `UNKNOWN`.

### 1.4 Per-Feature Leakage Audit & Ablation
All 20 features are available at screening time and none is a deterministic formula output of `stress_level` in our codebase. However, all 20 features show strong correlation (`|r| = 0.394` to `0.756`) and mutual information (`MI = 0.240` to `0.745`) with `stress_level`.

**Ablation test (SVC `C=1, kernel='rbf'` on 880 train / 220 test):**
- All 20 features: `acc = 0.8545`, `macro_f1 = 0.8550`
- Without 4 psychological features (`anxiety_level`, `self_esteem`, `mental_health_history`, `depression`): `acc = 0.8364`, `macro_f1 = 0.8368` (Δ macro-F1 = `-0.0182`)
- Without `blood_pressure`: `acc = 0.8500`, `macro_f1 = 0.8502` (Δ macro-F1 = `-0.0048`)
- Without psychological features + `blood_pressure`: `acc = 0.8364`, `macro_f1 = 0.8367`

Because removing the psychological symptom indicators or `blood_pressure` changes held-out macro-F1 by less than 0.02, the model does not rely on a single proxy-target leak.

| Feature | Type | Range | Corr | MI | Formula Part? | Available at Predict Time? | Verdict | Reasoning |
|---|---|---|---|---|---|---|---|---|
| `anxiety_level` | int | 0–21 | +0.737 | 0.660 | No | Yes | **Keep with caveat** | Self-reported symptom indicator; high correlation, ablation shows minimal reliance |
| `self_esteem` | int | 0–30 | -0.756 | 0.624 | No | Yes | **Keep with caveat** | Self-reported psychological indicator; high correlation |
| `mental_health_history` | int | 0–1 | +0.649 | 0.240 | No | Yes | **Keep** | Binary history indicator available at screening time |
| `depression` | int | 0–27 | +0.734 | 0.660 | No | Yes | **Keep with caveat** | Self-reported symptom indicator; construct overlap with distress |
| `headache` | int | 0–5 | +0.713 | 0.574 | No | Yes | **Keep** | Physiological indicator |
| `blood_pressure` | int | 1–3 | +0.394 | 0.745 | No | Yes | **Keep with caveat** | Highest MI (0.745), non-linear relationship; ablation Δ = -0.0048 |
| `sleep_quality` | int | 0–5 | -0.749 | 0.667 | No | Yes | **Keep** | Modifiable lifestyle factor |
| `breathing_problem` | int | 0–5 | +0.574 | 0.368 | No | Yes | **Keep** | Physiological indicator |
| `noise_level` | int | 0–5 | +0.663 | 0.447 | No | Yes | **Keep** | Environmental stressor |
| `living_conditions` | int | 0–5 | -0.582 | 0.388 | No | Yes | **Keep** | Environmental indicator |
| `safety` | int | 0–5 | -0.710 | 0.511 | No | Yes | **Keep** | Environmental indicator |
| `basic_needs` | int | 0–5 | -0.709 | 0.506 | No | Yes | **Keep** | Environmental indicator |
| `academic_performance` | int | 0–5 | -0.721 | 0.519 | No | Yes | **Keep** | Academic indicator |
| `study_load` | int | 0–5 | +0.634 | 0.391 | No | Yes | **Keep** | Modifiable academic workload indicator |
| `teacher_student_relationship` | int | 0–5 | -0.680 | 0.518 | No | Yes | **Keep** | Academic support indicator |
| `future_career_concerns` | int | 0–5 | +0.743 | 0.669 | No | Yes | **Keep** | Career/academic stressor |
| `social_support` | int | 0–3 | -0.632 | 0.513 | No | Yes | **Keep** | Social support indicator |
| `peer_pressure` | int | 0–5 | +0.691 | 0.484 | No | Yes | **Keep** | Social stressor |
| `extracurricular_activities` | int | 0–5 | +0.693 | 0.518 | No | Yes | **Keep** | Lifestyle/social indicator |
| `bullying` | int | 0–5 | +0.751 | 0.670 | No | Yes | **Keep** | Social stressor |

### 1.5 Representativeness & Limitations
- Exact institution, country, and demographic breakdown are `UNKNOWN`.
- High uniform correlations across almost all 20 variables suggest a heavily structured or synthetically smoothed benchmark; real-world student populations outside this distribution may show lower accuracy.
- Independent prospective student data with documented demographics and validated clinical/self-report stress scales would be required for external validation.

---

## 2. Burnout Dataset (`data/raw/burnout_survey.csv`)

### 2.1 Provenance
- **Source:** Project Google Form survey (`survey/google_form_questions.md`)
- **URL:** Local file only (`data/raw/burnout_survey.csv` is `.gitignore`d and not committed)
- **Licence:** Project-internal survey data (not cleared for public redistribution)
- **Dataset type:** Survey
- **Collection date:** `UNKNOWN`
- **Population (who, where, age range):** Students aged 17–35 in sample; exact institution/country `UNKNOWN`
- **Sample size:** 90 rows × 26 columns (13 features + 12 CBI items + `self_rated_stress`)
- **Consent / anonymisation:** Anonymous Google Form (no name, email, or roll number); consent checkbox required per `survey/google_form_questions.md`.

### 2.2 Quality & Split Integrity
- **Missing values:** 0 across all 26 columns
- **Exact duplicate rows:** 0 (feature-only duplicate rows: 0)
- **Out-of-range values:** 0 against `BURNOUT_FEATURE_RANGES`
- **Class distribution (`burnout_label`):** `Low`: 41 (45.6%), `High`: 30 (33.3%), `Moderate`: 19 (21.1%)
- **Train / Test split:** 80/20 stratified split (`RANDOM_STATE = 42`) → **72 train / 18 test**
- **Train/Test exact row overlap:** **0**
- **Preprocessing fit:** `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numeric; `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` for categorical) is inside `Pipeline` and fit on `X_train` only.

### 2.3 Target Construction Verification
`src/preprocessing.py::derive_burnout_label()` matches `survey/scoring_guide.md`:
1. `personal_score` = mean of `q15_tired`..`q20_weak_ill` (6 items, 0–100 scale)
2. `study_score` = mean of `q21_drain_energy`..`q26_frustrated` (6 items, 0–100 scale)
3. `composite` = `(personal_score + study_score) / 2`
4. Cut-offs: `< 50 -> "Low"`, `50 <= score < 75 -> "Moderate"`, `>= 75 -> "High"`

### 2.4 Per-Feature Leakage Audit
**Critical leakage rule enforced:** All 12 CBI items (`BURNOUT_ITEM_COLS`) and `self_rated_stress` (`SELF_RATED_STRESS_COL`) are explicitly dropped in `prepare_burnout_data()` before `X` is constructed.

| Feature | Type | Range / Categories | Corr | MI | Formula Part? | Available at Predict Time? | Verdict | Reasoning |
|---|---|---|---|---|---|---|---|---|
| `age` | numeric | 17–35 | -0.017 | 0.000 | No | Yes | **Keep with caveat** | Non-leaky; near-zero signal in 90-row sample |
| `sleep_hours` | numeric | 0–16 (obs: 0.1–15.5) | +0.041 | 0.000 | No | Yes | **Keep with caveat** | Non-leaky; near-zero signal in 90-row sample |
| `study_hours` | numeric | 0–18 (obs: 0.3–17.9) | +0.018 | 0.000 | No | Yes | **Keep with caveat** | Non-leaky; near-zero signal in 90-row sample |
| `screen_time_hrs` | numeric | 0–18 (obs: 0.3–17.6) | -0.052 | 0.035 | No | Yes | **Keep with caveat** | Non-leaky; weak signal in 90-row sample |
| `attendance_pct` | numeric | 0–100 | -0.103 | 0.000 | No | Yes | **Keep with caveat** | Non-leaky; weak signal in 90-row sample |
| `physical_activity_days` | numeric | 0–7 | -0.085 | 0.100 | No | Yes | **Keep with caveat** | Non-leaky; weak signal in 90-row sample |
| `caffeine_per_day` | numeric | 0–15 | -0.136 | 0.097 | No | Yes | **Keep with caveat** | Non-leaky; weak signal in 90-row sample |
| `academic_workload` | numeric | 1–5 | +0.021 | 0.029 | No | Yes | **Keep with caveat** | Non-leaky; weak signal in 90-row sample |
| `exam_pressure` | numeric | 1–5 | +0.054 | 0.000 | No | Yes | **Keep with caveat** | Non-leaky; near-zero signal in 90-row sample |
| `social_support` | numeric | 1–5 | +0.019 | 0.044 | No | Yes | **Keep with caveat** | Non-leaky; weak signal in 90-row sample |
| `year_of_study` | numeric | 1–5 | +0.064 | 0.000 | No | Yes | **Keep with caveat** | Non-leaky; near-zero signal in 90-row sample |
| `field_of_study` | categorical | 4 observed | N/A | N/A | No | Yes | **Keep with caveat** | Non-leaky; small cell counts (3–13 per cell) |
| `gender` | categorical | 3 observed | N/A | N/A | No | Yes | **Keep with caveat** | Non-leaky; monitor fairness, small sample |

### 2.5 Representativeness & Limitations
- **Severe signal and sample-size limitation:** With only 90 rows (18 in test, 19 `Moderate` total) and near-zero correlation/MI (`|r| <= 0.136`, `MI <= 0.100`) between lifestyle features and the CBI-derived label, the 13 non-CBI features do not reliably separate burnout classes.
- **Observed value spread:** Continuous features span nearly their entire theoretical bounds uniformly (e.g., `sleep_hours` 0.1–15.5, `study_hours` 0.3–17.9), consistent with noisy or simulated survey responses.
- **What independent data is needed:** At least 300–500+ genuine, diverse student responses with verified CBI item wording, institutional ethics/IRB review where required, and longitudinal/multi-campus sampling.
