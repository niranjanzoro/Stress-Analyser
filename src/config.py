"""
config.py
---------
Single source of truth for ALL paths, column names, feature lists,
hyperparameter grids and constants.

If the Kaggle CSV has different column names, update STRESS_FEATURES and
STRESS_FEATURE_RANGES here -- nothing else needs changing.
"""

from pathlib import Path

# ── Directory layout ─────────────────────────────────────────────────────────
ROOT              = Path(__file__).resolve().parent.parent
DATA_RAW          = ROOT / "data" / "raw"
DATA_PROCESSED    = ROOT / "data" / "processed"
MODELS_DIR        = ROOT / "models"
MODELS_STRESS_DIR  = MODELS_DIR / "stress"
MODELS_BURNOUT_DIR = MODELS_DIR / "burnout"
MODELS_CANDIDATES_DIR = MODELS_DIR / "candidates"
MODELS_ARCHIVE_DIR    = MODELS_DIR / "archive"
REPORTS_DIR       = ROOT / "reports"
FIGURES_DIR       = REPORTS_DIR / "figures"
RESULTS_DIR       = REPORTS_DIR / "results"
SURVEY_DIR        = ROOT / "survey"

def ensure_directories() -> None:
    """Create writable data, model, and report directories on demand."""
    for _d in (
        DATA_RAW,
        DATA_PROCESSED,
        MODELS_DIR,
        MODELS_STRESS_DIR,
        MODELS_BURNOUT_DIR,
        MODELS_CANDIDATES_DIR,
        MODELS_ARCHIVE_DIR,
        FIGURES_DIR,
        RESULTS_DIR,
    ):
        _d.mkdir(parents=True, exist_ok=True)

# ── Stress model  (Kaggle: rxnach/student-stress-factors) ────────────────────
STRESS_CSV          = DATA_RAW / "StressLevelDataset.csv"
STRESS_TARGET       = "stress_level"
STRESS_LABEL_MAP    = {0: "Low", 1: "Medium", 2: "High"}
STRESS_CLASSES      = ["Low", "Medium", "High"]

# All 20 features are numeric integers -- no categorical columns.
# Source: dataset card at
#   https://www.kaggle.com/datasets/rxnach/student-stress-factors-a-comprehensive-analysis
STRESS_FEATURES = [
    # Psychological
    "anxiety_level", "self_esteem", "mental_health_history", "depression",
    # Physiological
    "headache", "blood_pressure", "sleep_quality", "breathing_problem",
    # Environmental
    "noise_level", "living_conditions", "safety", "basic_needs",
    # Academic
    "academic_performance", "study_load", "teacher_student_relationship",
    "future_career_concerns",
    # Social
    "social_support", "peer_pressure", "extracurricular_activities", "bullying",
]

# Valid ranges for Streamlit input widgets and validation
# Format: (min_value, max_value)
STRESS_FEATURE_RANGES = {
    "anxiety_level":               (0,  21),
    "self_esteem":                 (0,  30),
    "mental_health_history":       (0,   1),
    "depression":                  (0,  27),
    "headache":                    (0,   5),
    "blood_pressure":              (1,   3),
    "sleep_quality":               (0,   5),
    "breathing_problem":           (0,   5),
    "noise_level":                 (0,   5),
    "living_conditions":           (0,   5),
    "safety":                      (0,   5),
    "basic_needs":                 (0,   5),
    "academic_performance":        (0,   5),
    "study_load":                  (0,   5),
    "teacher_student_relationship":(0,   5),
    "future_career_concerns":      (0,   5),
    "social_support":              (0,   3),
    "peer_pressure":               (0,   5),
    "extracurricular_activities":  (0,   5),
    "bullying":                    (0,   5),
}

# Human-readable labels for Streamlit sliders
STRESS_FEATURE_LABELS = {
    "anxiety_level":               "Anxiety Level (0-21)",
    "self_esteem":                 "Self Esteem (0-30)",
    "mental_health_history":       "Mental Health History (0=No, 1=Yes)",
    "depression":                  "Depression Score (0-27)",
    "headache":                    "Headache Frequency (0-5)",
    "blood_pressure":              "Blood Pressure Level (1-3)",
    "sleep_quality":               "Sleep Quality (0-5)",
    "breathing_problem":           "Breathing Problem (0-5)",
    "noise_level":                 "Noise Level (0-5)",
    "living_conditions":           "Living Conditions (0-5)",
    "safety":                      "Safety (0-5)",
    "basic_needs":                 "Basic Needs Met (0-5)",
    "academic_performance":        "Academic Performance (0-5)",
    "study_load":                  "Study Load (0-5)",
    "teacher_student_relationship":"Teacher-Student Relationship (0-5)",
    "future_career_concerns":      "Future Career Concerns (0-5)",
    "social_support":              "Social Support (0-3)",
    "peer_pressure":               "Peer Pressure (0-5)",
    "extracurricular_activities":  "Extracurricular Activities (0-5)",
    "bullying":                    "Bullying (0-5)",
}

# ── Burnout model  (Google Form survey) ──────────────────────────────────────
BURNOUT_CSV    = DATA_RAW / "burnout_survey.csv"
BURNOUT_TARGET = "burnout_label"
BURNOUT_CLASSES = ["Low", "Moderate", "High"]

# CBI items -- used ONLY to derive the label; NEVER model features (leakage rule)
BURNOUT_ITEM_COLS = [
    "q15_tired", "q16_phys_exhausted", "q17_emot_exhausted",
    "q18_cant_take_it", "q19_worn_out", "q20_weak_ill",
    "q21_drain_energy", "q22_wear_out", "q23_exhausted_morning",
    "q24_every_task_straining", "q25_burnt_out", "q26_frustrated",
]

# Self-rated stress -- NOT a model feature; only for correlation analysis
SELF_RATED_STRESS_COL = "self_rated_stress"

BURNOUT_NUMERIC_FEATURES = [
    "age", "sleep_hours", "study_hours", "screen_time_hrs",
    "attendance_pct", "physical_activity_days", "caffeine_per_day",
    "academic_workload", "exam_pressure", "social_support",
    "year_of_study",
]

BURNOUT_CATEGORICAL_FEATURES = ["field_of_study", "gender"]

BURNOUT_FEATURES = BURNOUT_NUMERIC_FEATURES + BURNOUT_CATEGORICAL_FEATURES

BURNOUT_FEATURE_RANGES = {
    "age":                   (17, 35),
    "sleep_hours":           (0,  16),
    "study_hours":           (0,  18),
    "screen_time_hrs":       (0,  18),
    "attendance_pct":        (0,  100),
    "physical_activity_days":(0,   7),
    "caffeine_per_day":      (0,  15),
    "academic_workload":     (1,   5),
    "exam_pressure":         (1,   5),
    "social_support":        (1,   5),
    "year_of_study":         (1,   5),
}

BURNOUT_FEATURE_LABELS = {
    "age":                   "Age (years)",
    "sleep_hours":           "Sleep Hours per Night",
    "study_hours":           "Study Hours per Day",
    "screen_time_hrs":       "Non-study Screen Time (hrs/day)",
    "attendance_pct":        "Class Attendance (%)",
    "physical_activity_days":"Physical Activity (days/week)",
    "caffeine_per_day":      "Caffeinated Drinks per Day",
    "academic_workload":     "Academic Workload (1=Very Low … 5=Very High)",
    "exam_pressure":         "Exam Pressure (1=Very Low … 5=Very High)",
    "social_support":        "Social Support (1=Very Poor … 5=Very Good)",
    "year_of_study":         "Year of Study (1-5)",
    "field_of_study":        "Field of Study",
    "gender":                "Gender",
}

FIELD_OF_STUDY_OPTIONS = [
    "Engineering / Technology", "Science", "Commerce / Business",
    "Arts / Humanities", "Medicine / Health Sciences", "Other",
]
GENDER_OPTIONS = ["Male", "Female", "Non-binary / Third gender", "Prefer not to say"]

# ── CBI scoring cut-offs ─────────────────────────────────────────────────────
# Source: Kristensen et al. (2005) -- verify from paper before reporting
BURNOUT_CUTOFF_LOW      = 50   # composite < 50  -> Low
BURNOUT_CUTOFF_MODERATE = 75   # 50 ≤ composite < 75 -> Moderate
                               # composite ≥ 75  -> High

# ── Reproducibility ──────────────────────────────────────────────────────────
RANDOM_STATE = 42
CV_FOLDS     = 5
TEST_SIZE    = 0.20
N_REPEATS    = 5   # for RepeatedStratifiedKFold (burnout model, small data)

# ── Hyperparameter grids (light -- fast for a college project) ────────────────
# Keys must match sklearn class names exactly.
# "classifier__" prefix is required because models sit inside a Pipeline.
PARAM_GRIDS = {
    "LogisticRegression": {
        "classifier__C":        [0.01, 0.1, 1, 10],
        "classifier__solver":   ["lbfgs"],
        "classifier__max_iter": [1000],
    },
    "DecisionTreeClassifier": {
        "classifier__max_depth":        [3, 5, 7, 10, None],
        "classifier__min_samples_split": [2, 5, 10],
    },
    "RandomForestClassifier": {
        "classifier__n_estimators":      [100, 200],
        "classifier__max_depth":         [5, 10, None],
        "classifier__min_samples_split": [2, 5],
    },
    "KNeighborsClassifier": {
        "classifier__n_neighbors": [3, 5, 7, 11, 15],
        "classifier__weights":     ["uniform", "distance"],
    },
    "SVC": {
        "classifier__C":      [0.1, 1, 10],
        "classifier__kernel": ["rbf", "linear"],
        "classifier__gamma":  ["scale", "auto"],
    },
}

# Models that accept class_weight='balanced'
SUPPORTS_CLASS_WEIGHT = {
    "LogisticRegression", "DecisionTreeClassifier",
    "RandomForestClassifier", "SVC",
}

# ── SHAP settings ─────────────────────────────────────────────────────────────
SHAP_BACKGROUND_SAMPLES = 100   # rows sampled for KernelExplainer background
SHAP_TOP_N_FEATURES     = 10    # features to show in summary plot

# ── Saved artefact paths ──────────────────────────────────────────────────────
STRESS_PIPELINE_PATH       = MODELS_STRESS_DIR / "pipeline.joblib"
BURNOUT_PIPELINE_PATH      = MODELS_BURNOUT_DIR / "pipeline.joblib"
STRESS_META_PATH           = MODELS_STRESS_DIR / "metadata.json"
BURNOUT_META_PATH          = MODELS_BURNOUT_DIR / "metadata.json"
STRESS_THRESHOLDS_PATH     = MODELS_STRESS_DIR / "thresholds.joblib"
BURNOUT_THRESHOLDS_PATH    = MODELS_BURNOUT_DIR / "thresholds.joblib"
STRESS_FEATURE_NAMES_PATH  = MODELS_STRESS_DIR / "feature_names.joblib"
BURNOUT_FEATURE_NAMES_PATH = MODELS_BURNOUT_DIR / "feature_names.joblib"

STRESS_THRESHOLDS_SHA256       = "aecf1fecbb82f6be91c6ab612dfdcd16eadb1c88513f59d1ef36f63d6cb07968"
STRESS_FEATURE_NAMES_SHA256    = "b435964bd744627c749176cf4a83d94166ae88564ea310895e1322e8c6a99833"
BURNOUT_THRESHOLDS_SHA256      = "25cb42eafd74efc2238f8940807df9940bf759f887adbe3eb2ba4a8286bf6bed"
BURNOUT_FEATURE_NAMES_SHA256   = "0e746401db025a38e1c8efe09454f2a4ad621f74dc9b92c0abfcec108c129f8d"

COMPANION_SHA256 = {
    "stress": {
        "thresholds": STRESS_THRESHOLDS_SHA256,
        "feature_names": STRESS_FEATURE_NAMES_SHA256,
    },
    "burnout": {
        "thresholds": BURNOUT_THRESHOLDS_SHA256,
        "feature_names": BURNOUT_FEATURE_NAMES_SHA256,
    },
}
