"""
preprocessing.py
----------------
Builds scikit-learn Pipelines for both the stress and burnout models.

Design decisions (explained simply):
- We put the preprocessor INSIDE a Pipeline so that the scaler is fit only
  on training data and the same fitted object is used at test time and in the
  app. This prevents data leakage from the test set.
- We use SimpleImputer(strategy='median') for numeric columns because the
  median is robust to outliers (a single extreme value won't shift it).
- For the burnout model we also one-hot-encode two categorical columns
  (field_of_study, gender) because algorithms like LogReg and SVM need
  numbers, not strings.
- StandardScaler normalises features to zero mean / unit variance, which
  matters for distance-based models (KNN, SVM) and LogReg. Tree-based
  models (DT, RF) don't need it, but it doesn't hurt them either, so we
  use one unified pipeline per model type.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib

import sys
from .config import (
    STRESS_FEATURES, STRESS_TARGET, STRESS_LABEL_MAP, STRESS_CLASSES,
    BURNOUT_FEATURES, BURNOUT_NUMERIC_FEATURES, BURNOUT_CATEGORICAL_FEATURES,
    BURNOUT_TARGET, BURNOUT_CLASSES, BURNOUT_ITEM_COLS, SELF_RATED_STRESS_COL,
    BURNOUT_CUTOFF_LOW, BURNOUT_CUTOFF_MODERATE,
    RANDOM_STATE, TEST_SIZE,
    DATA_PROCESSED,
)


# ─────────────────────────────────────────────────────────────────────────────
# Label derivation (burnout only)
# ─────────────────────────────────────────────────────────────────────────────

def derive_burnout_label(df: pd.DataFrame) -> pd.Series:
    """
    Compute CBI composite score and map to Low / Moderate / High.

    The composite score is the mean of two 6-item subscale means:
      - Personal exhaustion  (q15-q20)
      - Study-related burnout (q21-q26)

    Cut-offs (Kristensen et al., 2005 -- verify from published source):
      < 50  -> Low
      50-74 -> Moderate
      ≥ 75  -> High

    Parameters
    ----------
    df : pd.DataFrame
        Must contain all 12 columns listed in BURNOUT_ITEM_COLS.

    Returns
    -------
    pd.Series of str  ('Low', 'Moderate', 'High')
    """
    personal_items = ["q15_tired", "q16_phys_exhausted", "q17_emot_exhausted",
                      "q18_cant_take_it", "q19_worn_out", "q20_weak_ill"]
    study_items    = ["q21_drain_energy", "q22_wear_out", "q23_exhausted_morning",
                      "q24_every_task_straining", "q25_burnt_out", "q26_frustrated"]

    # Raise if any CBI column is missing from the dataframe
    missing = [c for c in personal_items + study_items if c not in df.columns]
    if missing:
        raise ValueError(f"Missing CBI columns: {missing}")

    personal_score = df[personal_items].mean(axis=1)
    study_score    = df[study_items].mean(axis=1)
    composite      = (personal_score + study_score) / 2

    def _label(score: float) -> str:
        if score < BURNOUT_CUTOFF_LOW:
            return "Low"
        elif score < BURNOUT_CUTOFF_MODERATE:
            return "Moderate"
        else:
            return "High"

    return composite.apply(_label)



def check_class_sufficiency(y_train: pd.Series, y_test: pd.Series, target_name: str, min_count: int = 5) -> None:
    """
    Class sufficiency check before training.
    Enforces that:
    1. Every target class present in train is present in test.
    2. Smallest class in training split has at least min_count (default 5) observations
       for safe 5-fold stratified cross-validation.
    """
    train_counts = y_train.value_counts()
    test_counts = y_test.value_counts()

    missing_in_test = set(train_counts.index) - set(test_counts.index)
    if missing_in_test:
        raise ValueError(f"[{target_name}] Test split is missing classes present in train: {missing_in_test}")

    min_class_count = int(train_counts.min())
    min_class_name = str(train_counts.idxmin())
    if min_class_count < min_count:
        raise ValueError(
            f"[{target_name}] CLASS SUFFICIENCY VIOLATION: Smallest class '{min_class_name}' "
            f"has only {min_class_count} samples in the training split (minimum required: {min_count}). "
            f"Cannot safely perform 5-fold stratified cross-validation without severe instability."
        )
    if min_class_count < 10:
        print(f"[!] Warning: Smallest class '{min_class_name}' has only {min_class_count} samples in train split. Metrics may be unstable.")


# ─────────────────────────────────────────────────────────────────────────────
# Stress dataset: clean & split
# ─────────────────────────────────────────────────────────────────────────────

def prepare_stress_data(df: pd.DataFrame):
    """
    Clean the Kaggle stress dataset and return stratified train/test splits.

    Steps:
    1. Map numeric stress_level -> string label (Low / Medium / High).
    2. Keep only the 20 documented feature columns.
    3. Stratified 80/20 split.

    Parameters
    ----------
    df : pd.DataFrame
        Raw Kaggle dataset.

    Returns
    -------
    X_train, X_test, y_train, y_test : pd.DataFrames / pd.Series
    """
    # Validate columns
    missing_features = [c for c in STRESS_FEATURES if c not in df.columns]
    if missing_features:
        raise ValueError(
            f"Stress dataset is missing expected columns: {missing_features}\n"
            "Update STRESS_FEATURES in config.py to match your actual CSV."
        )
    if STRESS_TARGET not in df.columns:
        raise ValueError(
            f"Target column '{STRESS_TARGET}' not found.\n"
            "Update STRESS_TARGET in config.py."
        )

    df = df.copy()

    # Remove exact duplicates
    n_before = len(df)
    df = df.drop_duplicates()
    n_dropped = n_before - len(df)
    if n_dropped:
        print(f"[preprocessing] Dropped {n_dropped} duplicate rows.")

    # Map 0/1/2 -> Low/Medium/High (handles both numeric and string labels)
    if df[STRESS_TARGET].dtype in [int, float, "int64", "float64"]:
        df[STRESS_TARGET] = df[STRESS_TARGET].map(STRESS_LABEL_MAP)

    X = df[STRESS_FEATURES]
    y = df[STRESS_TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    check_class_sufficiency(y_train, y_test, target_name="Stress", min_count=5)
    print(f"[preprocessing] Stress - train: {len(X_train)}, test: {len(X_test)}")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────────────────────────────────────
# Burnout dataset: clean & split
# ─────────────────────────────────────────────────────────────────────────────

def prepare_burnout_data(df: pd.DataFrame):
    """
    Clean the burnout survey CSV and return stratified train/test splits.

    Steps:
    1. Derive burnout_label from CBI items, then drop the CBI items and
       self_rated_stress (leakage rule).
    2. Keep only BURNOUT_FEATURES.
    3. Stratified 80/20 split.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned Google Form export (see survey/data_cleaning_checklist.md).

    Returns
    -------
    X_train, X_test, y_train, y_test : pd.DataFrames / pd.Series
    """
    df = df.copy()

    # Derive label before dropping CBI items
    if BURNOUT_TARGET not in df.columns:
        print("[preprocessing] Deriving burnout_label from CBI items ...")
        df[BURNOUT_TARGET] = derive_burnout_label(df)

    # Drop CBI items and self-rated stress (leakage / not features)
    cols_to_drop = [c for c in BURNOUT_ITEM_COLS + [SELF_RATED_STRESS_COL]
                    if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        print(f"[preprocessing] Dropped leaky/non-feature columns: {cols_to_drop}")

    # Validate features
    missing = [c for c in BURNOUT_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(
            f"Burnout dataset missing columns: {missing}\n"
            "Check that your survey CSV matches the column names in config.py."
        )

    # Drop duplicates
    n_before = len(df)
    df = df.drop_duplicates()
    if n_before - len(df):
        print(f"[preprocessing] Dropped {n_before - len(df)} duplicate rows.")

    X = df[BURNOUT_FEATURES]
    y = df[BURNOUT_TARGET]

    # Warn if sample is small
    if len(df) < 200:
        print(
            f"[!]  SMALL SAMPLE WARNING: only {len(df)} usable responses.\n"
            "   The burnout model is EXPLORATORY. Report CV mean +/- std,\n"
            "   not absolute numbers. State this limitation in all outputs."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    check_class_sufficiency(y_train, y_test, target_name="Burnout", min_count=5)
    print(f"[preprocessing] Burnout - train: {len(X_train)}, test: {len(X_test)}")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline builders
# ─────────────────────────────────────────────────────────────────────────────

def build_stress_preprocessor() -> ColumnTransformer:
    """
    Preprocessor for the stress model.

    All 20 stress features are numeric, so we only need:
      - SimpleImputer(median)  -> fills any missing values robustly
      - StandardScaler         -> normalises to mean=0, std=1

    Why not OneHotEncoder? There are no categorical columns in this dataset.
    """
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    return ColumnTransformer(
        transformers=[("numeric", numeric_pipe, STRESS_FEATURES)],
        remainder="drop",
    )


def build_burnout_preprocessor() -> ColumnTransformer:
    """
    Preprocessor for the burnout model.

    Two branches:
      Numeric  -> SimpleImputer(median) -> StandardScaler
      Categorical -> SimpleImputer(most_frequent) -> OneHotEncoder

    Why OneHotEncoder? Algorithms like LogReg and SVM interpret numbers
    ordinally. Converting "Engineering" to 0 and "Arts" to 1 would imply
    Arts > Engineering, which is meaningless. One-hot encoding creates a
    separate 0/1 column for each category, removing that false ordering.
    """
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("numeric",     numeric_pipe,     BURNOUT_NUMERIC_FEATURES),
            ("categorical", categorical_pipe, BURNOUT_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_pipeline(classifier, model_type: str) -> Pipeline:
    """
    Wrap a preprocessor + classifier into one sklearn Pipeline.

    Parameters
    ----------
    classifier : sklearn estimator
    model_type : 'stress' or 'burnout'

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    if model_type == "stress":
        preprocessor = build_stress_preprocessor()
    elif model_type == "burnout":
        preprocessor = build_burnout_preprocessor()
    else:
        raise ValueError(f"model_type must be 'stress' or 'burnout', got '{model_type}'")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   classifier),
    ])


def get_feature_names_out(pipeline: Pipeline, model_type: str) -> list[str]:
    """
    Return the feature names after preprocessing (needed for SHAP labels).

    For the stress model this is just STRESS_FEATURES (no encoding).
    For the burnout model it includes the one-hot-encoded columns.

    Call this AFTER fitting the pipeline on training data.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    if model_type == "stress":
        return list(STRESS_FEATURES)
    else:
        num_names = list(BURNOUT_NUMERIC_FEATURES)
        ohe = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
        cat_names = list(ohe.get_feature_names_out(BURNOUT_CATEGORICAL_FEATURES))
        return num_names + cat_names
