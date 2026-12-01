"""
conftest.py
-----------
Shared pytest fixtures for the whole test suite.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

from src.config import (
    STRESS_FEATURES, STRESS_FEATURE_RANGES, STRESS_CLASSES,
    BURNOUT_NUMERIC_FEATURES, BURNOUT_CATEGORICAL_FEATURES,
    BURNOUT_CLASSES, RANDOM_STATE,
)

np.random.seed(RANDOM_STATE)


@pytest.fixture
def stress_df_small():
    """
    Tiny synthetic stress DataFrame — 60 rows, correct dtypes, balanced classes.
    Used for unit tests so we don't need the real CSV.
    """
    n = 60
    rng = np.random.default_rng(RANDOM_STATE)
    data = {}
    for feat in STRESS_FEATURES:
        lo, hi = STRESS_FEATURE_RANGES[feat]
        data[feat] = rng.integers(lo, hi + 1, size=n)
    # Balanced target
    data["stress_level"] = np.tile([0, 1, 2], n // 3 + 1)[:n]
    return pd.DataFrame(data)


@pytest.fixture
def burnout_df_small():
    """
    Tiny synthetic burnout DataFrame — 60 rows, balanced labels.
    Includes CBI items (pre-label derivation) and all feature columns.
    """
    from src.config import BURNOUT_ITEM_COLS, BURNOUT_FEATURE_RANGES, SELF_RATED_STRESS_COL

    n = 60
    rng = np.random.default_rng(RANDOM_STATE)
    data = {}

    # Numeric features
    for feat in BURNOUT_NUMERIC_FEATURES:
        lo, hi = BURNOUT_FEATURE_RANGES[feat]
        data[feat] = rng.uniform(lo, hi, size=n)

    # Categorical features
    data["field_of_study"] = np.random.choice(
        ["Engineering / Technology", "Science", "Arts / Humanities"], n
    )
    data["gender"] = np.random.choice(["Male", "Female", "Prefer not to say"], n)

    # CBI items: explicitly allocate 20 Low (score 25), 20 Moderate (score 50), 20 High (score 100)
    scores = np.repeat([25, 50, 100], n // 3)
    for col in BURNOUT_ITEM_COLS:
        data[col] = scores

    # Self-rated stress
    data[SELF_RATED_STRESS_COL] = np.random.choice([0, 1, 2], n)

    return pd.DataFrame(data)


@pytest.fixture
def stress_pipeline_fitted(stress_df_small):
    """A fitted stress Pipeline (Logistic Regression) for unit tests."""
    from src.preprocessing import prepare_stress_data, build_pipeline
    from sklearn.linear_model import LogisticRegression

    X_train, _, y_train, _ = prepare_stress_data(stress_df_small)
    clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    pipeline = build_pipeline(clf, "stress")
    pipeline.fit(X_train, y_train)
    return pipeline, X_train, y_train


@pytest.fixture
def burnout_pipeline_fitted(burnout_df_small):
    """A fitted burnout Pipeline (Logistic Regression) for unit tests."""
    from src.preprocessing import prepare_burnout_data, build_pipeline
    from sklearn.linear_model import LogisticRegression

    X_train, _, y_train, _ = prepare_burnout_data(burnout_df_small)
    clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    pipeline = build_pipeline(clf, "burnout")
    pipeline.fit(X_train, y_train)
    return pipeline, X_train, y_train
