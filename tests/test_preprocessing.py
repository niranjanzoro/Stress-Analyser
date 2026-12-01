"""
test_preprocessing.py
---------------------
Tests that the preprocessing pipeline handles edge cases correctly.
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
from src.preprocessing import (
    prepare_stress_data, prepare_burnout_data,
    build_stress_preprocessor, build_burnout_preprocessor,
    build_pipeline, derive_burnout_label, check_class_sufficiency,
)


class TestStressPreprocessing:

    def test_prepare_returns_correct_shapes(self, stress_df_small):
        """Train/test split should give 80% / 20% of original rows."""
        n = len(stress_df_small)
        X_tr, X_te, y_tr, y_te = prepare_stress_data(stress_df_small)
        assert len(X_tr) + len(X_te) == n
        assert len(X_tr) > len(X_te)

    def test_prepare_only_keeps_feature_columns(self, stress_df_small):
        """X_train should contain only the 20 feature columns."""
        X_tr, _, _, _ = prepare_stress_data(stress_df_small)
        assert set(X_tr.columns) == set(STRESS_FEATURES)

    def test_prepare_maps_labels_to_strings(self, stress_df_small):
        """y_train should contain string labels, not integers."""
        _, _, y_tr, _ = prepare_stress_data(stress_df_small)
        assert set(y_tr.unique()).issubset(set(STRESS_CLASSES))

    def test_preprocessor_handles_missing_values(self, stress_df_small):
        """Imputer should fill NaNs without raising an error."""
        X_tr, _, _, _ = prepare_stress_data(stress_df_small)
        # Introduce missing values
        X_tr_missing = X_tr.copy()
        X_tr_missing.iloc[0, 0] = np.nan
        X_tr_missing.iloc[1, 3] = np.nan

        preprocessor = build_stress_preprocessor()
        preprocessor.fit(X_tr)
        result = preprocessor.transform(X_tr_missing)
        assert not np.isnan(result).any(), "Preprocessor left NaNs in output"

    def test_pipeline_transform_output_shape(self, stress_df_small):
        """Pipeline output should have same row count as input."""
        from sklearn.linear_model import LogisticRegression
        X_tr, X_te, y_tr, _ = prepare_stress_data(stress_df_small)
        pipeline = build_pipeline(LogisticRegression(max_iter=500), "stress")
        pipeline.fit(X_tr, y_tr)
        result = pipeline.predict(X_te)
        assert len(result) == len(X_te)

    def test_missing_target_column_raises(self, stress_df_small):
        """Should raise ValueError if target column is missing."""
        df = stress_df_small.drop(columns=["stress_level"])
        with pytest.raises(ValueError, match="stress_level"):
            prepare_stress_data(df)

    def test_missing_feature_column_raises(self, stress_df_small):
        """Should raise ValueError if a feature column is missing."""
        df = stress_df_small.drop(columns=["anxiety_level"])
        with pytest.raises(ValueError, match="anxiety_level"):
            prepare_stress_data(df)


class TestBurnoutPreprocessing:

    def test_derive_burnout_label_low(self):
        """Composite < 50 → Low."""
        from src.config import BURNOUT_ITEM_COLS
        data = {col: [25] for col in BURNOUT_ITEM_COLS}
        df = pd.DataFrame(data)
        labels = derive_burnout_label(df)
        assert labels.iloc[0] == "Low"

    def test_derive_burnout_label_moderate(self):
        """Composite 50–74 → Moderate."""
        from src.config import BURNOUT_ITEM_COLS
        data = {col: [50] for col in BURNOUT_ITEM_COLS}
        df = pd.DataFrame(data)
        labels = derive_burnout_label(df)
        assert labels.iloc[0] == "Moderate"

    def test_derive_burnout_label_high(self):
        """Composite ≥ 75 → High."""
        from src.config import BURNOUT_ITEM_COLS
        data = {col: [100] for col in BURNOUT_ITEM_COLS}
        df = pd.DataFrame(data)
        labels = derive_burnout_label(df)
        assert labels.iloc[0] == "High"

    def test_missing_cbi_columns_raises(self):
        """Should raise ValueError if CBI items are missing."""
        df = pd.DataFrame({"unrelated_col": [1, 2]})
        with pytest.raises(ValueError, match="Missing CBI columns"):
            derive_burnout_label(df)

    def test_prepare_drops_leaky_columns(self, burnout_df_small):
        """CBI item columns should NOT appear in X_train after preparation."""
        from src.config import BURNOUT_ITEM_COLS
        X_tr, _, _, _ = prepare_burnout_data(burnout_df_small)
        for col in BURNOUT_ITEM_COLS:
            assert col not in X_tr.columns, f"Leaky column {col} not dropped!"

    def test_prepare_labels_are_valid(self, burnout_df_small):
        """y_train should only contain valid burnout labels."""
        _, _, y_tr, _ = prepare_burnout_data(burnout_df_small)
        assert set(y_tr.unique()).issubset(set(BURNOUT_CLASSES))

    def test_burnout_pipeline_handles_unseen_categories(self, burnout_df_small):
        """OneHotEncoder with handle_unknown='ignore' should not crash."""
        from sklearn.linear_model import LogisticRegression
        X_tr, _, y_tr, _ = prepare_burnout_data(burnout_df_small)
        pipeline = build_pipeline(LogisticRegression(max_iter=500), "burnout")
        pipeline.fit(X_tr, y_tr)

        # Create a row with an unseen category
        unseen = X_tr.iloc[[0]].copy()
        unseen["field_of_study"] = "Unknown Field"
        result = pipeline.predict(unseen)
        assert result[0] in BURNOUT_CLASSES


class TestClassSufficiency:

    def test_class_sufficiency_passes_when_valid(self):
        y_tr = pd.Series(["Low"] * 20 + ["Moderate"] * 15 + ["High"] * 10)
        y_te = pd.Series(["Low"] * 5 + ["Moderate"] * 4 + ["High"] * 3)
        # Should not raise
        check_class_sufficiency(y_tr, y_te, target_name="TestTarget", min_count=5)

    def test_class_sufficiency_fails_when_below_min_count(self):
        # High only has 4 instances (less than required 5)
        y_tr = pd.Series(["Low"] * 20 + ["Moderate"] * 15 + ["High"] * 4)
        y_te = pd.Series(["Low"] * 5 + ["Moderate"] * 4 + ["High"] * 2)
        with pytest.raises(ValueError, match="CLASS SUFFICIENCY VIOLATION"):
            check_class_sufficiency(y_tr, y_te, target_name="TestTarget", min_count=5)

    def test_class_sufficiency_fails_when_class_missing_in_test(self):
        y_tr = pd.Series(["Low"] * 20 + ["Moderate"] * 15 + ["High"] * 10)
        y_te = pd.Series(["Low"] * 5 + ["Moderate"] * 4)  # High missing in test
        with pytest.raises(ValueError, match="missing classes present in train"):
            check_class_sufficiency(y_tr, y_te, target_name="TestTarget", min_count=5)
