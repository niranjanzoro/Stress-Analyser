"""
test_models.py
--------------
Tests that trained pipelines produce valid outputs.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

from src.config import STRESS_CLASSES, BURNOUT_CLASSES, RANDOM_STATE


class TestStressModelOutputs:

    def test_predict_returns_valid_labels(self, stress_pipeline_fitted, stress_df_small):
        """predict() should only return known class labels."""
        pipeline, X_tr, y_tr = stress_pipeline_fitted
        from src.preprocessing import prepare_stress_data
        _, X_te, _, _ = prepare_stress_data(stress_df_small)
        preds = pipeline.predict(X_te)
        for p in preds:
            assert p in STRESS_CLASSES, f"Unknown label: {p}"

    def test_predict_proba_sums_to_one(self, stress_pipeline_fitted, stress_df_small):
        """Probabilities must sum to ~1 for each row."""
        pipeline, X_tr, _ = stress_pipeline_fitted
        probs = pipeline.predict_proba(X_tr)
        row_sums = probs.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6,
                                    err_msg="Probabilities do not sum to 1")

    def test_predict_proba_shape(self, stress_pipeline_fitted, stress_df_small):
        """predict_proba should return (n_samples, n_classes)."""
        pipeline, X_tr, _ = stress_pipeline_fitted
        probs = pipeline.predict_proba(X_tr)
        assert probs.shape == (len(X_tr), len(STRESS_CLASSES))

    def test_predict_proba_non_negative(self, stress_pipeline_fitted, stress_df_small):
        """All probabilities must be >= 0."""
        pipeline, X_tr, _ = stress_pipeline_fitted
        probs = pipeline.predict_proba(X_tr)
        assert (probs >= 0).all(), "Negative probabilities found"

    def test_predict_does_not_crash_on_valid_input(self, stress_pipeline_fitted,
                                                    stress_df_small):
        """A single valid input row should not raise any exception."""
        pipeline, X_tr, _ = stress_pipeline_fitted
        single_row = X_tr.iloc[[0]]
        result = pipeline.predict(single_row)
        assert len(result) == 1

    def test_pipeline_classes_attribute(self, stress_pipeline_fitted):
        """pipeline.classes_ should list all three stress classes."""
        pipeline, _, _ = stress_pipeline_fitted
        assert set(pipeline.classes_) == set(STRESS_CLASSES)


class TestBurnoutModelOutputs:

    def test_predict_returns_valid_labels(self, burnout_pipeline_fitted, burnout_df_small):
        """predict() should only return known burnout labels."""
        pipeline, _, _ = burnout_pipeline_fitted
        from src.preprocessing import prepare_burnout_data
        _, X_te, _, _ = prepare_burnout_data(burnout_df_small)
        preds = pipeline.predict(X_te)
        for p in preds:
            assert p in BURNOUT_CLASSES, f"Unknown burnout label: {p}"

    def test_predict_proba_sums_to_one(self, burnout_pipeline_fitted):
        """Burnout probabilities must sum to ~1."""
        pipeline, X_tr, _ = burnout_pipeline_fitted
        probs = pipeline.predict_proba(X_tr)
        row_sums = probs.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)

    def test_predict_proba_shape(self, burnout_pipeline_fitted):
        """predict_proba should return (n_samples, 3)."""
        pipeline, X_tr, _ = burnout_pipeline_fitted
        probs = pipeline.predict_proba(X_tr)
        assert probs.shape[1] == len(BURNOUT_CLASSES)

    def test_predict_does_not_crash_on_valid_input(self, burnout_pipeline_fitted):
        """A single valid burnout row should not raise."""
        pipeline, X_tr, _ = burnout_pipeline_fitted
        single_row = X_tr.iloc[[0]]
        result = pipeline.predict(single_row)
        assert len(result) == 1
