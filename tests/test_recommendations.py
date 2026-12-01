"""
test_recommendations.py
-----------------------
Tests that the recommendation engine works correctly.
"""

import sys
from pathlib import Path
import pytest
from src.recommendations import (
    get_stress_recommendations,
    get_burnout_recommendations,
    _deduplicate,
)


SAMPLE_INPUTS = {
    "sleep_quality":           2,
    "anxiety_level":          18,
    "self_esteem":             10,
    "depression":              20,
    "social_support":           1,
    "study_load":               5,
    "extracurricular_activities": 0,
    "peer_pressure":            5,
    "future_career_concerns":   5,
    "academic_performance":     1,
    "bullying":                 4,
    "noise_level":              5,
    "living_conditions":        1,
    "headache":                 5,
    "breathing_problem":        4,
    # Burnout features
    "sleep_hours":              4.0,
    "study_hours":             14.0,
    "screen_time_hrs":          7.0,
    "attendance_pct":          45.0,
    "physical_activity_days":   0.0,
    "caffeine_per_day":         6.0,
    "academic_workload":        5,
    "exam_pressure":            5,
}

SAMPLE_THRESHOLDS = {
    "sleep_quality":           {"p25": 2.0, "p75": 4.0},
    "anxiety_level":           {"p25": 5.0, "p75": 15.0},
    "social_support":          {"p25": 1.0, "p75": 3.0},
    "study_load":              {"p25": 2.0, "p75": 4.0},
    "sleep_hours":             {"p25": 5.5, "p75": 7.5},
    "study_hours":             {"p25": 4.0, "p75": 10.0},
    "physical_activity_days":  {"p25": 1.0, "p75": 4.0},
    "caffeine_per_day":        {"p25": 1.0, "p75": 4.0},
    "academic_workload":       {"p25": 2.0, "p75": 4.0},
}


class TestStressRecommendations:

    def test_returns_list(self):
        """Should always return a list."""
        result = get_stress_recommendations("Low", SAMPLE_INPUTS, SAMPLE_THRESHOLDS)
        assert isinstance(result, list)

    def test_returns_non_empty(self):
        """Should always return at least one tip."""
        result = get_stress_recommendations("High", SAMPLE_INPUTS, SAMPLE_THRESHOLDS)
        assert len(result) > 0

    def test_high_always_contains_counsellor_tip(self):
        """High stress must include a suggestion to seek support."""
        result = get_stress_recommendations("High", SAMPLE_INPUTS, SAMPLE_THRESHOLDS)
        full_text = " ".join(result).lower()
        assert "counsellor" in full_text or "mentor" in full_text or "support" in full_text

    def test_low_does_not_contain_high_alert(self):
        """Low stress should not trigger the High-risk counsellor message."""
        result = get_stress_recommendations("Low", SAMPLE_INPUTS, {})
        full_text = " ".join(result).lower()
        assert "strongly encourage" not in full_text

    def test_disclaimer_always_present(self):
        """Disclaimer must appear in every response."""
        for level in ("Low", "Medium", "High"):
            result = get_stress_recommendations(level, SAMPLE_INPUTS, SAMPLE_THRESHOLDS)
            full_text = " ".join(result)
            assert "Disclaimer" in full_text or "disclaimer" in full_text.lower()

    def test_no_duplicate_tips(self):
        """Tips should not be repeated."""
        result = get_stress_recommendations("High", SAMPLE_INPUTS, SAMPLE_THRESHOLDS)
        assert len(result) == len(set(result))

    def test_handles_empty_inputs(self):
        """Should not crash with empty input_data dict."""
        result = get_stress_recommendations("Medium", {}, {})
        assert isinstance(result, list)

    def test_handles_shap_features(self):
        """Should work with a list of (feature, shap_value) tuples."""
        shap_feats = [("anxiety_level", 0.8), ("sleep_quality", -0.3)]
        result = get_stress_recommendations("High", SAMPLE_INPUTS,
                                             SAMPLE_THRESHOLDS, shap_feats)
        assert isinstance(result, list)


class TestBurnoutRecommendations:

    def test_returns_list(self):
        result = get_burnout_recommendations("Low", SAMPLE_INPUTS, SAMPLE_THRESHOLDS)
        assert isinstance(result, list)

    def test_high_burnout_mentions_counsellor(self):
        result = get_burnout_recommendations("High", SAMPLE_INPUTS, SAMPLE_THRESHOLDS)
        full_text = " ".join(result).lower()
        assert "counsellor" in full_text or "support" in full_text

    def test_disclaimer_present(self):
        result = get_burnout_recommendations("Moderate", SAMPLE_INPUTS, SAMPLE_THRESHOLDS)
        full_text = " ".join(result)
        assert "Disclaimer" in full_text or "disclaimer" in full_text.lower()

    def test_no_treatment_advice(self):
        """Tips must not use clinical treatment language."""
        for level in SAMPLE_INPUTS:
            result = get_burnout_recommendations("High", SAMPLE_INPUTS, SAMPLE_THRESHOLDS)
            full_text = " ".join(result).lower()
            clinical_words = ["prescribe", "diagnose", "medication", "therapy session"]
            for word in clinical_words:
                assert word not in full_text, f"Clinical term '{word}' found in tips"


class TestDeduplication:

    def test_removes_duplicates(self):
        tips = ["tip A", "tip B", "tip A", "tip C"]
        assert _deduplicate(tips) == ["tip A", "tip B", "tip C"]

    def test_preserves_order(self):
        tips = ["tip B", "tip A", "tip C"]
        assert _deduplicate(tips) == ["tip B", "tip A", "tip C"]

    def test_empty_list(self):
        assert _deduplicate([]) == []
