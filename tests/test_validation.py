"""
test_validation.py
------------------
Tests for input validation rules and rejection of invalid values.
"""

import sys
from pathlib import Path
import pytest
from src.validation import validate_stress_inputs, validate_burnout_inputs
from src.config import STRESS_FEATURES, STRESS_FEATURE_RANGES, BURNOUT_NUMERIC_FEATURES


def test_valid_stress_inputs_accepted():
    valid = {feat: float(STRESS_FEATURE_RANGES[feat][0]) for feat in STRESS_FEATURES}
    is_valid, errors = validate_stress_inputs(valid)
    assert is_valid is True
    assert len(errors) == 0


def test_stress_missing_input_rejected():
    inputs = {feat: 2.0 for feat in STRESS_FEATURES}
    del inputs["sleep_quality"]
    is_valid, errors = validate_stress_inputs(inputs)
    assert is_valid is False
    assert any("sleep_quality" in e for e in errors)


def test_stress_out_of_bounds_rejected():
    inputs = {feat: float(STRESS_FEATURE_RANGES[feat][0]) for feat in STRESS_FEATURES}
    # sleep_quality valid range is 0 to 5
    inputs["sleep_quality"] = 999.0
    is_valid, errors = validate_stress_inputs(inputs)
    assert is_valid is False
    assert any("out of valid range" in e for e in errors)


def test_burnout_invalid_category_rejected():
    inputs = {feat: 5.0 for feat in BURNOUT_NUMERIC_FEATURES}
    inputs["field_of_study"] = "NonExistentDegree"
    inputs["gender"] = "Male"
    is_valid, errors = validate_burnout_inputs(inputs)
    assert is_valid is False
    assert any("field_of_study" in e for e in errors)
