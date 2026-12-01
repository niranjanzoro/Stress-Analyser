"""
validation.py
-------------
Single source of truth for input validation across training, inference, and the Streamlit app.

Rules:
- Validates numerical bounds from domain constraints and dataset specifications.
- Validates categorical memberships.
- Rejects missing, NaN, Inf, boolean, or out-of-bound values with clear error messages.
- Never silently clips, replaces, or defaults missing user inputs.
"""

import math
from typing import Dict, Any, List, Tuple
from .config import (
    STRESS_FEATURES,
    STRESS_FEATURE_RANGES,
    BURNOUT_NUMERIC_FEATURES,
    BURNOUT_CATEGORICAL_FEATURES,
    BURNOUT_FEATURE_RANGES,
    FIELD_OF_STUDY_OPTIONS,
    GENDER_OPTIONS,
)


def _parse_finite_number(val: Any) -> Tuple[bool, float]:
    """Return (is_valid_finite_number, float_value), rejecting booleans, NaN, and Inf."""
    if isinstance(val, bool):
        return False, 0.0
    try:
        val_num = float(val)
    except (ValueError, TypeError):
        return False, 0.0
    if math.isnan(val_num) or math.isinf(val_num):
        return False, 0.0
    return True, val_num


def validate_stress_inputs(inputs: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validate raw input dictionary for the stress model.

    Returns
    -------
    (is_valid: bool, errors: List[str])
    """
    if not isinstance(inputs, dict):
        return False, ["Input payload must be a JSON object/dictionary."]

    errors = []
    for feat in STRESS_FEATURES:
        if feat not in inputs or inputs[feat] is None:
            errors.append(f"Missing required stress input: '{feat}'")
            continue

        ok, val_num = _parse_finite_number(inputs[feat])
        if not ok:
            errors.append(f"Input '{feat}' must be a finite number, got: {inputs[feat]}")
            continue

        lo, hi = STRESS_FEATURE_RANGES[feat]
        if val_num < lo or val_num > hi:
            errors.append(
                f"Input '{feat}' = {val_num} is out of valid range [{lo}, {hi}]"
            )

    return (len(errors) == 0, errors)


def validate_burnout_inputs(inputs: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validate raw input dictionary for the burnout model.

    Returns
    -------
    (is_valid: bool, errors: List[str])
    """
    if not isinstance(inputs, dict):
        return False, ["Input payload must be a JSON object/dictionary."]

    errors = []
    # Numeric features
    for feat in BURNOUT_NUMERIC_FEATURES:
        if feat not in inputs or inputs[feat] is None:
            errors.append(f"Missing required burnout input: '{feat}'")
            continue

        ok, val_num = _parse_finite_number(inputs[feat])
        if not ok:
            errors.append(f"Input '{feat}' must be a finite number, got: {inputs[feat]}")
            continue

        lo, hi = BURNOUT_FEATURE_RANGES[feat]
        if val_num < lo or val_num > hi:
            errors.append(
                f"Input '{feat}' = {val_num} is out of valid range [{lo}, {hi}]"
            )

    # Categorical features
    if "field_of_study" not in inputs or inputs["field_of_study"] is None:
        errors.append("Missing required input: 'field_of_study'")
    elif inputs["field_of_study"] not in FIELD_OF_STUDY_OPTIONS:
        errors.append(
            f"Invalid 'field_of_study' = '{inputs['field_of_study']}'. Allowed: {FIELD_OF_STUDY_OPTIONS}"
        )

    if "gender" not in inputs or inputs["gender"] is None:
        errors.append("Missing required input: 'gender'")
    elif inputs["gender"] not in GENDER_OPTIONS:
        errors.append(
            f"Invalid 'gender' = '{inputs['gender']}'. Allowed: {GENDER_OPTIONS}"
        )

    return (len(errors) == 0, errors)
