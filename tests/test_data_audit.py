"""
tests/test_data_audit.py
-----------------------
Phase 3 tests verifying dataset card completeness, split integrity (no train/test
duplicate overlap), target/CBI leakage exclusion, and CBI label derivation.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.config import (
    BURNOUT_CSV,
    BURNOUT_FEATURES,
    BURNOUT_ITEM_COLS,
    BURNOUT_TARGET,
    ROOT,
    SELF_RATED_STRESS_COL,
    STRESS_CSV,
    STRESS_FEATURES,
    STRESS_TARGET,
)
from src.preprocessing import derive_burnout_label, prepare_burnout_data, prepare_stress_data


def test_dataset_card_exists_and_has_feature_verdicts():
    card_path = ROOT / "data" / "DATASET_CARD.json"
    assert card_path.exists(), "data/DATASET_CARD.json must exist"
    card = json.loads(card_path.read_text(encoding="utf-8"))
    assert "stress" in card["datasets"]
    assert "burnout" in card["datasets"]

    stress_card_feats = {f["name"]: f for f in card["datasets"]["stress"]["features"]}
    assert set(stress_card_feats.keys()) == set(STRESS_FEATURES)
    for name, meta in stress_card_feats.items():
        assert meta.get("verdict") in {"keep", "keep_with_caveat", "remove"}, f"Missing verdict for {name}"

    burnout_card_feats = {f["name"]: f for f in card["datasets"]["burnout"]["features"]}
    assert set(burnout_card_feats.keys()) == set(BURNOUT_FEATURES)
    for name, meta in burnout_card_feats.items():
        assert meta.get("verdict") in {"keep", "keep_with_caveat", "remove"}, f"Missing verdict for {name}"


def test_stress_split_has_no_overlap_and_no_target_in_features():
    if not STRESS_CSV.exists():
        pytest.skip("BLOCKED: data/raw/StressLevelDataset.csv not present (raw data is not shipped in public archives)")
    df = pd.read_csv(STRESS_CSV)
    X_train, X_test, y_train, y_test = prepare_stress_data(df)
    assert STRESS_TARGET not in X_train.columns
    assert STRESS_TARGET not in X_test.columns
    assert list(X_train.columns) == STRESS_FEATURES
    overlap = pd.merge(X_train.drop_duplicates(), X_test.drop_duplicates(), how="inner")
    assert len(overlap) == 0, f"Found {len(overlap)} overlapping rows between stress train and test"


def test_burnout_split_has_no_overlap_and_excludes_cbi_and_target():
    if not BURNOUT_CSV.exists():
        pytest.skip("burnout_survey.csv not present")
    df = pd.read_csv(BURNOUT_CSV)
    X_train, X_test, y_train, y_test = prepare_burnout_data(df)
    forbidden = set(BURNOUT_ITEM_COLS) | {SELF_RATED_STRESS_COL, BURNOUT_TARGET}
    assert not (forbidden & set(X_train.columns)), f"Leaky columns in X_train: {forbidden & set(X_train.columns)}"
    assert not (forbidden & set(X_test.columns)), f"Leaky columns in X_test: {forbidden & set(X_test.columns)}"
    assert list(X_train.columns) == BURNOUT_FEATURES
    overlap = pd.merge(X_train.drop_duplicates(), X_test.drop_duplicates(), how="inner")
    assert len(overlap) == 0, f"Found {len(overlap)} overlapping rows between burnout train and test"


def test_burnout_cbi_cutoffs_match_documented_scoring():
    # Boundary checks: <50 Low, 50..74 Moderate, >=75 High
    base = {col: 0 for col in BURNOUT_ITEM_COLS}
    low_row = dict(base)
    mod_row = {col: 50 for col in BURNOUT_ITEM_COLS}
    high_row = {col: 75 for col in BURNOUT_ITEM_COLS}
    df = pd.DataFrame([low_row, mod_row, high_row])
    labels = list(derive_burnout_label(df))
    assert labels == ["Low", "Moderate", "High"]
