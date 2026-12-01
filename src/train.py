"""
train.py
--------
Trains 5 classifiers for each target (stress, burnout) using:
  - GridSearchCV with 5-fold stratified CV
  - class_weight='balanced' where supported (handles imbalanced classes)
  - Repeated Stratified K-Fold for burnout (small sample)

Why these 5 models?
  - Logistic Regression  : linear baseline, interpretable coefficients
  - Decision Tree        : human-readable rules, no scaling needed
  - Random Forest        : robust ensemble, often top performer, tree SHAP
  - KNN                  : non-parametric, simple intuition (nearest neighbours)
  - SVM                  : good margin-based classifier, handles moderate dims

Why GridSearchCV over RandomizedSearch?
  The hyperparameter grids are intentionally light (< 20 combinations per
  model), so exhaustive search is fast and reproducible.

Usage:
  python main.py train
  python main.py train --target stress
  python main.py train --target burnout
"""

import sys
import hashlib
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, RepeatedStratifiedKFold, cross_validate,
)
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score,
)
import sklearn

from .config import (
    RANDOM_STATE, CV_FOLDS, N_REPEATS, PARAM_GRIDS, SUPPORTS_CLASS_WEIGHT,
    STRESS_FEATURES, STRESS_TARGET, STRESS_CLASSES,
    BURNOUT_FEATURES, BURNOUT_TARGET, BURNOUT_CLASSES,
    MODELS_CANDIDATES_DIR,
    ensure_directories,
)
from .preprocessing import build_pipeline, get_feature_names_out
from .acceptance import evaluate_acceptance

np.random.seed(RANDOM_STATE)


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Classifier catalogue
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _make_classifiers(class_weight_supported: bool = True) -> dict:
    """Return a dict of {name: unfitted_classifier} including naive baselines."""
    return {
        "DummyClassifier_most_frequent": DummyClassifier(strategy="most_frequent"),
        "DummyClassifier_stratified": DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", random_state=RANDOM_STATE,
            max_iter=1000, solver="lbfgs",
        ),
        "DecisionTreeClassifier": DecisionTreeClassifier(
            class_weight="balanced", random_state=RANDOM_STATE,
        ),
        "RandomForestClassifier": RandomForestClassifier(
            class_weight="balanced", random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "KNeighborsClassifier": KNeighborsClassifier(),
        "SVC": SVC(
            class_weight="balanced", probability=True, random_state=RANDOM_STATE,
        ),
    }


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Core training function
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str,      # 'stress' or 'burnout'
    small_sample: bool = False,
) -> dict:
    """
    Train all 5 classifiers with GridSearchCV and return results.

    Parameters
    ----------
    X_train : pd.DataFrame
    y_train : pd.Series
    model_type : 'stress' or 'burnout'
    small_sample : bool
        If True, use RepeatedStratifiedKFold (better for < 200 rows).

    Returns
    -------
    dict  {model_name: {'best_pipeline': ..., 'cv_scores': ..., ...}}
    """
    print(f"\n[train] Training {model_type} models ...")
    results = {}
    classifiers = _make_classifiers()

    scoring = {
        "macro_f1":      "f1_macro",
        "macro_recall":  "recall_macro",
        "accuracy":      "accuracy",
    }

    if small_sample:
        cv = RepeatedStratifiedKFold(
            n_splits=CV_FOLDS, n_repeats=N_REPEATS, random_state=RANDOM_STATE
        )
        print(f"  Using RepeatedStratifiedKFold ({CV_FOLDS}-fold x {N_REPEATS} repeats)")
    else:
        cv = StratifiedKFold(
            n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
        )

    for name, clf in classifiers.items():
        print(f"  > {name} ...", end=" ", flush=True)
        t0 = time.time()

        pipeline = build_pipeline(clf, model_type)

        # GridSearchCV: fit ONLY on X_train (no test data leakage)
        param_grid = PARAM_GRIDS.get(name, {})
        grid = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
            error_score="raise",
        )
        grid.fit(X_train, y_train)
        best_pipeline = grid.best_estimator_

        # Full CV evaluation with multiple metrics on the best pipeline
        cv_res = cross_validate(
            best_pipeline, X_train, y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=-1,
        )

        elapsed = time.time() - t0
        cv_f1_mean = cv_res["test_macro_f1"].mean()
        cv_f1_std  = cv_res["test_macro_f1"].std()
        print(f"CV macro-F1 = {cv_f1_mean:.4f} +/- {cv_f1_std:.4f}  ({elapsed:.1f}s)")

        results[name] = {
            "best_pipeline":  best_pipeline,
            "best_params":    grid.best_params_,
            "cv_f1_mean":     float(cv_f1_mean),
            "cv_f1_std":      float(cv_f1_std),
            "cv_acc_mean":    float(cv_res["test_accuracy"].mean()),
            "cv_acc_std":     float(cv_res["test_accuracy"].std()),
            "all_cv_scores":  cv_res,
        }

    return results


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Model selection
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def select_best_model(results: dict) -> tuple[str, object]:
    """
    Select the best model based on CV macro-F1 (primary) then CV stability.

    Why macro-F1?
    Macro averaging gives equal weight to each class regardless of its size.
    This is fair for multiclass problems where minority classes matter.
    Accuracy alone is misleading when classes are imbalanced.

    Returns
    -------
    (best_name, best_pipeline)
    """
    ml_candidates = {k: v for k, v in results.items() if not k.startswith("DummyClassifier")}
    pool = ml_candidates if ml_candidates else results
    best_name = max(pool, key=lambda k: (
        pool[k]["cv_f1_mean"],
        -pool[k]["cv_f1_std"],   # prefer lower std (more stable)
    ))
    best_pipeline = pool[best_name]["best_pipeline"]
    print(f"\n[train] Best model: {best_name}"
          f"  (CV F1 = {results[best_name]['cv_f1_mean']:.4f}"
          f" +/- {results[best_name]['cv_f1_std']:.4f})")
    return best_name, best_pipeline


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Recommendation thresholds (computed from training data)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def compute_recommendation_thresholds(X_train: pd.DataFrame,
                                       model_type: str) -> dict:
    """
    Compute 25th and 75th percentile thresholds for numeric features.

    Why percentiles and not arbitrary numbers?
    Because the "right" threshold depends on the population in the dataset.
    A sleep score of 3 out of 5 might be low for one dataset and average for
    another. Percentiles adapt automatically to the actual data distribution.

    Returns
    -------
    dict  {feature: {'p25': ..., 'p75': ...}}
    """
    thresholds = {}
    num_cols = [c for c in X_train.columns if X_train[c].dtype in
                [int, float, "int64", "float64"]]
    for col in num_cols:
        thresholds[col] = {
            "p25": float(X_train[col].quantile(0.25)),
            "p75": float(X_train[col].quantile(0.75)),
        }
    return thresholds


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Save artefacts
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _write_json(path: Path, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def _new_candidate_dir(model_type: str) -> tuple[Path, str]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    candidate_dir = MODELS_CANDIDATES_DIR / model_type / stamp
    candidate_dir.mkdir(parents=True, exist_ok=False)
    return candidate_dir, stamp


def save_model(pipeline, model_type: str, model_name: str,
               metrics: dict, X_train: pd.DataFrame, y_train: pd.Series,
               thresholds: dict, feature_names: list,
               acceptance: dict, n_total: int) -> Path:
    """Save candidate artifacts only; promotion is a separate explicit step."""
    if model_type == "stress":
        classes = list(STRESS_CLASSES)
        feature_order = list(STRESS_FEATURES)
        class_mapping = {str(i): label for i, label in enumerate(STRESS_CLASSES)}
    else:
        classes = list(BURNOUT_CLASSES)
        feature_order = list(BURNOUT_FEATURES)
        class_mapping = {label: label for label in BURNOUT_CLASSES}

    candidate_dir, version = _new_candidate_dir(model_type)
    pipeline_path = candidate_dir / "pipeline.joblib"
    meta_path = candidate_dir / "metadata.json"
    thresh_path = candidate_dir / "thresholds.joblib"
    feat_path = candidate_dir / "feature_names.joblib"
    pointer_path = candidate_dir / "ACTIVE.json"

    joblib.dump(pipeline, pipeline_path)
    joblib.dump(thresholds, thresh_path)
    joblib.dump(feature_names, feat_path)

    artifact_sha = _sha256_file(pipeline_path)
    companion_sha256 = {
        "thresholds": _sha256_file(thresh_path),
        "feature_names": _sha256_file(feat_path),
    }

    metadata = {
        "version": version,
        "model_type": model_type,
        "model_name": model_name,
        "classes": classes,
        "class_mapping": class_mapping,
        "feature_order": feature_order,
        "sklearn_version": sklearn.__version__,
        "artifact_sha256": artifact_sha,
        "companion_sha256": companion_sha256,
        "acceptance_status": acceptance["status"],
        "acceptance_reasons": list(acceptance["reasons"]),
        "is_exploratory": bool(acceptance["is_exploratory"]),
        "metrics": metrics,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "n_train": int(len(X_train)),
        "n_total": int(n_total),
        "random_state": RANDOM_STATE,
        "evaluation_method": "stratified 80/20 holdout plus training-split cross-validation",
        "data_provenance": {
            "dataset_key": model_type,
            "n_train": int(len(X_train)),
            "n_total": int(n_total),
        },
        "training_config": {
            "random_state": RANDOM_STATE,
            "best_params": metrics.get("best_params", {}),
        },
    }
    _write_json(meta_path, metadata)

    pointer = {
        "schema_version": 1,
        "target": model_type,
        "version": version,
        "artifact_path": "pipeline.joblib",
        "metadata_path": "metadata.json",
        "artifact_sha256": artifact_sha,
        "promoted_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "previous_version": None,
    }
    _write_json(pointer_path, pointer)

    print(f"\n[train] Saved candidate {model_type} -> {candidate_dir}")
    print(f"[train] Acceptance status: {acceptance['status']} (not promoted)")
    return candidate_dir


def _holdout_metrics_and_acceptance(
    pipeline,
    cv_f1_mean: float,
    cv_f1_std: float,
    dummy_cv_f1_mean: float,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    model_type: str,
    limitation_notes: list[str],
) -> tuple[dict, dict]:
    classes = list(STRESS_CLASSES) if model_type == "stress" else list(BURNOUT_CLASSES)
    y_pred = pipeline.predict(X_test)
    holdout_f1 = float(f1_score(y_test, y_pred, labels=classes, average="macro", zero_division=0))
    per_class = recall_score(
        y_test, y_pred, labels=classes, average=None, zero_division=0,
    )
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    dummy_f1 = float(f1_score(y_test, dummy.predict(X_test), labels=classes, average="macro", zero_division=0))
    acceptance = evaluate_acceptance(
        holdout_macro_f1=holdout_f1,
        dummy_holdout_macro_f1=dummy_f1,
        cv_f1_mean=float(cv_f1_mean),
        cv_f1_std=float(cv_f1_std),
        dummy_cv_f1_mean=float(dummy_cv_f1_mean),
        per_class_recall={cls: float(rec) for cls, rec in zip(classes, per_class)},
        n_total=len(X_train) + len(X_test),
        leakage_clean=True,
        has_documented_limitations=True,
        limitation_notes=limitation_notes,
    )
    metrics = {
        "holdout_accuracy": float(accuracy_score(y_test, y_pred)),
        "holdout_macro_f1": holdout_f1,
        "dummy_holdout_macro_f1": dummy_f1,
        "per_class_recall": {cls: float(rec) for cls, rec in zip(classes, per_class)},
    }
    return metrics, acceptance


def run_stress_training(X_train, X_test, y_train, y_test) -> tuple:
    """Train, select, and save a stress candidate model."""
    ensure_directories()
    results = train_all_models(X_train, y_train, "stress", small_sample=False)
    best_name, best_pipeline = select_best_model(results)

    best_pipeline.fit(X_train, y_train)
    feature_names = get_feature_names_out(best_pipeline, "stress")
    thresholds = compute_recommendation_thresholds(X_train, "stress")

    holdout_metrics, acceptance = _holdout_metrics_and_acceptance(
        best_pipeline,
        results[best_name]["cv_f1_mean"],
        results[best_name]["cv_f1_std"],
        results["DummyClassifier_most_frequent"]["cv_f1_mean"],
        X_train,
        X_test,
        y_train,
        y_test,
        "stress",
        ["Kaggle benchmark provenance, collection date, and student demographics are UNKNOWN; external validation on independent student data is needed."],
    )
    metrics = {
        "cv_f1_mean": results[best_name]["cv_f1_mean"],
        "cv_f1_std": results[best_name]["cv_f1_std"],
        "cv_acc_mean": results[best_name]["cv_acc_mean"],
        "best_params": results[best_name]["best_params"],
        **holdout_metrics,
    }
    save_model(best_pipeline, "stress", best_name,
               metrics, X_train, y_train, thresholds, feature_names,
               acceptance, n_total=len(X_train) + len(X_test))
    return best_pipeline, results, feature_names


def run_burnout_training(X_train, X_test, y_train, y_test) -> tuple:
    """Train, select, and save a burnout candidate model."""
    ensure_directories()
    small = len(X_train) < 160
    results = train_all_models(X_train, y_train, "burnout", small_sample=small)
    best_name, best_pipeline = select_best_model(results)

    best_pipeline.fit(X_train, y_train)
    feature_names = get_feature_names_out(best_pipeline, "burnout")
    thresholds = compute_recommendation_thresholds(X_train, "burnout")

    holdout_metrics, acceptance = _holdout_metrics_and_acceptance(
        best_pipeline,
        results[best_name]["cv_f1_mean"],
        results[best_name]["cv_f1_std"],
        results["DummyClassifier_most_frequent"]["cv_f1_mean"],
        X_train,
        X_test,
        y_train,
        y_test,
        "burnout",
        ["Small sample and non-CBI lifestyle features have near-zero correlation with the CBI-derived label; 300-500+ verified student responses are needed before screening use."],
    )
    metrics = {
        "cv_f1_mean": results[best_name]["cv_f1_mean"],
        "cv_f1_std": results[best_name]["cv_f1_std"],
        "cv_acc_mean": results[best_name]["cv_acc_mean"],
        "best_params": results[best_name]["best_params"],
        "exploratory": small,
        **holdout_metrics,
    }
    save_model(best_pipeline, "burnout", best_name,
               metrics, X_train, y_train, thresholds, feature_names,
               acceptance, n_total=len(X_train) + len(X_test))
    return best_pipeline, results, feature_names
