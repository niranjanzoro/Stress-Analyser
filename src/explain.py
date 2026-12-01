"""
explain.py
----------
SHAP-based explainability for both the stress and burnout models.

Explainer selection (WHY each choice):
  - RandomForest / DecisionTree -> TreeExplainer
      Fastest, exact (not approximate). Works directly on tree structure.
  - LogisticRegression          -> LinearExplainer
      Exact for linear models. Faster than Kernel and uses the model's
      coefficients directly.
  - SVC / KNN                   -> KernelExplainer
      Model-agnostic (works with any black-box predict_proba).
      Slow, so we use a small background sample (~100 rows).

Multiclass SHAP shape handling:
  - TreeExplainer returns  (n_samples, n_features, n_classes) for forests.
  - LinearExplainer returns (n_samples, n_features) for one class at a time.
  - KernelExplainer returns a list of (n_samples, n_features), one per class.
  We normalise everything to a list of arrays, one per class, so the rest
  of the code is uniform.

Usage:
  python main.py explain
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

try:
    import shap
except ImportError:
    shap = None

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from .config import (
    RANDOM_STATE, SHAP_BACKGROUND_SAMPLES, SHAP_TOP_N_FEATURES,
    STRESS_CLASSES, BURNOUT_CLASSES,
    FIGURES_DIR,
)

np.random.seed(RANDOM_STATE)


# ─────────────────────────────────────────────────────────────────────────────
# Explainer factory
# ─────────────────────────────────────────────────────────────────────────────

def _get_classifier(pipeline: Pipeline):
    """Extract the raw classifier from a Pipeline."""
    return pipeline.named_steps["classifier"]


def _get_preprocessor(pipeline: Pipeline):
    """Extract the fitted preprocessor from a Pipeline."""
    return pipeline.named_steps["preprocessor"]


def build_shap_explainer(pipeline: Pipeline,
                          X_train: pd.DataFrame,
                          feature_names: list):
    """
    Build the appropriate SHAP explainer for the classifier inside *pipeline*.

    Returns
    -------
    (explainer, X_train_transformed)
        X_train_transformed is the preprocessed training data as a DataFrame
        with readable feature names -- needed as background for KernelExplainer
        and for all summary plots.
    """
    if shap is None:
        raise RuntimeError("SHAP library is not installed; skipping SHAP explanations.")

    clf = _get_classifier(pipeline)
    preprocessor = _get_preprocessor(pipeline)

    # Transform training data to the preprocessed space
    X_tr = preprocessor.transform(X_train)
    if not isinstance(X_tr, pd.DataFrame):
        X_tr = pd.DataFrame(X_tr, columns=feature_names)

    clf_type = type(clf).__name__

    if clf_type in ("RandomForestClassifier", "DecisionTreeClassifier"):
        explainer = shap.TreeExplainer(clf)
        print(f"[explain] Using TreeExplainer for {clf_type}")

    elif clf_type == "LogisticRegression":
        # LinearExplainer needs the background data in preprocessed form
        background = shap.sample(X_tr, min(SHAP_BACKGROUND_SAMPLES, len(X_tr)),
                                  random_state=RANDOM_STATE)
        explainer = shap.LinearExplainer(clf, background)
        print(f"[explain] Using LinearExplainer for {clf_type}")

    else:  # SVC, KNeighborsClassifier
        background = shap.sample(X_tr, min(SHAP_BACKGROUND_SAMPLES, len(X_tr)),
                                  random_state=RANDOM_STATE)
        explainer = shap.KernelExplainer(clf.predict_proba, background)
        print(f"[explain] Using KernelExplainer for {clf_type} "
              f"(background = {len(background)} rows, this may take a moment …)")

    return explainer, X_tr


def compute_shap_values(explainer, X_transformed: pd.DataFrame,
                         classes: list) -> list:
    """
    Compute SHAP values and normalise to a list of 2D arrays
    (one array per class, shape = [n_samples, n_features]).

    Parameters
    ----------
    explainer       : fitted SHAP explainer
    X_transformed   : preprocessed input data (DataFrame)
    classes         : ordered class names

    Returns
    -------
    list of np.ndarray, one per class
    """
    raw = explainer.shap_values(X_transformed)

    n_classes = len(classes)

    # TreeExplainer multiclass: raw is (n_samples, n_features, n_classes) or
    #                            list of (n_samples, n_features)
    if isinstance(raw, np.ndarray) and raw.ndim == 3:
        return [raw[:, :, i] for i in range(n_classes)]

    if isinstance(raw, list):
        if len(raw) == n_classes:
            return raw
        if len(raw) == 1:
            # Binary wrapped in list
            return raw * n_classes

    # LinearExplainer returns (n_samples, n_features) for binary;
    # for multiclass it returns list of arrays
    if isinstance(raw, np.ndarray) and raw.ndim == 2:
        # Duplicate for each class (approximation for binary / single-output)
        return [raw] * n_classes

    return raw   # fallback -- caller must handle


# ─────────────────────────────────────────────────────────────────────────────
# Global summary plot
# ─────────────────────────────────────────────────────────────────────────────

def plot_global_summary(explainer, X_transformed: pd.DataFrame,
                         feature_names: list, classes: list,
                         model_type: str) -> None:
    """
    SHAP beeswarm summary plot -- one plot per class.
    Shows which features have the most global impact and in which direction.
    """
    shap_values = compute_shap_values(explainer, X_transformed, classes)

    for i, cls in enumerate(classes):
        fig, ax = plt.subplots(figsize=(8, 6))
        shap.summary_plot(
            shap_values[i],
            X_transformed,
            feature_names=feature_names,
            show=False,
            max_display=SHAP_TOP_N_FEATURES,
            plot_type="dot",
        )
        plt.title(f"SHAP Global Importance -- {model_type.title()} = {cls}",
                  fontsize=12, fontweight="bold")
        path = FIGURES_DIR / f"{model_type}_shap_summary_{cls.lower()}.png"
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close("all")
        print(f"[explain] Saved global SHAP plot -> {path}")


def plot_shap_bar(explainer, X_transformed: pd.DataFrame,
                  feature_names: list, classes: list, model_type: str) -> None:
    """Mean absolute SHAP bar chart (aggregated across all classes)."""
    shap_values = compute_shap_values(explainer, X_transformed, classes)
    # Mean absolute over all classes
    mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    importance = pd.Series(mean_abs, index=feature_names).sort_values(ascending=True)
    top = importance.tail(SHAP_TOP_N_FEATURES)

    fig, ax = plt.subplots(figsize=(7, 5))
    top.plot.barh(ax=ax, color="#5599CC", edgecolor="white")
    ax.set_title(f"Mean |SHAP| -- {model_type.title()} Model",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean |SHAP value|")
    path = FIGURES_DIR / f"{model_type}_shap_bar.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[explain] Saved SHAP bar chart -> {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Local explanation for one student
# ─────────────────────────────────────────────────────────────────────────────

def explain_one_student(pipeline: Pipeline,
                         explainer,
                         X_instance: pd.DataFrame,
                         feature_names: list,
                         classes: list,
                         model_type: str,
                         student_idx: int = 0) -> dict:
    """
    Generate a local SHAP waterfall explanation for a single student.

    Returns
    -------
    dict {class_name: [(feature, shap_value), ...] sorted by |shap_value|}
    """
    preprocessor = _get_preprocessor(pipeline)
    X_t = preprocessor.transform(X_instance)
    if not isinstance(X_t, pd.DataFrame):
        X_t = pd.DataFrame(X_t, columns=feature_names)

    row = X_t.iloc[[0]]
    shap_values = compute_shap_values(explainer, row, classes)

    result = {}
    for i, cls in enumerate(classes):
        sv = shap_values[i][0]           # shape (n_features,)
        pairs = sorted(zip(feature_names, sv), key=lambda x: abs(x[1]), reverse=True)
        result[cls] = pairs

        # Waterfall plot
        shap_exp = shap.Explanation(
            values=sv,
            base_values=(explainer.expected_value[i]
                         if isinstance(explainer.expected_value, (list, np.ndarray))
                         else explainer.expected_value),
            data=row.values[0],
            feature_names=feature_names,
        )
        fig = plt.figure(figsize=(9, 5))
        shap.waterfall_plot(shap_exp, max_display=10, show=False)
        plt.title(f"Local Explanation -- {model_type.title()} = {cls}  (Student #{student_idx})",
                  fontsize=11)
        path = FIGURES_DIR / f"{model_type}_shap_waterfall_{cls.lower()}_student{student_idx}.png"
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close("all")
        print(f"[explain] Saved waterfall plot -> {path}")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: top features for recommendations
# ─────────────────────────────────────────────────────────────────────────────

def get_top_shap_features(pipeline: Pipeline, explainer,
                           X_instance: pd.DataFrame,
                           feature_names: list, classes: list,
                           predicted_class: str, top_n: int = 5) -> list[tuple]:
    """
    Return the top-N SHAP features for the predicted class of one student.
    Used by recommendations.py to personalise advice.

    Returns
    -------
    list of (feature_name, shap_value) sorted by descending |shap_value|
    """
    preprocessor = _get_preprocessor(pipeline)
    X_t = preprocessor.transform(X_instance)
    if not isinstance(X_t, pd.DataFrame):
        X_t = pd.DataFrame(X_t, columns=feature_names)

    shap_values = compute_shap_values(explainer, X_t.iloc[[0]], classes)
    cls_idx     = classes.index(predicted_class)
    sv          = shap_values[cls_idx][0]
    pairs       = sorted(zip(feature_names, sv), key=lambda x: abs(x[1]), reverse=True)
    return pairs[:top_n]
