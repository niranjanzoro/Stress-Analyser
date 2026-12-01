"""
evaluate.py
-----------
Evaluates trained models on the held-out test set and saves:
  - reports/results/stress_model_comparison.csv
  - reports/results/burnout_model_comparison.csv
  - Confusion matrix PNGs in reports/figures/

Why macro averaging?
  In a 3-class problem (Low / Medium / High stress), macro averaging computes
  precision, recall and F1 for each class separately and then takes their
  simple mean. This means a class with only 50 samples is weighted the same as
  one with 500 samples. This is exactly what we want in a screening tool --
  we don't want the model to ignore the "High" stress class just because it's
  rare.

  Micro averaging would give more weight to large classes, which can hide
  poor performance on minority classes.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

from .config import (
    STRESS_CLASSES, BURNOUT_CLASSES,
    FIGURES_DIR, RESULTS_DIR, ensure_directories,
)

sns.set_theme(style="whitegrid", font_scale=1.1)


# ─────────────────────────────────────────────────────────────────────────────
# Single-model evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(pipeline, X_test: pd.DataFrame, y_test: pd.Series,
                   model_name: str, classes: list) -> dict:
    """
    Compute classification metrics on the test set.

    Parameters
    ----------
    pipeline   : fitted sklearn Pipeline
    X_test     : held-out features
    y_test     : true labels
    model_name : string identifier for printing
    classes    : ordered list of class names

    Returns
    -------
    dict of metrics
    """
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test) if hasattr(pipeline, "predict_proba") else None

    metrics = {
        "model":           model_name,
        "accuracy":        accuracy_score(y_test, y_pred),
        "macro_precision": precision_score(y_test, y_pred, average="macro",
                                           zero_division=0, labels=classes),
        "macro_recall":    recall_score(y_test, y_pred, average="macro",
                                        zero_division=0, labels=classes),
        "macro_f1":        f1_score(y_test, y_pred, average="macro",
                                    zero_division=0, labels=classes),
    }

    print(f"\n{'-'*55}")
    print(f"  {model_name}")
    print(f"{'-'*55}")
    print(f"  Accuracy     : {metrics['accuracy']:.4f}")
    print(f"  Macro F1     : {metrics['macro_f1']:.4f}")
    print(f"  Macro Prec.  : {metrics['macro_precision']:.4f}")
    print(f"  Macro Recall : {metrics['macro_recall']:.4f}")
    print("\n" + classification_report(y_test, y_pred, labels=classes,
                                       zero_division=0))
    return metrics


def plot_confusion_matrix(pipeline, X_test, y_test,
                          model_name: str, classes: list,
                          filename: str) -> None:
    """Save a normalised confusion matrix heatmap."""
    ensure_directories()
    y_pred = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=classes, yticklabels=classes,
        linewidths=0.5, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix -- {model_name}\n(row-normalised)", fontsize=11)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [evaluate] Saved confusion matrix -> {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Full comparison across all models
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_all_models(results: dict, X_test: pd.DataFrame,
                        y_test: pd.Series, model_type: str) -> pd.DataFrame:
    """
    Evaluate every trained model on the test set and save a comparison CSV.

    Parameters
    ----------
    results    : dict returned by train.train_all_models
    X_test     : held-out features
    y_test     : true labels
    model_type : 'stress' or 'burnout'

    Returns
    -------
    pd.DataFrame with one row per model, sorted by macro_f1 descending
    """
    ensure_directories()
    classes = STRESS_CLASSES if model_type == "stress" else BURNOUT_CLASSES
    print(f"\n{'='*55}")
    print(f"  EVALUATION -- {model_type.upper()} MODELS (test set)")
    print(f"{'='*55}")

    rows = []
    for name, res in results.items():
        pipeline = res["best_pipeline"]
        metrics  = evaluate_model(pipeline, X_test, y_test, name, classes)

        # Add CV scores from training phase
        metrics["cv_f1_mean"] = res["cv_f1_mean"]
        metrics["cv_f1_std"]  = res["cv_f1_std"]
        metrics["cv_acc_mean"] = res["cv_acc_mean"]
        metrics["best_params"] = str(res["best_params"])
        rows.append(metrics)

        # Save confusion matrix
        plot_confusion_matrix(
            pipeline, X_test, y_test, name, classes,
            f"{model_type}_{name}_confusion_matrix.png",
        )

    df_report = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)

    # Save CSV
    csv_path = RESULTS_DIR / f"{model_type}_model_comparison.csv"
    df_report.to_csv(csv_path, index=False)
    print(f"\n[evaluate] Saved comparison table -> {csv_path}")

    # Print final leaderboard
    print(f"\n  {'MODEL':<35} {'CV-F1':>8} {'+/-':>4} {'TEST-F1':>8} {'TEST-ACC':>10}")
    print(f"  {'-'*70}")
    for _, row in df_report.iterrows():
        print(f"  {row['model']:<35} "
              f"{row['cv_f1_mean']:>8.4f} "
              f"{row['cv_f1_std']:>4.4f} "
              f"{row['macro_f1']:>8.4f} "
              f"{row['accuracy']:>10.4f}")

    return df_report


# ─────────────────────────────────────────────────────────────────────────────
# Comparison bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_model_comparison(df_report: pd.DataFrame, model_type: str) -> None:
    """Bar chart comparing all models by macro F1 and accuracy."""
    ensure_directories()
    metrics_to_plot = ["macro_f1", "macro_precision", "macro_recall", "accuracy"]
    labels = df_report["model"].str.replace("Classifier", "").str.replace("Regressor", "")

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df_report))
    width = 0.2
    colors = sns.color_palette("muted", len(metrics_to_plot))

    for i, (metric, color) in enumerate(zip(metrics_to_plot, colors)):
        ax.bar(x + i * width, df_report[metric], width, label=metric.replace("_", " ").title(),
               color=color, edgecolor="white")

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title(f"{model_type.title()} Model Comparison", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.axhline(0.9, color="red", linestyle="--", linewidth=0.7, label="0.9 line")

    path = FIGURES_DIR / f"{model_type}_model_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[evaluate] Saved comparison chart -> {path}")
