"""
eda.py
------
Exploratory Data Analysis for both the stress and burnout datasets.

Saves all figures to reports/figures/.
Run via:  python main.py eda

Decisions explained:
- We use seaborn because its default styles look clean in reports.
- Every plot is saved as PNG (300 dpi) so it can be pasted into a PPT.
- We compute correlation with the target by encoding labels as 0/1/2.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe on Windows)
import matplotlib.pyplot as plt
import seaborn as sns

from .config import (
    STRESS_FEATURES, STRESS_TARGET, STRESS_CLASSES, STRESS_LABEL_MAP,
    BURNOUT_FEATURES, BURNOUT_NUMERIC_FEATURES, BURNOUT_CATEGORICAL_FEATURES,
    BURNOUT_TARGET, BURNOUT_CLASSES,
    FIGURES_DIR, ensure_directories,
)

# Global plot style
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams["figure.dpi"] = 100


def _save(fig: plt.Figure, filename: str) -> None:
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [eda] Saved -> {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Generic helpers
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame, name: str) -> None:
    """Print shape, dtypes, missing values, duplicates, target distribution."""
    sep = "=" * 60
    print(f"\n{sep}\n{name} -- Summary\n{sep}")
    print(f"Shape       : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"\nDtypes:\n{df.dtypes.value_counts().to_string()}")

    miss = df.isnull().sum()
    miss = miss[miss > 0]
    print(f"\nMissing values: {'none' if miss.empty else ''}")
    if not miss.empty:
        pct = (miss / len(df) * 100).round(2)
        print(pd.DataFrame({"count": miss, "%": pct}).to_string())

    print(f"\nDuplicate rows: {df.duplicated().sum()}")


def plot_target_distribution(y: pd.Series, classes: list, title: str, filename: str) -> None:
    """Bar chart of target class counts."""
    counts = y.value_counts().reindex(classes, fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values,
                  color=sns.color_palette("muted", len(classes)))
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1, str(v),
                ha="center", va="bottom", fontsize=11)
    _save(fig, filename)


def plot_missing_values(df: pd.DataFrame, title: str, filename: str) -> None:
    """Heatmap of missing values (shows white=present, black=missing)."""
    if df.isnull().sum().sum() == 0:
        print(f"  [eda] No missing values for {title} -- skipping missing-value plot.")
        return
    fig, ax = plt.subplots(figsize=(12, 4))
    sns.heatmap(df.isnull(), yticklabels=False, cbar=False, cmap="viridis", ax=ax)
    ax.set_title(f"Missing Values -- {title}", fontsize=13)
    _save(fig, filename)


def plot_correlation_heatmap(df: pd.DataFrame, features: list,
                              title: str, filename: str) -> None:
    """Correlation heatmap of numeric features."""
    numeric_df = df[features].select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    n = len(corr)
    fig, ax = plt.subplots(figsize=(max(8, n * 0.55), max(6, n * 0.5)))
    mask = np.triu(np.ones_like(corr, dtype=bool))   # hide upper triangle
    sns.heatmap(
        corr, mask=mask, annot=(n <= 20), fmt=".2f",
        cmap="RdBu_r", center=0, linewidths=0.5,
        ax=ax, annot_kws={"size": 7},
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    _save(fig, filename)


def plot_feature_distributions(df: pd.DataFrame, features: list,
                                title_prefix: str, filename_prefix: str,
                                n_cols: int = 4) -> None:
    """Grid of histograms for all numeric features."""
    num_feats = [f for f in features if f in df.columns and
                 df[f].dtype in [int, float, "int64", "float64"]]
    n = len(num_feats)
    n_rows = (n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.5, n_rows * 2.8))
    axes = axes.flatten()
    for i, feat in enumerate(num_feats):
        axes[i].hist(df[feat].dropna(), bins=20, color="#5599CC", edgecolor="white")
        axes[i].set_title(feat, fontsize=9)
        axes[i].set_xlabel("")
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle(f"{title_prefix} -- Feature Distributions", fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, f"{filename_prefix}_distributions.png")


def plot_feature_vs_target(df: pd.DataFrame, features: list,
                            target: str, classes: list,
                            title_prefix: str, filename_prefix: str,
                            n_cols: int = 4) -> None:
    """
    Box-plots of each numeric feature grouped by target class.
    Useful for spotting which features vary most across stress/burnout levels.
    """
    num_feats = [f for f in features if f in df.columns and
                 df[f].dtype in [int, float, "int64", "float64"]]
    n = len(num_feats)
    n_rows = (n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.5, n_rows * 2.8))
    axes = axes.flatten()

    palette = dict(zip(classes, sns.color_palette("muted", len(classes))))

    for i, feat in enumerate(num_feats):
        temp = df[[feat, target]].dropna()
        temp[target] = pd.Categorical(temp[target], categories=classes)
        sns.boxplot(data=temp, x=target, y=feat, palette=palette,
                    order=classes, ax=axes[i])
        axes[i].set_title(feat, fontsize=9)
        axes[i].set_xlabel("")
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle(f"{title_prefix} -- Feature vs Target", fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, f"{filename_prefix}_feature_vs_target.png")


def plot_feature_target_correlation(df: pd.DataFrame, features: list,
                                     target: str, label_map: dict,
                                     title: str, filename: str) -> None:
    """
    Horizontal bar chart of Pearson correlation between each numeric feature
    and the (numerically encoded) target.
    """
    temp = df.copy()
    inv_map = {v: k for k, v in label_map.items()} if label_map else {}
    if temp[target].dtype == object and inv_map:
        temp[target] = temp[target].map(inv_map)

    num_feats = [f for f in features if f in temp.columns and
                 temp[f].dtype in [int, float, "int64", "float64"]]
    corrs = temp[num_feats].corrwith(temp[target].astype(float)).sort_values()

    fig, ax = plt.subplots(figsize=(7, max(4, len(corrs) * 0.35)))
    colors = ["#D9534F" if v > 0 else "#5BC0DE" for v in corrs.values]
    ax.barh(corrs.index, corrs.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Pearson r with target")
    _save(fig, filename)


# ─────────────────────────────────────────────────────────────────────────────
# Stress-specific EDA
# ─────────────────────────────────────────────────────────────────────────────

def run_stress_eda(df: pd.DataFrame) -> None:
    """Run all EDA plots for the stress dataset."""
    ensure_directories()
    print("\n[eda] Running Stress EDA ...")
    print_summary(df, "Stress Dataset")

    # Map numeric label to string if needed
    if df[STRESS_TARGET].dtype in [int, float, "int64", "float64"]:
        df = df.copy()
        df[STRESS_TARGET] = df[STRESS_TARGET].map(STRESS_LABEL_MAP)

    plot_target_distribution(
        df[STRESS_TARGET], STRESS_CLASSES,
        "Stress Level Distribution", "stress_target_distribution.png",
    )
    plot_missing_values(df, "Stress", "stress_missing_values.png")
    plot_feature_distributions(
        df, STRESS_FEATURES, "Stress", "stress", n_cols=4,
    )
    plot_correlation_heatmap(
        df, STRESS_FEATURES,
        "Stress Feature Correlation Matrix", "stress_correlation_heatmap.png",
    )
    plot_feature_vs_target(
        df, STRESS_FEATURES, STRESS_TARGET, STRESS_CLASSES,
        "Stress", "stress", n_cols=4,
    )
    plot_feature_target_correlation(
        df, STRESS_FEATURES, STRESS_TARGET, STRESS_LABEL_MAP,
        "Stress Feature-Target Correlation", "stress_feature_target_corr.png",
    )
    print("[eda] Stress EDA complete.")


# ─────────────────────────────────────────────────────────────────────────────
# Burnout-specific EDA
# ─────────────────────────────────────────────────────────────────────────────

def run_burnout_eda(df: pd.DataFrame) -> None:
    """Run all EDA plots for the burnout dataset."""
    ensure_directories()
    print("\n[eda] Running Burnout EDA ...")
    print_summary(df, "Burnout Dataset")

    burnout_label_map = {"Low": 0, "Moderate": 1, "High": 2}

    plot_target_distribution(
        df[BURNOUT_TARGET], BURNOUT_CLASSES,
        "Burnout Risk Distribution", "burnout_target_distribution.png",
    )
    plot_missing_values(df, "Burnout", "burnout_missing_values.png")
    plot_feature_distributions(
        df, BURNOUT_NUMERIC_FEATURES, "Burnout", "burnout", n_cols=4,
    )
    plot_correlation_heatmap(
        df, BURNOUT_NUMERIC_FEATURES,
        "Burnout Feature Correlation Matrix", "burnout_correlation_heatmap.png",
    )
    plot_feature_vs_target(
        df, BURNOUT_NUMERIC_FEATURES, BURNOUT_TARGET, BURNOUT_CLASSES,
        "Burnout", "burnout", n_cols=4,
    )
    plot_feature_target_correlation(
        df, BURNOUT_NUMERIC_FEATURES, BURNOUT_TARGET,
        {v: k for k, v in burnout_label_map.items()},
        "Burnout Feature-Target Correlation", "burnout_feature_target_corr.png",
    )

    # Categorical feature plots
    for cat_col in BURNOUT_CATEGORICAL_FEATURES:
        if cat_col not in df.columns:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        order = df[cat_col].value_counts().index.tolist()
        sns.countplot(data=df, x=cat_col, hue=BURNOUT_TARGET,
                      hue_order=BURNOUT_CLASSES, order=order, ax=ax)
        ax.set_title(f"{cat_col} vs Burnout", fontsize=12, fontweight="bold")
        plt.xticks(rotation=30, ha="right")
        _save(fig, f"burnout_{cat_col}_vs_target.png")

    print("[eda] Burnout EDA complete.")


# ─────────────────────────────────────────────────────────────────────────────
# Stress-Burnout correlation  (only when both datasets are available)
# ─────────────────────────────────────────────────────────────────────────────

def plot_stress_burnout_correlation(stress_series: pd.Series,
                                    burnout_series: pd.Series) -> None:
    """
    Report the correlation between self-rated stress (from survey) and
    derived burnout label. Used for the disclosure in the README.

    NOTE: We do NOT use stress as a feature in the burnout model.
    This function is purely for reporting correlation.
    """
    stress_enc  = stress_series.map({"Low": 0, "Medium": 1, "High": 2})
    burnout_enc = burnout_series.map({"Low": 0, "Moderate": 1, "High": 2})
    r = stress_enc.corr(burnout_enc)
    print(f"\n[eda] Stress-Burnout Pearson r = {r:.3f}")
    print("      (For reporting only. Stress score is NOT a model feature.)")

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(stress_enc, burnout_enc, alpha=0.4, edgecolors="k", linewidth=0.3)
    ax.set_xlabel("Self-rated Stress (encoded 0-2)")
    ax.set_ylabel("Burnout Label (encoded 0-2)")
    ax.set_title(f"Stress vs Burnout  (r = {r:.3f})", fontsize=12, fontweight="bold")
    _save(fig, "stress_burnout_correlation.png")
