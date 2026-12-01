"""
inspect_stress.py
-----------------
Phase 1 - Inspect the Kaggle stress dataset.

Run:
    python src/inspect_stress.py

Prints:
    - First 5 rows (head)
    - Schema (info)
    - Target column value counts
    - Missing-value summary
    - Duplicates
    - Potential ID / leaky column warnings
    - Descriptive statistics
"""

import sys
from pathlib import Path

# Allow running from repo root or from src/
import pandas as pd
from .data_loader import load_stress

# ── Columns that are almost always leaky or useless in a student dataset ────
LIKELY_ID_COLS = {"id", "student_id", "respondent_id", "name", "email",
                  "roll_no", "roll_number", "timestamp"}

# ── The expected target column name (update if yours differs) ───────────────
TARGET_COL = "stress_level"


def inspect(df: pd.DataFrame) -> None:
    sep = "=" * 65

    # 1. Head
    print(f"\n{sep}")
    print("1. FIRST 5 ROWS (df.head())")
    print(sep)
    print(df.head().to_string())

    # 2. Info
    print(f"\n{sep}")
    print("2. SCHEMA (df.info())")
    print(sep)
    df.info(verbose=True, show_counts=True)

    # 3. Target distribution
    print(f"\n{sep}")
    print("3. TARGET VALUE COUNTS")
    print(sep)
    if TARGET_COL in df.columns:
        vc = df[TARGET_COL].value_counts(dropna=False)
        print(vc.to_string())
        print(f"\nClass balance (%):\n{(vc / len(df) * 100).round(1).to_string()}")
    else:
        print(f"[!]  Column '{TARGET_COL}' NOT FOUND.")
        print(f"   Available columns: {df.columns.tolist()}")

    # 4. Missing values
    print(f"\n{sep}")
    print("4. MISSING VALUES")
    print(sep)
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    mv = pd.DataFrame({"missing_count": missing, "missing_%": missing_pct})
    mv = mv[mv["missing_count"] > 0]
    if mv.empty:
        print("No missing values found. [OK]")
    else:
        print(mv.to_string())

    # 5. Duplicates
    print(f"\n{sep}")
    print("5. DUPLICATES")
    print(sep)
    n_dup = df.duplicated().sum()
    print(f"Duplicate rows: {n_dup}")

    # 6. Potential ID / leaky columns
    print(f"\n{sep}")
    print("6. LEAKAGE / ID COLUMN CHECK")
    print(sep)
    found_leaky = []
    for col in df.columns:
        if col.lower() in LIKELY_ID_COLS:
            found_leaky.append(col)
        # A column with as many unique values as rows is almost always a spurious ID
        elif df[col].nunique() == len(df) and df[col].dtype in ["int64", "float64", "object"]:
            found_leaky.append(col)
    if found_leaky:
        print(f"Warning: Suspicious columns (may be IDs or leaky): {found_leaky}")
        print("   Review these before training - drop or exclude them.")
    else:
        print("No obvious ID / leaky columns detected. [OK]")

    # 7. Basic statistics (numeric only)
    print(f"\n{sep}")
    print("7. DESCRIPTIVE STATISTICS (numeric columns)")
    print(sep)
    print(df.describe().round(2).to_string())

    print(f"\n{sep}")
    print("INSPECTION COMPLETE")
    print(sep)


if __name__ == "__main__":
    df = load_stress()
    inspect(df)
