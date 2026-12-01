"""
data_loader.py
--------------
Loads raw CSVs for both the stress (Kaggle) and burnout (survey) datasets.
All paths are resolved via pathlib so this works on Windows without backslash
escape issues.
"""

from pathlib import Path
import pandas as pd

from .config import BURNOUT_CSV, DATA_RAW, ROOT, STRESS_CSV  # noqa: F401


def load_stress(path: Path | None = None) -> pd.DataFrame:
    """Load the Kaggle stress dataset.

    Parameters
    ----------
    path : Path, optional
        Override the default path. Useful for tests.

    Returns
    -------
    pd.DataFrame
    """
    p = Path(path) if path else STRESS_CSV
    if not p.exists():
        raise FileNotFoundError(
            f"Stress CSV not found at {p}.\n"
            "Download 'StressLevelDataset.csv' from\n"
            "  https://www.kaggle.com/datasets/rxnach/student-stress-factors-a-comprehensive-analysis\n"
            f"and place it in {DATA_RAW}/"
        )
    df = pd.read_csv(p)
    print(f"[data_loader] Stress dataset loaded: {df.shape[0]} rows x {df.shape[1]} cols")
    return df


def load_burnout(path: Path | None = None) -> pd.DataFrame:
    """Load the burnout survey CSV.

    Parameters
    ----------
    path : Path, optional
        Override the default path. Useful for tests.

    Returns
    -------
    pd.DataFrame
    """
    p = Path(path) if path else BURNOUT_CSV
    if not p.exists():
        raise FileNotFoundError(
            f"Burnout CSV not found at {p}.\n"
            "Export your Google Form responses as CSV and place the file at\n"
            f"  {BURNOUT_CSV}"
        )
    df = pd.read_csv(p)
    print(f"[data_loader] Burnout dataset loaded: {df.shape[0]} rows x {df.shape[1]} cols")
    return df
