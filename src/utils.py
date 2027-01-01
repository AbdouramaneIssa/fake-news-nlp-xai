"""Read and write prediction files in the team format (docs/GUIDE_EQUIPE.md, section 3.3).

    from src.utils import save_predictions, load_predictions, list_predictions
    save_predictions(df, "liar2", "text", "tfidf_lr")   # -> results/predictions/liar2_text_tfidf_lr.csv
    preds = load_predictions("liar2", "text", "tfidf_lr")

One file per (dataset, setting, model): columns id, y_true, y_pred, then either proba_0 ... proba_k
(models with probabilities) or score_* (decision scores of a linear SVM: score_1 only in binary).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RESULTS

PREDICTIONS = RESULTS / "predictions"
DATASETS = ("liar6", "liar2", "isot")
REQUIRED = ("id", "y_true", "y_pred")
SCORE_COLUMN = re.compile(r"^(proba|score)_(\d+)$")


def prediction_path(dataset: str, setting: str, model: str) -> Path:
    """Path of the prediction file, e.g. results/predictions/liar2_text_tfidf_lr.csv."""
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")
    if "_" in setting:
        raise ValueError(f"setting must not contain '_' (it separates the parts of the file name): {setting!r}")
    return PREDICTIONS / f"{dataset}_{setting}_{model}.csv"


def score_columns(df: pd.DataFrame) -> list:
    """The proba_* or score_* columns of a prediction table, sorted by class."""
    cols = [c for c in df.columns if SCORE_COLUMN.match(c)]
    kinds = {SCORE_COLUMN.match(c).group(1) for c in cols}
    if len(kinds) > 1:
        raise ValueError(f"Mix of proba_* and score_* columns: {cols}")
    return sorted(cols, key=lambda c: int(SCORE_COLUMN.match(c).group(2)))


def scores_of(df: pd.DataFrame):
    """Return (kind, matrix): kind is "proba", "score" or None, matrix has one column per score column.

    The matrix is None when there is no score column, or when the scores are all missing
    (for example an LLM that only gives a label).
    """
    cols = score_columns(df)
    if not cols:
        return None, None
    values = df[cols].to_numpy(dtype=float)
    if np.isnan(values).all():
        return None, None
    return SCORE_COLUMN.match(cols[0]).group(1), values


def _check(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}. Required: {list(REQUIRED)} + proba_* or score_*")
    for c in ("y_true", "y_pred"):
        if df[c].isna().any():
            raise ValueError(f"Column {c} has missing values")
        if not np.array_equal(df[c].to_numpy(), df[c].to_numpy().astype(int)):
            raise ValueError(f"Column {c} must contain integer labels")
    if df["id"].duplicated().any():
        raise ValueError("Column id has duplicates")
    score_columns(df)   # raises if proba_* and score_* are mixed


def save_predictions(df: pd.DataFrame, dataset: str, setting: str, model: str, decimals: int = 6) -> Path:
    """Check the table and write it in the team format. Returns the path written."""
    _check(df)
    out = df[[*REQUIRED, *score_columns(df)]].copy()
    out["y_true"] = out["y_true"].astype(int)
    out["y_pred"] = out["y_pred"].astype(int)
    path = prediction_path(dataset, setting, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, float_format=f"%.{decimals}f")
    return path


def load_predictions(dataset: str, setting: str, model: str) -> pd.DataFrame:
    """Read one prediction file (id is kept as a string: LIAR ids look like '2635.json')."""
    path = prediction_path(dataset, setting, model)
    if not path.exists():
        raise FileNotFoundError(f"No prediction file {path.name}. Available: see list_predictions()")
    return pd.read_csv(path, dtype={"id": str})


def list_predictions() -> pd.DataFrame:
    """Table of every prediction file: dataset, setting, model, path."""
    rows = []
    for path in sorted(PREDICTIONS.glob("*.csv")):
        dataset, setting, model = path.stem.split("_", 2)
        rows.append({"dataset": dataset, "setting": setting, "model": model, "path": path})
    return pd.DataFrame(rows, columns=["dataset", "setting", "model", "path"])
