"""Metrics, the shared metrics table and confusion matrices.

    from src.evaluate import compute_metrics, append_metrics, metrics_from_file, plot_confusion
    m = compute_metrics(y_true, y_pred, proba)          # dict: accuracy, macro_f1, f1_class_k, ...
    append_metrics({"dataset": "liar2", "setting": "text", "model": "tfidf_lr", "seed": 42, **m})

Main metric: macro-F1 (the classes are unbalanced, accuracy would favour the majority class).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.config import RESULTS
from src.data import LIAR_LABELS
from src.utils import load_predictions, scores_of

METRICS_FILE = RESULTS / "metrics.csv"
KEY = ["dataset", "setting", "model", "seed"]
# Column order of results/metrics.csv. Extra keys passed to append_metrics are added at the end.
METRIC_COLUMNS = [*KEY, "accuracy", "macro_f1", *[f"f1_class_{k}" for k in range(6)], "roc_auc",
                  "train_time_s", "infer_time_s", "n_params"]

CLASS_NAMES = {"liar6": LIAR_LABELS, "liar2": ["fake", "real"], "isot": ["fake", "real"]}


def positive_scores(scores) -> np.ndarray:
    """Score of class 1 in a binary task, from proba_0/proba_1, a single score_1, or a 1-D array."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 1:
        return scores
    if scores.shape[1] == 1:
        return scores[:, 0]
    if scores.shape[1] == 2:
        return scores[:, 1]
    raise ValueError(f"Not a binary score matrix: shape {scores.shape}")


def compute_metrics(y_true, y_pred, proba=None, n_classes: int = None) -> dict:
    """Accuracy, macro-F1, F1 per class, macro precision / recall and, in binary, ROC-AUC and PR-AUC.

    proba: probabilities (n, k), or decision scores (score_1 of a linear SVM, shape (n,) or (n, 1)).
    Both work for the AUCs, which only need a ranking. Pass None, or an all-NaN array, if the model
    gives no score (the AUCs are then NaN).
    n_classes: number of classes. Default: guessed from the labels and the score matrix. Give it when
    a class may be missing from both y_true and y_pred, so that its F1 (0) is reported.
    """
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    if proba is not None:
        proba = np.asarray(proba, dtype=float)
        if np.isnan(proba).all():
            proba = None
    if n_classes is None:
        n_classes = int(max(y_true.max(), y_pred.max())) + 1
        if proba is not None and proba.ndim == 2 and proba.shape[1] > 1:
            n_classes = max(n_classes, proba.shape[1])
        n_classes = max(n_classes, 2)
    labels = list(range(n_classes))

    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
    }
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out.update({f"f1_class_{k}": v for k, v in zip(labels, per_class)})

    out["roc_auc"] = out["pr_auc"] = np.nan
    if n_classes == 2 and proba is not None and len(np.unique(y_true)) == 2:
        pos = positive_scores(proba)
        keep = ~np.isnan(pos)
        out["roc_auc"] = roc_auc_score(y_true[keep], pos[keep])
        out["pr_auc"] = average_precision_score(y_true[keep], pos[keep])
    return {k: float(v) for k, v in out.items()}


def metrics_from_file(dataset: str, setting: str, model: str) -> dict:
    """compute_metrics on a prediction file of results/predictions/."""
    df = load_predictions(dataset, setting, model)
    _, scores = scores_of(df)
    return compute_metrics(df["y_true"], df["y_pred"], scores, n_classes=len(CLASS_NAMES[dataset]))


def flip_rate(pred_before, pred_after) -> float:
    """Share of predictions that change after a perturbation (robustness tests)."""
    pred_before, pred_after = np.asarray(pred_before), np.asarray(pred_after)
    if pred_before.shape != pred_after.shape:
        raise ValueError(f"Shapes differ: {pred_before.shape} vs {pred_after.shape}")
    return float((pred_before != pred_after).mean())


def append_metrics(rows, path: Path = METRICS_FILE, decimals: int = 5) -> pd.DataFrame:
    """Add one row (dict) or several (list of dicts) to results/metrics.csv and return the table.

    Each row needs dataset, setting, model and seed. A row with the same key replaces the old one,
    so running a notebook twice does not duplicate lines, and the other members' rows are kept.
    """
    new = pd.DataFrame([rows] if isinstance(rows, dict) else list(rows))
    missing = [c for c in KEY if c not in new.columns]
    if missing:
        raise ValueError(f"Each row needs {KEY}; missing {missing}")
    if new.duplicated(KEY).any():
        raise ValueError("Several new rows have the same (dataset, setting, model, seed)")
    new["seed"] = new["seed"].astype(int)

    if path.exists():
        old = pd.read_csv(path)
        old = old[~old.set_index(KEY).index.isin(new.set_index(KEY).index)]
        table = pd.concat([old, new], ignore_index=True) if len(old) else new
        columns = [*old.columns, *[c for c in new.columns if c not in old.columns]]
    else:
        table = new
        columns = [*METRIC_COLUMNS, *[c for c in new.columns if c not in METRIC_COLUMNS]]
    table = table.reindex(columns=columns)
    table.round(decimals).to_csv(path, index=False)
    return table


def plot_confusion(y_true, y_pred, labels, path=None, title: str = None, ax=None):
    """Confusion matrix normalised by row (each row = one true class, sums to 1). Returns the figure.

    labels: class names in label order (e.g. CLASS_NAMES["liar6"]). path: PNG to save, optional.
    """
    n = len(labels)
    cm = confusion_matrix(np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int), labels=range(n))
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))

    if ax is None:
        size = 3.2 + 0.55 * n
        fig, ax = plt.subplots(figsize=(size, size * 0.9))
    else:
        fig = ax.figure
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(n), labels, rotation=45 if n > 2 else 0, ha="right" if n > 2 else "center")
    ax.set_yticks(range(n), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    if title:
        ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
