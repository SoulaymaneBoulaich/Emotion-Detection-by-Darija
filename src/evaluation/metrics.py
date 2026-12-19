"""Metrics and seed aggregation for multi-label emotion classification."""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
from sklearn.metrics import precision_recall_fscore_support


def _validate_binary_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> tuple:
    truth = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    if truth.ndim != 2 or prediction.ndim != 2 or truth.shape != prediction.shape:
        raise ValueError("y_true and y_pred must be matching 2D arrays.")
    if not np.isin(truth, [0, 1]).all() or not np.isin(prediction, [0, 1]).all():
        raise ValueError("y_true and y_pred must contain only binary values.")
    return truth.astype(np.int32), prediction.astype(np.int32)


def evaluate_multilabel(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[str],
    target_labels: Sequence[str] | None = None,
) -> Dict[str, object]:
    """Return per-label precision/recall/F1 and target macro/all-label micro F1."""
    truth, prediction = _validate_binary_arrays(y_true, y_pred)
    if truth.shape[1] != len(labels):
        raise ValueError(
            f"Expected {len(labels)} label columns, received {truth.shape[1]}."
        )
    if len(set(labels)) != len(labels):
        raise ValueError("Label names must be unique.")

    precision, recall, f1, support = precision_recall_fscore_support(
        truth, prediction, average=None, zero_division=0
    )
    per_emotion = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(labels)
    }

    target_labels = list(target_labels or labels)
    missing = [label for label in target_labels if label not in labels]
    if missing:
        raise ValueError(f"Unknown target labels: {missing}")
    target_indices = [labels.index(label) for label in target_labels]
    macro_f1 = float(np.mean(f1[target_indices])) if target_indices else 0.0
    micro_precision, micro_recall, micro_f1_value, _ = (
        precision_recall_fscore_support(
            truth, prediction, average="micro", zero_division=0
        )
    )
    return {
        "per_emotion": per_emotion,
        "macro_f1": macro_f1,
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
        "micro_f1": float(micro_f1_value),
        "n_examples": int(truth.shape[0]),
    }


def aggregate_seed_metrics(
    seed_metrics: Iterable[Mapping[str, object]],
) -> Dict[str, object]:
    """Aggregate metric dictionaries using sample standard deviation."""
    records = list(seed_metrics)
    if not records:
        raise ValueError("At least one seed metric record is required.")

    def summary(values: Sequence[float]) -> Dict[str, float]:
        array = np.asarray(values, dtype=float)
        return {
            "mean": float(array.mean()),
            "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        }

    metric_names = ("macro_f1", "micro_precision", "micro_recall", "micro_f1")
    result: Dict[str, object] = {
        name: summary([float(record[name]) for record in records])
        for name in metric_names
    }
    labels = list(records[0]["per_emotion"])
    result["per_emotion"] = {
        label: {
            metric: summary(
                [float(record["per_emotion"][label][metric]) for record in records]
            )
            for metric in ("precision", "recall", "f1")
        }
        for label in labels
    }
    result["n_seeds"] = len(records)
    return result