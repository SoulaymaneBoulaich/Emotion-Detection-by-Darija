"""Per-label threshold optimization for Darija emotion classification.

This module provides functions to:

    tune_thresholds(probs, labels, label_names, grid)
        Select the F1-optimal threshold for each emotion label independently,
        using only development probabilities and labels.

    apply_thresholds(probs, thresholds, label_names=None)
        Convert probability matrices to binary predictions using per-label
        thresholds. When label_names is provided, threshold dictionary keys
        are matched to label names explicitly (not by insertion order),
        preventing silent misalignment.

    save_thresholds(thresholds, path)
        Persist thresholds as a readable JSON file.

    load_thresholds(path)
        Load thresholds from JSON with validation.

The module is independent of the model and training loop. Thresholds are
tuned exclusively on development data; test data must never influence
threshold selection.
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Dict, List, Optional, Union

import numpy as np
from sklearn.metrics import f1_score

DEFAULT_GRID = np.arange(0.05, 0.96, 0.01)
DEFAULT_THRESHOLD = 0.5


def _validate_inputs(
    probs: np.ndarray,
    labels: np.ndarray,
    label_names: Optional[List[str]],
) -> int:
    """Validate probs/labels shapes and content.

    Returns the number of labels.
    """
    if probs.ndim != 2 or labels.ndim != 2:
        raise ValueError(
            f"probs and labels must be 2D arrays. "
            f"Got probs.ndim={probs.ndim}, labels.ndim={labels.ndim}."
        )

    if probs.shape != labels.shape:
        raise ValueError(
            f"probs shape {probs.shape} != labels shape {labels.shape}."
        )

    if probs.shape[1] == 0:
        raise ValueError("probs and labels must have at least one label column.")

    if not np.all(np.isfinite(probs)):
        raise ValueError("probs contains non-finite values (NaN or inf).")

    if np.any(probs < 0.0) or np.any(probs > 1.0):
        raise ValueError("probs must contain values within [0, 1].")

    if not np.all((labels == 0.0) | (labels == 1.0)):
        raise ValueError("labels must contain only binary values (0 or 1).")

    if label_names is not None and len(label_names) != probs.shape[1]:
        raise ValueError(
            f"label_names length {len(label_names)} != number of label columns "
            f"{probs.shape[1]}."
        )

    return probs.shape[1]


def tune_thresholds(
    probs: np.ndarray,
    labels: np.ndarray,
    label_names: List[str],
    grid: np.ndarray = DEFAULT_GRID,
) -> Dict[str, float]:
    """Select the F1-optimal threshold for each label independently.

    Parameters
    ----------
    probs : np.ndarray, shape [N, num_labels]
        Development-set probabilities (sigmoid outputs), values in [0, 1].
    labels : np.ndarray, shape [N, num_labels]
        Development-set ground-truth binary labels.
    label_names : list of str
        Names of the labels, in column order. Must match probs.shape[1].
    grid : np.ndarray
        Candidate thresholds to evaluate. Default: np.arange(0.05, 0.96, 0.01).

    Returns
    -------
    thresholds : dict[str, float]
        Mapping from label name to its optimal threshold.

    Notes
    -----
    * Each label is optimized independently.
    * sklearn.metrics.f1_score is used for F1 computation.
    * Ties are broken by selecting the threshold closest to 0.5.
    * If still tied, the lower threshold is selected.
    * Labels with no positive examples in development get threshold 0.5 and a
      warning is issued.
    * Labels where all examples are positive are handled naturally: every
      threshold that predicts all-positive yields perfect F1=1.0 (precision
      and recall are both 1.0 when all ground truth is positive and all
      predictions are positive). The tie-break rule applies among all
      thresholds achieving F1=1.0: closest to 0.5 wins, then lower threshold.
      If min(probs) >= 0.5, then threshold 0.5 itself yields F1=1.0 (distance
      0 to 0.5) and is selected. Otherwise the largest grid value <= min(probs)
      that is closest to 0.5 is selected.
    """
    num_labels = _validate_inputs(probs, labels, label_names)

    if grid is None or len(grid) == 0:
        raise ValueError("grid must contain at least one threshold candidate.")

    grid = np.asarray(grid, dtype=np.float64)
    if np.any(grid < 0.0) or np.any(grid > 1.0):
        raise ValueError("grid thresholds must be within [0, 1].")

    thresholds: Dict[str, float] = {}

    for col in range(num_labels):
        label_name = label_names[col]
        y_true = labels[:, col]
        y_probs = probs[:, col]

        num_positives = int(y_true.sum())

        if num_positives == 0:
            warnings.warn(
                f"Label '{label_name}' has no positive examples in "
                f"development data. Setting threshold to {DEFAULT_THRESHOLD}.",
                UserWarning,
                stacklevel=2,
            )
            thresholds[label_name] = DEFAULT_THRESHOLD
            continue

        best_f1 = -1.0
        best_threshold = DEFAULT_THRESHOLD

        for threshold in grid:
            y_pred = (y_probs >= threshold).astype(np.int64)
            f1 = f1_score(y_true, y_pred, zero_division=0)

            if f1 > best_f1 + 1e-12:
                best_f1 = f1
                best_threshold = float(threshold)
            elif abs(f1 - best_f1) <= 1e-12:
                # Tie: prefer the threshold closest to 0.5.
                dist_new = abs(float(threshold) - DEFAULT_THRESHOLD)
                dist_best = abs(best_threshold - DEFAULT_THRESHOLD)
                if dist_new < dist_best - 1e-12:
                    best_threshold = float(threshold)
                elif abs(dist_new - dist_best) <= 1e-12:
                    # Still tied: prefer the lower threshold.
                    best_threshold = min(best_threshold, float(threshold))

        thresholds[label_name] = best_threshold

    return thresholds


def apply_thresholds(
    probs: np.ndarray,
    thresholds: Dict[str, float],
    label_names: Optional[List[str]] = None,
) -> np.ndarray:
    """Apply per-label thresholds to convert probabilities to binary predictions.

    Parameters
    ----------
    probs : np.ndarray, shape [N, num_labels]
        Probability matrix (sigmoid outputs).
    thresholds : dict[str, float]
        Mapping from label name to threshold value.
    label_names : list of str or None
        Explicit label names for each column of probs, in column order.
        If provided, threshold dictionary keys are matched to label names
        explicitly, preventing silent misalignment when dictionary insertion
        order differs from column order. If None, thresholds are matched to
        columns by insertion order (backward-compatible behavior).

    Returns
    -------
    predictions : np.ndarray, shape [N, num_labels], dtype int
        Binary predictions (0 or 1).

    Notes
    -----
    Column-to-threshold mapping:
      * If label_names is provided: each column i uses thresholds[label_names[i]]
        (KeyError raised if a label name has no threshold).
      * If label_names is None: column i uses the i-th entry of thresholds in
        insertion order (backward compatible, but fragile to dict ordering).

    Every label column must have exactly one threshold.
    """
    if probs.ndim != 2:
        raise ValueError(
            f"probs must be a 2D array. Got probs.ndim={probs.ndim}."
        )

    if probs.shape[1] == 0:
        raise ValueError("probs must have at least one label column.")

    if not isinstance(thresholds, dict) or len(thresholds) == 0:
        raise ValueError("thresholds must be a non-empty dictionary.")

    num_labels = probs.shape[1]

    # Validate threshold values.
    for label_name, threshold in thresholds.items():
        if not isinstance(threshold, (int, float, np.integer, np.floating)):
            raise ValueError(
                f"Threshold for '{label_name}' must be numeric. "
                f"Got {type(threshold).__name__}."
            )
        t = float(threshold)
        if t < 0.0 or t > 1.0:
            raise ValueError(
                f"Threshold for '{label_name}' must be within [0, 1]. "
                f"Got {t}."
            )

    predictions = np.zeros((probs.shape[0], num_labels), dtype=np.int64)

    if label_names is not None:
        if len(label_names) != num_labels:
            raise ValueError(
                f"label_names length {len(label_names)} != number of label "
                f"columns {num_labels}."
            )
        # Explicit name-to-column mapping: deterministic and safe.
        for col, label_name in enumerate(label_names):
            if label_name not in thresholds:
                raise KeyError(
                    f"No threshold provided for label '{label_name}' "
                    f"(column {col}). Provide exactly one threshold per label."
                )
            t = float(thresholds[label_name])
            predictions[:, col] = (probs[:, col] >= t).astype(np.int64)
    else:
        # Backward-compatible: match thresholds to columns by insertion order.
        if len(thresholds) != num_labels:
            raise ValueError(
                f"thresholds has {len(thresholds)} entries but probs has "
                f"{num_labels} label columns. Provide one threshold per label."
            )
        threshold_items = list(thresholds.items())
        for col, (label_name, threshold) in enumerate(threshold_items):
            if col >= num_labels:
                break
            t = float(threshold)
            predictions[:, col] = (probs[:, col] >= t).astype(np.int64)

    return predictions


def save_thresholds(thresholds: Dict[str, float], path: str) -> None:
    """Save thresholds to a JSON file.

    Parameters
    ----------
    thresholds : dict[str, float]
        Mapping from label name to threshold value.
    path : str
        Output file path. Parent directories are created if needed.
    """
    if not isinstance(thresholds, dict) or len(thresholds) == 0:
        raise ValueError("thresholds must be a non-empty dictionary.")

    for label_name, threshold in thresholds.items():
        if not isinstance(threshold, (int, float, np.integer, np.floating)):
            raise ValueError(
                f"Threshold for '{label_name}' must be numeric. "
                f"Got {type(threshold).__name__}."
            )
        t = float(threshold)
        if t < 0.0 or t > 1.0:
            raise ValueError(
                f"Threshold for '{label_name}' must be within [0, 1]. "
                f"Got {t}."
            )

    serializable = {str(k): float(v) for k, v in thresholds.items()}

    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)


def load_thresholds(path: str) -> Dict[str, float]:
    """Load thresholds from a JSON file with validation.

    Parameters
    ----------
    path : str
        Path to the JSON file.

    Returns
    -------
    thresholds : dict[str, float]
        Mapping from label name to threshold value.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the JSON is malformed, missing required fields, or contains
        invalid threshold values.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Thresholds file not found: {path}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in thresholds file '{path}': {exc}") from exc

    if not isinstance(data, dict) or len(data) == 0:
        raise ValueError(
            f"Thresholds file '{path}' must contain a non-empty JSON object."
        )

    thresholds: Dict[str, float] = {}
    for label_name, threshold in data.items():
        if not isinstance(threshold, (int, float)):
            raise ValueError(
                f"Threshold for '{label_name}' must be numeric. "
                f"Got {type(threshold).__name__}."
            )
        t = float(threshold)
        if t < 0.0 or t > 1.0:
            raise ValueError(
                f"Threshold for '{label_name}' must be within [0, 1]. "
                f"Got {t}."
            )
        thresholds[str(label_name)] = t

    return thresholds
