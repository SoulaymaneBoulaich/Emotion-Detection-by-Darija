"""Error inspection and lightweight, transparent cause heuristics."""

from __future__ import annotations

import csv
import os
import re
from collections import Counter
from typing import Dict, Sequence

import numpy as np


_ARABIC = re.compile(r"[\u0600-\u06ff]")
_LATIN = re.compile(r"[A-Za-z]")
_ELONGATION = re.compile(r"([^\W\d_])\1{2,}", flags=re.IGNORECASE)
_SARCASM_MARKER = re.compile(
    r"(?<!\w)(?:واو|ايوا|آه|yeah\s+right|sure|lol|هاها|ه{3,})(?!\w)",
    flags=re.IGNORECASE,
)


def infer_error_cause(text: str, gold_labels: Sequence[str]) -> str:
    """Assign a heuristic cause; ambiguous cases should still be manually reviewed."""
    lowered = str(text).lower()
    if _ARABIC.search(lowered) and _LATIN.search(lowered):
        return "code_switching"
    if _SARCASM_MARKER.search(lowered):
        return "possible_sarcasm"
    if _ELONGATION.search(lowered):
        return "spelling_variation"
    if len(gold_labels) > 1:
        return "multiple_gold_labels"
    return "other_or_needs_manual_review"


def analyze_errors(
    texts: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[str],
    sample_ids: Sequence[str] | None = None,
) -> Dict[str, object]:
    """Return one record per misclassified text plus grouped cause counts."""
    truth = np.asarray(y_true, dtype=np.int32)
    prediction = np.asarray(y_pred, dtype=np.int32)
    if truth.shape != prediction.shape or truth.shape != (len(texts), len(labels)):
        raise ValueError("texts, y_true, and y_pred have incompatible shapes.")
    if sample_ids is not None and len(sample_ids) != len(texts):
        raise ValueError("sample_ids must match the number of texts.")

    errors = []
    for index, (gold, predicted) in enumerate(zip(truth, prediction)):
        if np.array_equal(gold, predicted):
            continue
        gold_names = [label for label, value in zip(labels, gold) if value]
        predicted_names = [
            label for label, value in zip(labels, predicted) if value
        ]
        errors.append(
            {
                "sample_id": sample_ids[index] if sample_ids is not None else str(index),
                "text": str(texts[index]),
                "gold_labels": "|".join(gold_names),
                "predicted_labels": "|".join(predicted_names),
                "false_negative_labels": "|".join(
                    label for label, actual, guess in zip(labels, gold, predicted)
                    if actual and not guess
                ),
                "false_positive_labels": "|".join(
                    label for label, actual, guess in zip(labels, gold, predicted)
                    if guess and not actual
                ),
                "cause": infer_error_cause(str(texts[index]), gold_names),
            }
        )
    grouped = {}
    for error in errors:
        grouped.setdefault(error["cause"], []).append(error)
    return {
        "errors": errors,
        "cause_counts": dict(Counter(error["cause"] for error in errors)),
        "by_cause": grouped,
        "n_errors": len(errors),
    }


def write_error_report(analysis: Dict[str, object], output_path: str) -> None:
    """Write all misclassified examples as an editable CSV for manual review."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fieldnames = [
        "sample_id",
        "text",
        "gold_labels",
        "predicted_labels",
        "false_negative_labels",
        "false_positive_labels",
        "cause",
    ]
    with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(analysis["errors"])