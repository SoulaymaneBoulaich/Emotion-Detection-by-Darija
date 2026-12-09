"""Evaluate frozen DarijaBERT predictions on the external ERD-MA test set."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.models.darija_bert.threshold_tuning import load_thresholds

LABEL_ORDER = ("anger", "disgust", "fear", "joy", "sadness", "surprise")
SEEDS = (42, 43, 44)
ALIGNED_LABELS = ("anger", "joy", "sadness")
EXTERNAL_TO_MODEL = {
    "Angry": "anger",
    "Happy": "joy",
    "Sad": "sadness",
    "Neutral": None,
}
EXPECTED_EMOTION_COUNTS = {
    "Angry": 43,
    "Happy": 63,
    "Sad": 21,
    "Neutral": 29,
}
EXPECTED_SAMPLE_COUNT = 156


class ExternalEvaluationError(ValueError):
    """Raised when external prediction files are incomplete or inconsistent."""


def _read_seed_predictions(path: str, seed: int) -> List[Dict[str, str]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Prediction file for seed {seed} not found: {path}")

    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ExternalEvaluationError(f"Prediction file is empty: {path}")
        rows = list(reader)

    required = {
        "seed",
        "external_sample_id",
        "text",
        "emotion",
        "target_label",
    }
    required.update(f"prob_{label}" for label in LABEL_ORDER)
    required.update(f"pred_{label}" for label in LABEL_ORDER)
    missing = sorted(required - set(reader.fieldnames))
    if missing:
        raise ExternalEvaluationError(
            f"Prediction file for seed {seed} is missing columns: {missing}"
        )
    if not rows:
        raise ExternalEvaluationError(f"Prediction file contains no rows: {path}")

    ids = [row["external_sample_id"].strip() for row in rows]
    if any(not sample_id for sample_id in ids):
        raise ExternalEvaluationError(f"Seed {seed} has an empty sample ID.")
    if len(ids) != len(set(ids)):
        raise ExternalEvaluationError(f"Seed {seed} contains duplicate sample IDs.")

    for row_number, row in enumerate(rows, start=2):
        try:
            row_seed = int(row["seed"])
        except (TypeError, ValueError) as exc:
            raise ExternalEvaluationError(
                f"Invalid seed value at {path}:{row_number}: {row['seed']!r}"
            ) from exc
        if row_seed != seed:
            raise ExternalEvaluationError(
                f"Expected seed {seed} at {path}:{row_number}, got {row_seed}."
            )

        emotion = row["emotion"].strip()
        if emotion not in EXTERNAL_TO_MODEL:
            raise ExternalEvaluationError(
                f"Unexpected external emotion at {path}:{row_number}: {emotion!r}"
            )
        expected_target = EXTERNAL_TO_MODEL[emotion]
        actual_target = row["target_label"].strip()
        if expected_target is None:
            if actual_target not in ("", "NA", "NaN", "nan"):
                raise ExternalEvaluationError(
                    f"Neutral rows must not have a model target at "
                    f"{path}:{row_number}."
                )
        elif actual_target != expected_target:
            raise ExternalEvaluationError(
                f"Unexpected target_label at {path}:{row_number}: "
                f"expected {expected_target!r}, got {actual_target!r}."
            )

        for label in LABEL_ORDER:
            try:
                probability = float(row[f"prob_{label}"])
                prediction = int(row[f"pred_{label}"])
            except (TypeError, ValueError) as exc:
                raise ExternalEvaluationError(
                    f"Invalid probability or prediction at {path}:{row_number}, "
                    f"label {label!r}."
                ) from exc
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ExternalEvaluationError(
                    f"Probability for {label} at {path}:{row_number} "
                    "must be finite and in [0, 1]."
                )
            if prediction not in (0, 1):
                raise ExternalEvaluationError(
                    f"Prediction for {label} at {path}:{row_number} must be 0 or 1."
                )

    return rows


def _arrays(rows: Sequence[Mapping[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
    probabilities = np.asarray(
        [
            [float(row[f"prob_{label}"]) for label in LABEL_ORDER]
            for row in rows
        ],
        dtype=np.float32,
    )
    predictions = np.asarray(
        [
            [int(row[f"pred_{label}"]) for label in LABEL_ORDER]
            for row in rows
        ],
        dtype=np.int64,
    )
    return probabilities, predictions


def _validate_combined_predictions(
    prediction_dir: str,
    rows_by_seed: Mapping[int, Sequence[Mapping[str, str]]],
) -> None:
    path = os.path.join(prediction_dir, "all_seeds_predictions.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Combined prediction file not found: {path}")
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ExternalEvaluationError(f"Combined prediction file is empty: {path}")
        combined_rows = list(reader)

    expected_rows = [
        row for seed in SEEDS for row in rows_by_seed[seed]
    ]
    if len(combined_rows) != len(expected_rows):
        raise ExternalEvaluationError(
            f"Combined file contains {len(combined_rows)} rows; "
            f"the three seed files contain {len(expected_rows)} rows total."
        )
    categorical_fields = (
        "seed",
        "external_sample_id",
        "text",
        "emotion",
        "target_label",
    )
    for index, (actual, expected) in enumerate(
        zip(combined_rows, expected_rows), start=2
    ):
        for field in categorical_fields:
            if actual.get(field, "") != expected.get(field, ""):
                raise ExternalEvaluationError(
                    f"Combined file does not match the per-seed files at "
                    f"{path}:{index} (column {field!r})."
                )
        for label in LABEL_ORDER:
            try:
                combined_probability = float(actual[f"prob_{label}"])
                seed_probability = float(expected[f"prob_{label}"])
                combined_prediction = int(actual[f"pred_{label}"])
                seed_prediction = int(expected[f"pred_{label}"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ExternalEvaluationError(
                    f"Invalid combined prediction at {path}:{index}, "
                    f"label {label!r}."
                ) from exc
            if not math.isclose(
                combined_probability, seed_probability, rel_tol=0.0, abs_tol=1e-7
            ) or combined_prediction != seed_prediction:
                raise ExternalEvaluationError(
                    f"Combined file does not match the per-seed files at "
                    f"{path}:{index} (label {label!r})."
                )


def _evaluate_aligned(
    rows: Sequence[Mapping[str, str]],
    probabilities: np.ndarray,
    predictions: np.ndarray,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    aligned_rows = [row for row in rows if row["emotion"] != "Neutral"]
    aligned_indices = [
        index for index, row in enumerate(rows) if row["emotion"] != "Neutral"
    ]
    aligned_probabilities = probabilities[aligned_indices]
    aligned_predictions = predictions[aligned_indices]
    gold_labels = np.asarray(
        [EXTERNAL_TO_MODEL[row["emotion"]] for row in aligned_rows]
    )
    y_true = np.column_stack(
        [gold_labels == label for label in ALIGNED_LABELS]
    ).astype(np.int64)
    column_indices = [LABEL_ORDER.index(label) for label in ALIGNED_LABELS]
    y_threshold = aligned_predictions[:, column_indices]

    threshold_per_label: Dict[str, Dict[str, float | int]] = {}
    threshold_confusions: Dict[str, List[List[int]]] = {}
    for index, label in enumerate(ALIGNED_LABELS):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true[:, index],
            y_threshold[:, index],
            average="binary",
            zero_division=0,
        )
        matrix = confusion_matrix(
            y_true[:, index], y_threshold[:, index], labels=[0, 1]
        )
        tn, fp, fn, tp = (int(value) for value in matrix.ravel())
        threshold_per_label[label] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(y_true[:, index].sum()),
            "one_vs_rest_accuracy": float((tn + tp) / len(aligned_rows)),
        }
        threshold_confusions[label] = matrix.astype(int).tolist()
    threshold_metrics = {
        "seed": seed,
        "n_examples": len(aligned_rows),
        "macro_f1": float(
            np.mean([threshold_per_label[label]["f1"] for label in ALIGNED_LABELS])
        ),
        "micro_f1": float(
            f1_score(y_true, y_threshold, average="micro", zero_division=0)
        ),
        "per_label": threshold_per_label,
        "confusion_matrices_one_vs_rest": threshold_confusions,
    }

    argmax_labels = np.asarray(ALIGNED_LABELS)[
        aligned_probabilities[:, column_indices].argmax(axis=1)
    ]
    argmax_precision, argmax_recall, argmax_f1, argmax_support = (
        precision_recall_fscore_support(
            gold_labels,
            argmax_labels,
            labels=list(ALIGNED_LABELS),
            average=None,
            zero_division=0,
        )
    )
    argmax_matrix = confusion_matrix(
        gold_labels, argmax_labels, labels=list(ALIGNED_LABELS)
    )
    argmax_metrics = {
        "seed": seed,
        "n_examples": len(aligned_rows),
        "accuracy": float(accuracy_score(gold_labels, argmax_labels)),
        "macro_f1": float(np.mean(argmax_f1)),
        "per_label": {
            label: {
                "precision": float(argmax_precision[index]),
                "recall": float(argmax_recall[index]),
                "f1": float(argmax_f1[index]),
                "support": int(argmax_support[index]),
            }
            for index, label in enumerate(ALIGNED_LABELS)
        },
        "confusion_matrix": argmax_matrix.astype(int).tolist(),
    }
    return threshold_metrics, argmax_metrics


def _neutral_metrics(
    rows: Sequence[Mapping[str, str]],
    probabilities: np.ndarray,
    predictions: np.ndarray,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    indices = [
        index for index, row in enumerate(rows) if row["emotion"] == "Neutral"
    ]
    if not indices:
        raise ExternalEvaluationError(f"Seed {seed} has no Neutral examples.")

    neutral_probabilities = probabilities[indices]
    neutral_predictions = predictions[indices]
    per_label = {}
    for index, label in enumerate(LABEL_ORDER):
        values = neutral_probabilities[:, index]
        per_label[label] = {
            "mean_probability": float(np.mean(values)),
            "median_probability": float(np.median(values)),
            "std_probability": float(np.std(values)),
            "minimum_probability": float(np.min(values)),
            "q25_probability": float(np.quantile(values, 0.25)),
            "q75_probability": float(np.quantile(values, 0.75)),
            "maximum_probability": float(np.max(values)),
            "activation_count": int(neutral_predictions[:, index].sum()),
            "activation_rate": float(neutral_predictions[:, index].mean()),
        }

    any_activation = np.any(neutral_predictions == 1, axis=1)
    primary_indices = [LABEL_ORDER.index(label) for label in ALIGNED_LABELS]
    primary_activation = np.any(
        neutral_predictions[:, primary_indices] == 1, axis=1
    )
    metrics = {
        "seed": seed,
        "n_neutral": len(indices),
        "no_emotions_count": int(np.count_nonzero(~any_activation)),
        "no_emotions_percentage": float(np.mean(~any_activation) * 100.0),
        "at_least_one_aligned_count": int(np.count_nonzero(primary_activation)),
        "at_least_one_aligned_percentage": float(
            np.mean(primary_activation) * 100.0
        ),
        "per_label": per_label,
    }
    return metrics, {
        "probabilities": neutral_probabilities,
        "predictions": neutral_predictions,
    }


def _summary(
    records: Sequence[Mapping[str, Any]],
    value_getter,
) -> Dict[str, Dict[str, float]]:
    output: Dict[str, Dict[str, float]] = {}
    for key in value_getter(records[0]):
        values = np.asarray([value_getter(record)[key] for record in records], dtype=float)
        output[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
        }
    return output


def _aggregate_metrics(
    threshold_metrics: Sequence[Mapping[str, Any]],
    argmax_metrics: Sequence[Mapping[str, Any]],
    neutral_metrics: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    threshold_summary: Dict[str, Any] = {
        "macro_f1": _summary(threshold_metrics, lambda item: {"value": item["macro_f1"]})[
            "value"
        ],
        "micro_f1": _summary(threshold_metrics, lambda item: {"value": item["micro_f1"]})[
            "value"
        ],
        "per_label": {},
    }
    argmax_summary: Dict[str, Any] = {
        "accuracy": _summary(argmax_metrics, lambda item: {"value": item["accuracy"]})[
            "value"
        ],
        "macro_f1": _summary(argmax_metrics, lambda item: {"value": item["macro_f1"]})[
            "value"
        ],
        "per_label": {},
    }
    for label in ALIGNED_LABELS:
        threshold_summary["per_label"][label] = _summary(
            [item["per_label"][label] for item in threshold_metrics],
            lambda item: {
                metric: item[metric]
                for metric in ("precision", "recall", "f1", "one_vs_rest_accuracy")
            },
        )
        argmax_summary["per_label"][label] = _summary(
            [item["per_label"][label] for item in argmax_metrics],
            lambda item: {
                metric: item[metric] for metric in ("precision", "recall", "f1")
            },
        )
    neutral_summary = {
        "no_emotions_percentage": _summary(
            neutral_metrics,
            lambda item: {"value": item["no_emotions_percentage"]},
        )["value"],
        "at_least_one_aligned_percentage": _summary(
            neutral_metrics,
            lambda item: {"value": item["at_least_one_aligned_percentage"]},
        )["value"],
        "per_label": {},
    }
    for label in LABEL_ORDER:
        neutral_summary["per_label"][label] = _summary(
            [item["per_label"][label] for item in neutral_metrics],
            lambda item: {
                metric: item[metric]
                for metric in (
                    "mean_probability",
                    "median_probability",
                    "activation_rate",
                )
            },
        )
    return {
        "aggregation": "mean and population standard deviation (ddof=0) across seeds",
        "threshold_based": threshold_summary,
        "three_class_argmax": argmax_summary,
        "neutral": neutral_summary,
    }


def _write_csv(path: str, headers: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(headers))
        writer.writeheader()
        writer.writerows(rows)


def _write_confusion_artifacts(
    output_dir: str,
    threshold_metrics: Sequence[Mapping[str, Any]],
    argmax_metrics: Sequence[Mapping[str, Any]],
) -> None:
    for threshold_record in threshold_metrics:
        seed = int(threshold_record["seed"])
        for label, matrix in threshold_record["confusion_matrices_one_vs_rest"].items():
            path = os.path.join(
                output_dir, f"seed_{seed}_threshold_{label}_confusion.csv"
            )
            _write_csv(
                path,
                ["actual\\predicted", "negative", "positive"],
                [
                    {"actual\\predicted": "negative", "negative": matrix[0][0], "positive": matrix[0][1]},
                    {"actual\\predicted": "positive", "negative": matrix[1][0], "positive": matrix[1][1]},
                ],
            )
    for record in argmax_metrics:
        seed = int(record["seed"])
        matrix = record["confusion_matrix"]
        rows = []
        for index, actual in enumerate(ALIGNED_LABELS):
            row = {"actual\\predicted": actual}
            row.update(
                {predicted: matrix[index][j] for j, predicted in enumerate(ALIGNED_LABELS)}
            )
            rows.append(row)
        _write_csv(
            os.path.join(output_dir, f"seed_{seed}_argmax_confusion.csv"),
            ["actual\\predicted", *ALIGNED_LABELS],
            rows,
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def draw_matrix(axis, matrix, x_labels, y_labels, title, cmap):
        axis.imshow(matrix, interpolation="nearest", cmap=cmap)
        axis.set_xticks(np.arange(len(x_labels)))
        axis.set_xticklabels(x_labels)
        axis.set_yticks(np.arange(len(y_labels)))
        axis.set_yticklabels(y_labels)
        axis.set_title(title)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        midpoint = max(float(np.max(matrix)) / 2.0, 0.5)
        for row_index in range(len(y_labels)):
            for col_index in range(len(x_labels)):
                axis.text(
                    col_index,
                    row_index,
                    str(matrix[row_index][col_index]),
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if matrix[row_index][col_index] > midpoint
                        else "black"
                    ),
                )

    fig, axes = plt.subplots(1, len(argmax_metrics), figsize=(15, 4))
    for axis, record in zip(axes, argmax_metrics):
        draw_matrix(
            axis,
            record["confusion_matrix"],
            ALIGNED_LABELS,
            ALIGNED_LABELS,
            f"Seed {record['seed']} — argmax",
            "Blues",
        )
    fig.tight_layout()
    fig.savefig(
        os.path.join(output_dir, "argmax_confusion_matrices.png"),
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for row_index, label in enumerate(ALIGNED_LABELS):
        for col_index, record in enumerate(threshold_metrics):
            draw_matrix(
                axes[row_index, col_index],
                record["confusion_matrices_one_vs_rest"][label],
                ["negative", "positive"],
                ["negative", "positive"],
                f"{label} — seed {record['seed']}",
                "Greens",
            )
    fig.tight_layout()
    fig.savefig(
        os.path.join(output_dir, "threshold_ovr_confusion_matrices.png"),
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def _write_neutral_artifacts(
    output_dir: str,
    neutral_metrics: Sequence[Mapping[str, Any]],
    neutral_arrays: Mapping[int, Mapping[str, np.ndarray]],
) -> None:
    label_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    for record in neutral_metrics:
        seed = int(record["seed"])
        summary_rows.append(
            {
                "seed": seed,
                "n_neutral": record["n_neutral"],
                "no_emotions_count": record["no_emotions_count"],
                "no_emotions_percentage": record["no_emotions_percentage"],
                "at_least_one_aligned_count": record["at_least_one_aligned_count"],
                "at_least_one_aligned_percentage": record[
                    "at_least_one_aligned_percentage"
                ],
            }
        )
        for label in LABEL_ORDER:
            label_rows.append(
                {"seed": seed, "label": label, **record["per_label"][label]}
            )
    _write_csv(
        os.path.join(output_dir, "neutral_summary_per_seed.csv"),
        list(summary_rows[0].keys()),
        summary_rows,
    )
    _write_csv(
        os.path.join(output_dir, "neutral_per_label_per_seed.csv"),
        list(label_rows[0].keys()),
        label_rows,
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    box_data = []
    box_labels = []
    activation = []
    for seed in SEEDS:
        values = neutral_arrays[seed]["probabilities"]
        for index, label in enumerate(LABEL_ORDER):
            box_data.append(values[:, index])
            box_labels.append(f"{label}\\n{seed}")
        activation.append(
            [
                neutral_arrays[seed]["predictions"][:, index].mean() * 100.0
                for index in range(len(LABEL_ORDER))
            ]
        )
    axes[0].boxplot(box_data, showfliers=True)
    axes[0].set_xticks(np.arange(1, len(box_labels) + 1))
    axes[0].set_xticklabels(box_labels)
    axes[0].set_title("Neutral examples — output probability distributions")
    axes[0].set_ylabel("Probability")
    axes[0].tick_params(axis="x", rotation=55)

    x = np.arange(len(LABEL_ORDER))
    width = 0.24
    for index, seed in enumerate(SEEDS):
        axes[1].bar(
            x + (index - 1) * width,
            activation[index],
            width,
            label=f"Seed {seed}",
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(LABEL_ORDER, rotation=35, ha="right")
    axes[1].set_ylabel("Activation rate (%)")
    axes[1].set_title("Neutral examples — frozen-threshold activation")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(
        os.path.join(output_dir, "neutral_probability_distributions.png"),
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def evaluate_external_predictions(
    prediction_dir: str,
    experiment_dir: str,
    output_dir: str,
    expected_size: Optional[int] = EXPECTED_SAMPLE_COUNT,
    expected_emotion_counts: Optional[Mapping[str, int]] = EXPECTED_EMOTION_COUNTS,
) -> Dict[str, Any]:
    """Evaluate the same external examples per seed and save separate artifacts."""
    if os.path.exists(output_dir) and (
        not os.path.isdir(output_dir) or os.listdir(output_dir)
    ):
        raise ExternalEvaluationError(
            f"Output directory '{output_dir}' already exists and is not empty. "
            "Choose a fresh, empty output directory to preserve existing files."
        )

    threshold_results: List[Dict[str, Any]] = []
    argmax_results: List[Dict[str, Any]] = []
    neutral_results: List[Dict[str, Any]] = []
    neutral_arrays: Dict[int, Dict[str, np.ndarray]] = {}
    reference_ids: Optional[List[str]] = None
    reference_emotions: Optional[List[str]] = None
    reference_texts: Optional[List[str]] = None
    observed_counts: Optional[Dict[str, int]] = None
    rows_by_seed: Dict[int, Sequence[Mapping[str, str]]] = {}

    for seed in SEEDS:
        prediction_path = os.path.join(
            prediction_dir, f"seed_{seed}_predictions.csv"
        )
        rows = _read_seed_predictions(prediction_path, seed)
        rows_by_seed[seed] = rows
        if expected_size is not None and len(rows) != expected_size:
            raise ExternalEvaluationError(
                f"Seed {seed} has {len(rows)} rows; expected {expected_size}."
            )

        ids = [row["external_sample_id"].strip() for row in rows]
        emotions = [row["emotion"].strip() for row in rows]
        texts = [row["text"] for row in rows]
        counts = {emotion: emotions.count(emotion) for emotion in EXTERNAL_TO_MODEL}
        if expected_emotion_counts is not None and counts != dict(
            expected_emotion_counts
        ):
            raise ExternalEvaluationError(
                f"Seed {seed} emotion distribution differs from the expected "
                f"test-set distribution: {counts}."
            )
        if reference_ids is None:
            reference_ids, reference_emotions, reference_texts = ids, emotions, texts
            observed_counts = counts
        elif ids != reference_ids or emotions != reference_emotions or texts != reference_texts:
            raise ExternalEvaluationError(
                f"Seed {seed} does not contain the same examples in the same order."
            )

        probabilities, predictions = _arrays(rows)
        thresholds_path = os.path.join(
            experiment_dir, f"seed_{seed}", "thresholds.json"
        )
        thresholds = load_thresholds(thresholds_path)
        threshold_vector = np.asarray(
            [thresholds[label] for label in LABEL_ORDER], dtype=np.float32
        )
        expected_predictions = (
            probabilities >= threshold_vector[None, :]
        ).astype(np.int64)
        if not np.array_equal(predictions, expected_predictions):
            raise ExternalEvaluationError(
                f"Seed {seed} saved predictions do not match its original "
                "frozen thresholds."
            )

        threshold_metrics, argmax_metrics = _evaluate_aligned(
            rows,
            probabilities,
            predictions,
            seed,
        )
        threshold_results.append(threshold_metrics)
        argmax_results.append(argmax_metrics)
        neutral_metrics, arrays = _neutral_metrics(
            rows, probabilities, predictions, seed
        )
        neutral_results.append(neutral_metrics)
        neutral_arrays[seed] = arrays

    _validate_combined_predictions(prediction_dir, rows_by_seed)
    if observed_counts is None:
        raise ExternalEvaluationError("No external prediction files were loaded.")
    summary = _aggregate_metrics(
        threshold_results, argmax_results, neutral_results
    )

    os.makedirs(output_dir, exist_ok=True)
    threshold_rows = []
    for record in threshold_results:
        for label, metrics in record["per_label"].items():
            threshold_rows.append({"seed": record["seed"], "label": label, **metrics})
    _write_csv(
        os.path.join(output_dir, "threshold_metrics_per_seed.csv"),
        list(threshold_rows[0].keys()),
        threshold_rows,
    )
    argmax_rows = []
    for record in argmax_results:
        for label, metrics in record["per_label"].items():
            argmax_rows.append(
                {
                    "seed": record["seed"],
                    "label": label,
                    "accuracy": record["accuracy"],
                    "macro_f1": record["macro_f1"],
                    **metrics,
                }
            )
    _write_csv(
        os.path.join(output_dir, "argmax_metrics_per_seed.csv"),
        list(argmax_rows[0].keys()),
        argmax_rows,
    )
    _write_csv(
        os.path.join(output_dir, "argmax_summary_per_seed.csv"),
        ["seed", "n_examples", "accuracy", "macro_f1"],
        [
            {
                "seed": item["seed"],
                "n_examples": item["n_examples"],
                "accuracy": item["accuracy"],
                "macro_f1": item["macro_f1"],
            }
            for item in argmax_results
        ],
    )

    _write_confusion_artifacts(output_dir, threshold_results, argmax_results)
    _write_neutral_artifacts(output_dir, neutral_results, neutral_arrays)

    _write_json(
        os.path.join(output_dir, "evaluation_metrics.json"),
        {
            "status": "complete",
            "seeds": list(SEEDS),
            "threshold_based_per_seed": threshold_results,
            "three_class_argmax_per_seed": argmax_results,
            "neutral_per_seed": neutral_results,
            "summary": summary,
        },
    )
    _write_json(
        os.path.join(output_dir, "evaluation_metadata.json"),
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": "FatimahEmadEldin/moroccan-arabic-multimodal-emotion-recognition",
            "split": "test; text transcriptions only",
            "number_of_samples": len(reference_ids or []),
            "valid_transcription_class_counts": observed_counts,
            "excluded_missing_or_empty_transcriptions": 2,
            "label_mapping": EXTERNAL_TO_MODEL,
            "unmapped_neutral_handling": (
                "Neutral examples are excluded from anger/joy/sadness ground-truth "
                "classification metrics and are analyzed separately. They are not "
                "treated as negative examples for every model output."
            ),
            "threshold_method": (
                "Uses each seed's original frozen BRIGHTER development thresholds; "
                "external predictions are checked against the saved thresholds."
            ),
            "argmax_method": (
                "Diagnostic single-class projection: choose the largest probability "
                "among anger, joy, sadness. It is not the model's native multilabel output."
            ),
            "aligned_metric_sample_count_per_seed": sum(
                count for emotion, count in observed_counts.items()
                if EXTERNAL_TO_MODEL[emotion] is not None
            ),
            "neutral_sample_count_per_seed": observed_counts["Neutral"],
            "seeds_are_repeated_runs": True,
            "seed_aggregation": summary["aggregation"],
            "dataset_split_limitation": (
                "The notebook audit reports speaker-disjoint splits but session "
                "overlap across splits, including 4 shared train-test sessions and "
                "3 shared validation-test sessions. It also reports one shared "
                "train-test transcription."
            ),
            "predictions_directory": os.path.abspath(prediction_dir),
            "original_experiment_directory": os.path.abspath(experiment_dir),
        },
    )
    _write_json(os.path.join(output_dir, "metrics_summary.json"), summary)
    _write_summary_csv(os.path.join(output_dir, "metrics_summary.csv"), summary)
    return {
        "status": "complete",
        "output_dir": os.path.abspath(output_dir),
        "summary": summary,
        "emotion_counts": observed_counts,
    }


def _write_json(path: str, value: Mapping[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False)


def _write_summary_csv(path: str, summary: Mapping[str, Any]) -> None:
    rows: List[Dict[str, Any]] = []

    def add_values(approach: str, metric: str, values: Mapping[str, float]) -> None:
        rows.append(
            {
                "approach": approach,
                "metric": metric,
                "mean": values["mean"],
                "std": values["std"],
            }
        )

    threshold = summary["threshold_based"]
    for metric in ("macro_f1", "micro_f1"):
        add_values(f"threshold_based", metric, threshold[metric])
    for label in ALIGNED_LABELS:
        for metric, values in threshold["per_label"][label].items():
            add_values("threshold_based", f"{label}_{metric}", values)

    argmax = summary["three_class_argmax"]
    for metric in ("accuracy", "macro_f1"):
        add_values("three_class_argmax", metric, argmax[metric])
    for label in ALIGNED_LABELS:
        for metric, values in argmax["per_label"][label].items():
            add_values("three_class_argmax", f"{label}_{metric}", values)

    neutral = summary["neutral"]
    for metric in ("no_emotions_percentage", "at_least_one_aligned_percentage"):
        add_values("neutral", metric, neutral[metric])
    for label in LABEL_ORDER:
        for metric, values in neutral["per_label"][label].items():
            add_values("neutral", f"{label}_{metric}", values)
    _write_csv(path, ["approach", "metric", "mean", "std"], rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen external predictions without threshold tuning."
    )
    parser.add_argument(
        "--prediction-dir",
        required=True,
        help="Folder containing seed_42/43/44_predictions.csv.",
    )
    parser.add_argument(
        "--experiment-dir",
        required=True,
        help="Original final_experiment_v1 folder with frozen per-seed thresholds.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Fresh folder for evaluation reports and plots; existing files are preserved.",
    )
    args = parser.parse_args()
    result = evaluate_external_predictions(
        args.prediction_dir, args.experiment_dir, args.output_dir
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
