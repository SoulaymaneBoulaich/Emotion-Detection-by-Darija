"""Plot helpers for the multi-label baseline experiment."""

from __future__ import annotations

import os
from typing import Dict, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_figure(
    fig: plt.Figure, output_path: str, tight_layout: bool = True
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    if tight_layout:
        fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_per_emotion_f1(
    aggregate_metrics: Mapping[str, object],
    labels: Sequence[str],
    output_path: str,
) -> None:
    """Plot per-emotion seed-mean F1 with one-standard-deviation error bars."""
    per_emotion = aggregate_metrics["per_emotion"]
    means = [per_emotion[label]["f1"]["mean"] for label in labels]
    errors = [per_emotion[label]["f1"]["std"] for label in labels]
    fig, axis = plt.subplots(figsize=(9, 4.8))
    bars = axis.bar(labels, means, yerr=errors, capsize=4, color="#4c78a8")
    axis.set_ylim(0, 1)
    axis.set_ylabel("F1")
    axis.set_title("Per-emotion F1 (mean ± standard deviation)")
    axis.bar_label(bars, fmt="%.2f", padding=3)
    _save_figure(fig, output_path)


def plot_model_f1_comparison(
    model_aggregates: Mapping[str, Mapping[str, object]],
    labels: Sequence[str],
    output_path: str,
) -> None:
    """Compare per-emotion mean F1 for each evaluated baseline."""
    model_names = list(model_aggregates)
    if not model_names:
        raise ValueError("At least one model aggregate is required.")
    x = np.arange(len(labels))
    width = 0.8 / len(model_names)
    fig, axis = plt.subplots(figsize=(max(9, len(labels) * 1.4), 5))
    for model_index, model_name in enumerate(model_names):
        per_emotion = model_aggregates[model_name]["per_emotion"]
        means = [per_emotion[label]["f1"]["mean"] for label in labels]
        errors = [per_emotion[label]["f1"]["std"] for label in labels]
        positions = x - 0.4 + width / 2 + model_index * width
        axis.bar(
            positions,
            means,
            width,
            yerr=errors,
            capsize=3,
            label=model_name,
        )
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 1)
    axis.set_ylabel("F1")
    axis.set_title("Per-emotion F1 by baseline (mean ± standard deviation)")
    axis.legend()
    _save_figure(fig, output_path)


def plot_training_curves(
    histories: Sequence[Sequence[Mapping]],
    output_path: str,
    seeds: Sequence[int] | None = None,
) -> None:
    """Plot training loss and development macro-F1 for each random seed."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for index, history in enumerate(histories):
        epochs = [int(row["epoch"]) for row in history]
        seed_label = f"seed {seeds[index]}" if seeds is not None else f"seed {index + 1}"
        axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label=seed_label)
        axes[1].plot(epochs, [row["dev_macro_f1"] for row in history], marker="o", label=seed_label)
    axes[0].set_title("Training loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE loss")
    axes[1].set_title("Development target macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0, 1)
    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.25)
    _save_figure(fig, output_path)


def plot_label_cooccurrence(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[str],
    output_path: str,
) -> None:
    """Compare gold and predicted pairwise label co-occurrence counts."""
    truth = np.asarray(y_true, dtype=np.int32)
    prediction = np.asarray(y_pred, dtype=np.int32)
    if truth.shape != prediction.shape or truth.ndim != 2 or truth.shape[1] != len(labels):
        raise ValueError("y_true and y_pred must be matching [N, labels] arrays.")
    matrices = (truth.T @ truth, prediction.T @ prediction)
    upper = max(1, int(max(matrix.max(initial=0) for matrix in matrices)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, matrix, title in zip(axes, matrices, ("Gold labels", "Predicted labels")):
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=upper)
        axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        axis.set_yticks(range(len(labels)), labels)
        axis.set_title(title)
        for row in range(len(labels)):
            for column in range(len(labels)):
                axis.text(column, row, str(int(matrix[row, column])), ha="center", va="center", fontsize=8)
    fig.subplots_adjust(left=0.1, right=0.85, bottom=0.2, top=0.82, wspace=0.38)
    colorbar_axis = fig.add_axes([0.88, 0.2, 0.025, 0.62])
    fig.colorbar(image, cax=colorbar_axis, label="Texts containing both labels")
    fig.suptitle("Label co-occurrence")
    _save_figure(fig, output_path, tight_layout=False)


def plot_single_emotion_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[str],
    output_path: str,
) -> None:
    """Plot a multiclass confusion matrix restricted to single-emotion texts."""
    truth = np.asarray(y_true, dtype=np.int32)
    prediction = np.asarray(y_pred, dtype=np.int32)
    if truth.shape != prediction.shape or truth.ndim != 2 or truth.shape[1] != len(labels):
        raise ValueError("y_true and y_pred must be matching [N, labels] arrays.")
    single_mask = truth.sum(axis=1) == 1
    if not single_mask.any():
        raise ValueError("No single-emotion gold examples are available.")
    class_names = list(labels) + ["none/multiple"]
    gold_class = truth[single_mask].argmax(axis=1)
    predicted_rows = prediction[single_mask]
    predicted_class = np.full(len(predicted_rows), len(labels), dtype=np.int32)
    exactly_one = predicted_rows.sum(axis=1) == 1
    predicted_class[exactly_one] = predicted_rows[exactly_one].argmax(axis=1)
    matrix = np.zeros((len(labels), len(class_names)), dtype=np.int64)
    np.add.at(matrix, (gold_class, predicted_class), 1)
    fig, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("Predicted emotion")
    axis.set_ylabel("Gold emotion (single-label examples)")
    axis.set_title("Confusion matrix on single-emotion texts")
    for row in range(len(labels)):
        for column in range(len(class_names)):
            axis.text(column, row, str(int(matrix[row, column])), ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axis, label="Number of texts")
    _save_figure(fig, output_path)