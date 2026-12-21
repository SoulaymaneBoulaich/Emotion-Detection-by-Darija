"""Run TF-IDF, majority, and three-seed BiLSTM baselines and save evidence."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from typing import Dict, List, Sequence

import numpy as np

from src.evaluation.charts import (
    plot_label_cooccurrence,
    plot_model_f1_comparison,
    plot_single_emotion_confusion,
    plot_training_curves,
)
from src.evaluation.error_analysis import analyze_errors, write_error_report
from src.evaluation.metrics import aggregate_seed_metrics, evaluate_multilabel
from src.models.darija_bert.data import load_split
from src.models.baselines.bilstm import (
    integrated_gradients_attribution,
    predict_bilstm,
    train_bilstm,
)
from src.models.baselines.majority_baseline import MajorityBaseline
from src.models.baselines.tfidf_logreg import fit_tfidf_logreg, predict_tfidf_logreg


LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
TARGET_LABELS = ["anger", "fear", "joy", "sadness"]
DEFAULT_SEEDS = [42, 43, 44]


def _read_ids(data_dir: str, split: str, expected_rows: int) -> List[str]:
    path = os.path.join(data_dir, f"{split}.csv")
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "id" not in reader.fieldnames:
            raise ValueError(f"{path} must have an 'id' column.")
        ids = [row["id"] for row in reader]
    if len(ids) != expected_rows:
        raise ValueError(f"Found {len(ids)} ids but expected {expected_rows} rows in {path}.")
    if any(not sample_id for sample_id in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{path} contains empty or duplicate sample IDs.")
    return ids


def _write_json(path: str, value: object) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)


def run_experiments(
    data_dir: str = "data/raw/ary",
    output_dir: str = "outputs/baselines",
    seeds: Sequence[int] = DEFAULT_SEEDS,
    epochs: int = 10,
    attribution_samples: int = 10,
    device: str | None = None,
) -> Dict[str, object]:
    """Fit the baselines, evaluate on test, and write metrics, plots, and errors."""
    if not seeds:
        raise ValueError("At least one random seed is required.")
    if epochs < 1 or attribution_samples < 0:
        raise ValueError("epochs must be positive and attribution_samples non-negative.")
    os.makedirs(output_dir, exist_ok=True)

    train_texts, y_train = load_split(os.path.join(data_dir, "train.csv"), LABELS)
    dev_texts, y_dev = load_split(os.path.join(data_dir, "dev.csv"), LABELS)
    test_texts, y_test = load_split(os.path.join(data_dir, "test.csv"), LABELS)
    test_ids = _read_ids(data_dir, "test", len(test_texts))

    tfidf = fit_tfidf_logreg(train_texts, y_train)
    tfidf_predictions, _ = predict_tfidf_logreg(tfidf, test_texts)
    tfidf_metrics = evaluate_multilabel(
        y_test, tfidf_predictions, LABELS, TARGET_LABELS
    )

    majority = MajorityBaseline().fit(y_train)
    majority_predictions = majority.predict(len(test_texts))
    majority_metrics = evaluate_multilabel(
        y_test, majority_predictions, LABELS, TARGET_LABELS
    )

    histories = []
    bilstm_metrics = []
    bilstm_runs = []
    selected_run = None
    for seed in seeds:
        run = train_bilstm(
            train_texts,
            y_train,
            dev_texts,
            y_dev,
            LABELS,
            target_labels=TARGET_LABELS,
            seed=int(seed),
            epochs=epochs,
            device=device or ("cuda" if _cuda_available() else "cpu"),
        )
        probabilities = predict_bilstm(
            run["model"],
            run["vocabulary"],
            test_texts,
            device=device or ("cuda" if _cuda_available() else "cpu"),
        )
        predictions = (probabilities >= 0.5).astype(np.int32)
        metrics = evaluate_multilabel(y_test, predictions, LABELS, TARGET_LABELS)
        histories.append(run["history"])
        bilstm_metrics.append(metrics)
        bilstm_runs.append(
            {
                "seed": int(seed),
                "best_epoch": run["best_epoch"],
                "best_dev_macro_f1": run["best_dev_macro_f1"],
                "test_metrics": metrics,
            }
        )
        if selected_run is None or run["best_dev_macro_f1"] > selected_run["best_dev_macro_f1"]:
            selected_run = {**run, "probabilities": probabilities, "predictions": predictions}

    if selected_run is None:
        raise RuntimeError("No BiLSTM seed produced a model.")
    bilstm_aggregate = aggregate_seed_metrics(bilstm_metrics)
    summaries = {
        "tfidf_logreg": aggregate_seed_metrics([tfidf_metrics]),
        "majority": aggregate_seed_metrics([majority_metrics]),
        "bilstm": bilstm_aggregate,
    }

    plot_model_f1_comparison(
        summaries, LABELS, os.path.join(output_dir, "per_emotion_f1.png")
    )
    plot_training_curves(
        histories,
        os.path.join(output_dir, "training_curves.png"),
        seeds=seeds,
    )
    plot_label_cooccurrence(
        y_test,
        selected_run["predictions"],
        LABELS,
        os.path.join(output_dir, "label_cooccurrence.png"),
    )
    plot_single_emotion_confusion(
        y_test,
        selected_run["predictions"],
        LABELS,
        os.path.join(output_dir, "single_emotion_confusion.png"),
    )

    error_analysis = analyze_errors(
        test_texts,
        y_test,
        selected_run["predictions"],
        LABELS,
        sample_ids=test_ids,
    )
    write_error_report(error_analysis, os.path.join(output_dir, "bilstm_errors.csv"))
    _write_json(
        os.path.join(output_dir, "error_groups.json"),
        error_analysis["by_cause"],
    )

    attribution_records = []
    errors = error_analysis["errors"]
    sample_count = min(attribution_samples, len(errors))
    selected_errors = random.Random(42).sample(errors, sample_count)
    for error in selected_errors:
        sample_index = test_ids.index(error["sample_id"])
        wrong_labels = [
            label
            for label in error["false_negative_labels"].split("|")
            + error["false_positive_labels"].split("|")
            if label
        ]
        if not wrong_labels:
            continue
        explained_label = wrong_labels[0]
        attributions = integrated_gradients_attribution(
            selected_run["model"],
            selected_run["vocabulary"],
            test_texts[sample_index],
            LABELS.index(explained_label),
            device=device or ("cuda" if _cuda_available() else "cpu"),
        )
        attribution_records.append(
            {
                "sample_id": test_ids[sample_index],
                "label": explained_label,
                "attributions": attributions,
            }
        )

    artifacts = {
        "seed_metrics": {
            "tfidf_logreg": [tfidf_metrics],
            "majority": [majority_metrics],
            "bilstm": bilstm_runs,
        },
        "aggregates": summaries,
        "error_analysis": {
            "n_errors": error_analysis["n_errors"],
            "cause_counts": error_analysis["cause_counts"],
            "by_cause": error_analysis["by_cause"],
        },
        "integrated_gradients": attribution_records,
    }
    _write_json(os.path.join(output_dir, "metrics.json"), artifacts)
    _write_json(os.path.join(output_dir, "training_history.json"), histories)

    with open(os.path.join(output_dir, "test_predictions.csv"), "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "model"] + LABELS)
        for model_name, predictions in (
            ("tfidf_logreg", tfidf_predictions),
            ("majority", majority_predictions),
            ("bilstm_best_dev_seed", selected_run["predictions"]),
        ):
            for sample_id, row in zip(test_ids, predictions):
                writer.writerow([sample_id, model_name] + row.astype(int).tolist())

    return artifacts


def _cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/raw/ary")
    parser.add_argument("--output-dir", default="outputs/baselines")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--attribution-samples", type=int, default=10)
    parser.add_argument("--device", default=None, help="PyTorch device, e.g. cpu or cuda")
    args = parser.parse_args()
    run_experiments(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seeds=args.seeds,
        epochs=args.epochs,
        attribution_samples=args.attribution_samples,
        device=args.device,
    )
    print(f"Baseline experiment outputs written to {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
