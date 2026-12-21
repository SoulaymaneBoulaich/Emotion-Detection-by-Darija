import csv
import json
import os

import numpy as np
import pytest

from src.models.darija_bert import external_evaluation as evaluation

LABEL_ORDER = evaluation.LABEL_ORDER


EMOTIONS = ["Angry", "Angry", "Happy", "Happy", "Sad", "Sad", "Neutral", "Neutral"]


def _probabilities_for_emotion(emotion, index):
    values = np.full(len(LABEL_ORDER), 0.1, dtype=np.float32)
    if emotion == "Angry":
        values[0] = 0.9 if index == 0 else 0.2
        values[3] = 0.7 if index == 1 else 0.1
    elif emotion == "Happy":
        values[3] = 0.8 if index == 2 else 0.3
        values[0] = 0.6 if index == 3 else 0.1
    elif emotion == "Sad":
        values[4] = 0.9 if index == 4 else 0.4
    else:
        values = np.asarray([0.6, 0.2, 0.7, 0.4, 0.3, 0.8], dtype=np.float32)
        if index == 7:
            values = np.asarray([0.1, 0.2, 0.1, 0.3, 0.4, 0.2], dtype=np.float32)
    return values


def _write_inputs(root, mismatch=False):
    prediction_dir = root / "predictions"
    experiment_dir = root / "experiment"
    prediction_dir.mkdir()
    thresholds = {label: 0.5 for label in LABEL_ORDER}
    combined_rows = []
    for seed in evaluation.SEEDS:
        seed_dir = experiment_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True)
        (seed_dir / "thresholds.json").write_text(
            json.dumps(thresholds), encoding="utf-8"
        )
        path = prediction_dir / f"seed_{seed}_predictions.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            fields = [
                "seed",
                "external_sample_id",
                "text",
                "emotion",
                "target_label",
            ]
            fields += [f"prob_{label}" for label in LABEL_ORDER]
            fields += [f"pred_{label}" for label in LABEL_ORDER]
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for index, emotion in enumerate(EMOTIONS):
                probabilities = _probabilities_for_emotion(emotion, index)
                predictions = (probabilities >= 0.5).astype(int)
                if mismatch and seed == 44 and index == 0:
                    predictions[0] = 0
                target = {
                    "Angry": "anger",
                    "Happy": "joy",
                    "Sad": "sadness",
                    "Neutral": "",
                }[emotion]
                row = {
                    "seed": seed,
                    "external_sample_id": f"sample_{index}",
                    "text": f"example {index}",
                    "emotion": emotion,
                    "target_label": target,
                }
                row.update(
                    {
                        f"prob_{label}": float(probabilities[col])
                        for col, label in enumerate(LABEL_ORDER)
                    }
                )
                row.update(
                    {
                        f"pred_{label}": int(predictions[col])
                        for col, label in enumerate(LABEL_ORDER)
                    }
                )
                writer.writerow(row)
                combined_rows.append(row)
    with (prediction_dir / "all_seeds_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(combined_rows[0].keys()))
        writer.writeheader()
        writer.writerows(combined_rows)
    return prediction_dir, experiment_dir


def test_evaluator_writes_per_seed_artifacts_and_separate_neutral_metrics(tmp_path):
    prediction_dir, experiment_dir = _write_inputs(tmp_path)
    output_dir = tmp_path / "evaluation"

    result = evaluation.evaluate_external_predictions(
        str(prediction_dir),
        str(experiment_dir),
        str(output_dir),
        expected_size=8,
        expected_emotion_counts={
            "Angry": 2,
            "Happy": 2,
            "Sad": 2,
            "Neutral": 2,
        },
    )

    assert result["status"] == "complete"
    assert result["emotion_counts"]["Neutral"] == 2
    expected_artifacts = {
        "evaluation_metrics.json",
        "evaluation_metadata.json",
        "metrics_summary.json",
        "metrics_summary.csv",
        "threshold_metrics_per_seed.csv",
        "argmax_metrics_per_seed.csv",
        "seed_42_argmax_confusion.csv",
        "seed_43_threshold_anger_confusion.csv",
        "neutral_per_label_per_seed.csv",
        "neutral_summary_per_seed.csv",
        "argmax_confusion_matrices.png",
        "threshold_ovr_confusion_matrices.png",
        "neutral_probability_distributions.png",
    }
    assert expected_artifacts.issubset(set(os.listdir(output_dir)))

    metrics = json.loads(
        (output_dir / "evaluation_metrics.json").read_text(encoding="utf-8")
    )
    assert [item["seed"] for item in metrics["threshold_based_per_seed"]] == [
        42,
        43,
        44,
    ]
    assert all(item["n_examples"] == 6 for item in metrics["threshold_based_per_seed"])
    assert metrics["threshold_based_per_seed"][0]["per_label"]["anger"]["support"] == 2
    assert list(
        metrics["threshold_based_per_seed"][0]["per_label"].keys()
    ) == ["anger", "joy", "sadness"]
    assert metrics["neutral_per_seed"][0]["n_neutral"] == 2
    assert metrics["neutral_per_seed"][0]["per_label"]["fear"][
        "activation_rate"
    ] == 0.5
    metadata = json.loads(
        (output_dir / "evaluation_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["seeds_are_repeated_runs"] is True
    assert "not the model's native multilabel" in metadata["argmax_method"]


def test_threshold_predictions_must_match_saved_frozen_thresholds(tmp_path):
    prediction_dir, experiment_dir = _write_inputs(tmp_path, mismatch=True)

    with pytest.raises(evaluation.ExternalEvaluationError, match="frozen thresholds"):
        evaluation.evaluate_external_predictions(
            str(prediction_dir),
            str(experiment_dir),
            str(tmp_path / "new-output"),
            expected_size=8,
            expected_emotion_counts={
                "Angry": 2,
                "Happy": 2,
                "Sad": 2,
                "Neutral": 2,
            },
        )
    assert not (tmp_path / "new-output").exists()


def test_non_empty_output_is_refused_without_modifying_existing_files(tmp_path):
    prediction_dir, experiment_dir = _write_inputs(tmp_path)
    output_dir = tmp_path / "existing"
    output_dir.mkdir()
    sentinel = output_dir / "keep.txt"
    sentinel.write_text("unchanged", encoding="utf-8")

    with pytest.raises(evaluation.ExternalEvaluationError, match="fresh, empty"):
        evaluation.evaluate_external_predictions(
            str(prediction_dir),
            str(experiment_dir),
            str(output_dir),
            expected_size=8,
            expected_emotion_counts={
                "Angry": 2,
                "Happy": 2,
                "Sad": 2,
                "Neutral": 2,
            },
        )
    assert sentinel.read_text(encoding="utf-8") == "unchanged"
    assert list(output_dir.iterdir()) == [sentinel]


def test_missing_seed_predictions_are_not_reported_as_complete(tmp_path):
    prediction_dir, experiment_dir = _write_inputs(tmp_path)
    (prediction_dir / "seed_44_predictions.csv").unlink()

    with pytest.raises(FileNotFoundError, match="seed 44"):
        evaluation.evaluate_external_predictions(
            str(prediction_dir),
            str(experiment_dir),
            str(tmp_path / "output"),
            expected_size=8,
            expected_emotion_counts={
                "Angry": 2,
                "Happy": 2,
                "Sad": 2,
                "Neutral": 2,
            },
        )


def test_sample_ids_must_match_across_seeds(tmp_path):
    prediction_dir, experiment_dir = _write_inputs(tmp_path)
    path = prediction_dir / "seed_43_predictions.csv"
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
        fields = rows[0].keys()
    rows[0]["external_sample_id"] = "different_sample"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(evaluation.ExternalEvaluationError, match="same examples"):
        evaluation.evaluate_external_predictions(
            str(prediction_dir),
            str(experiment_dir),
            str(tmp_path / "output"),
            expected_size=8,
            expected_emotion_counts={
                "Angry": 2,
                "Happy": 2,
                "Sad": 2,
                "Neutral": 2,
            },
        )


def test_seed_aggregation_reports_mean_and_population_standard_deviation():
    def argmax_record(accuracy, macro_f1, value):
        return {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "per_label": {
                label: {"precision": value, "recall": value, "f1": value}
                for label in evaluation.ALIGNED_LABELS
            },
        }

    summary = evaluation._aggregate_metrics(
        [
            {"macro_f1": 0.0, "micro_f1": 0.1, "per_label": {"anger": {
                "precision": 0.0, "recall": 0.0, "f1": 0.0,
                "one_vs_rest_accuracy": 0.2,
            }, "joy": {
                "precision": 0.0, "recall": 0.0, "f1": 0.0,
                "one_vs_rest_accuracy": 0.2,
            }, "sadness": {
                "precision": 0.0, "recall": 0.0, "f1": 0.0,
                "one_vs_rest_accuracy": 0.2,
            }}},
            {"macro_f1": 0.5, "micro_f1": 0.4, "per_label": {"anger": {
                "precision": 0.5, "recall": 0.5, "f1": 0.5,
                "one_vs_rest_accuracy": 0.6,
            }, "joy": {
                "precision": 0.5, "recall": 0.5, "f1": 0.5,
                "one_vs_rest_accuracy": 0.6,
            }, "sadness": {
                "precision": 0.5, "recall": 0.5, "f1": 0.5,
                "one_vs_rest_accuracy": 0.6,
            }}},
            {"macro_f1": 1.0, "micro_f1": 0.7, "per_label": {"anger": {
                "precision": 1.0, "recall": 1.0, "f1": 1.0,
                "one_vs_rest_accuracy": 1.0,
            }, "joy": {
                "precision": 1.0, "recall": 1.0, "f1": 1.0,
                "one_vs_rest_accuracy": 1.0,
            }, "sadness": {
                "precision": 1.0, "recall": 1.0, "f1": 1.0,
                "one_vs_rest_accuracy": 1.0,
            }}},
        ],
        [
            argmax_record(0.2, 0.1, 0.1),
            argmax_record(0.4, 0.3, 0.3),
            argmax_record(0.6, 0.5, 0.5),
        ],
        [
            {"no_emotions_percentage": 10.0, "at_least_one_aligned_percentage": 20.0,
             "per_label": {label: {"mean_probability": 0.1, "median_probability": 0.1,
                                   "activation_rate": 0.0} for label in LABEL_ORDER}},
            {"no_emotions_percentage": 20.0, "at_least_one_aligned_percentage": 30.0,
             "per_label": {label: {"mean_probability": 0.2, "median_probability": 0.2,
                                   "activation_rate": 0.5} for label in LABEL_ORDER}},
            {"no_emotions_percentage": 30.0, "at_least_one_aligned_percentage": 40.0,
             "per_label": {label: {"mean_probability": 0.3, "median_probability": 0.3,
                                   "activation_rate": 1.0} for label in LABEL_ORDER}},
        ],
    )
    assert summary["threshold_based"]["macro_f1"]["mean"] == pytest.approx(0.5)
    assert summary["threshold_based"]["macro_f1"]["std"] == pytest.approx(
        np.sqrt(1 / 6)
    )
    assert summary["three_class_argmax"]["accuracy"]["mean"] == pytest.approx(0.4)
    assert summary["neutral"]["no_emotions_percentage"]["mean"] == pytest.approx(20.0)
    assert summary["neutral"]["no_emotions_percentage"]["std"] == pytest.approx(
        np.sqrt(200 / 3)
    )
