"""Recompute and validate the final five-model comparison from saved artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np

from src.evaluation.metrics import evaluate_multilabel


LABELS = ("anger", "disgust", "fear", "joy", "sadness", "surprise")
TARGET_LABELS = ("anger", "fear", "joy", "sadness")
SEEDS = (42, 43, 44)

MODEL_NAMES = {
    "majority": "Majority",
    "tfidf_logreg": "TF-IDF + LR",
    "bilstm": "BiLSTM",
    "darijabert": "DarijaBERT",
    "xlmr": "XLM-RoBERTa",
}


@dataclass
class SavedRun:
    model: str
    seed: int | None
    sample_ids: List[str]
    truth: np.ndarray
    predictions: np.ndarray
    metrics: Dict[str, object]


def _read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _read_json(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return value


def _binary_matrix(
    rows: Sequence[Mapping[str, str]], columns: Sequence[str], path: Path
) -> np.ndarray:
    try:
        values = np.asarray(
            [[int(row[column]) for column in columns] for row in rows],
            dtype=np.int32,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"{path} contains missing or non-integer label values."
        ) from error
    if values.ndim != 2 or not np.isin(values, [0, 1]).all():
        raise ValueError(f"{path} labels must be binary.")
    return values


def _check_ids(sample_ids: Sequence[str], path: Path) -> None:
    if not sample_ids or any(not sample_id for sample_id in sample_ids):
        raise ValueError(f"{path} contains an empty sample ID or no rows.")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError(f"{path} contains duplicate sample IDs.")


def _measure(
    model: str,
    seed: int | None,
    sample_ids: List[str],
    truth: np.ndarray,
    predictions: np.ndarray,
) -> SavedRun:
    metrics = evaluate_multilabel(
        truth, predictions, LABELS, target_labels=TARGET_LABELS
    )
    metrics["exact_match"] = float(np.all(truth == predictions, axis=1).mean())
    metrics["hamming_loss"] = float(np.not_equal(truth, predictions).mean())
    metrics["errors"] = int(np.any(truth != predictions, axis=1).sum())
    return SavedRun(model, seed, sample_ids, truth, predictions, metrics)


def _assert_close(actual: float, expected: float, context: str) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(
            f"{context} mismatch: recomputed {actual:.12g}, supplied {expected:.12g}."
        )


def _compare_recorded_metrics(
    computed: Mapping[str, object],
    saved: Mapping[str, object],
    context: str,
) -> None:
    if "primary_target_macro_f1" in saved:
        macro = float(saved["primary_target_macro_f1"])
        micro = float(saved["six_label_micro_f1"])
        per_label = saved["per_label"]
    else:
        macro = float(saved["macro_f1"])
        micro = float(saved["micro_f1"])
        per_label = saved["per_emotion"]

    _assert_close(float(computed["macro_f1"]), macro, f"{context} target macro-F1")
    _assert_close(float(computed["micro_f1"]), micro, f"{context} micro-F1")
    for label in LABELS:
        for metric in ("precision", "recall", "f1"):
            _assert_close(
                float(computed["per_emotion"][label][metric]),
                float(per_label[label][metric]),
                f"{context} {label} {metric}",
            )
    if "hamming_loss" in saved:
        _assert_close(
            float(computed["hamming_loss"]),
            float(saved["hamming_loss"]),
            f"{context} hamming loss",
        )
    if "exact_match_ratio" in saved:
        _assert_close(
            float(computed["exact_match"]),
            float(saved["exact_match_ratio"]),
            f"{context} exact match",
        )


def _load_gold(root: Path) -> tuple[List[str], np.ndarray]:
    path = root / "data" / "raw" / "ary" / "test.csv"
    rows = _read_rows(path)
    sample_ids = [row.get("id", "") for row in rows]
    _check_ids(sample_ids, path)
    truth = _binary_matrix(rows, LABELS, path)
    if len(rows) != 812:
        raise ValueError(f"{path} must contain the saved 812-example test split.")
    return sample_ids, truth


def _load_baseline_runs(
    root: Path, gold_by_id: Mapping[str, np.ndarray]
) -> Dict[str, SavedRun]:
    path = root / "outputs" / "colab_baselines" / "test_predictions.csv"
    rows = _read_rows(path)
    grouped: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row.get("model", ""), []).append(row)

    expected_models = {"majority", "tfidf_logreg", "bilstm_best_dev_seed"}
    if set(grouped) != expected_models:
        raise ValueError(f"{path} must contain exactly {sorted(expected_models)}.")

    result = {}
    for source_name, model in (
        ("majority", "majority"),
        ("tfidf_logreg", "tfidf_logreg"),
        ("bilstm_best_dev_seed", "bilstm"),
    ):
        model_rows = grouped[source_name]
        sample_ids = [row.get("id", "") for row in model_rows]
        _check_ids(sample_ids, path)
        if sample_ids != list(gold_by_id):
            raise ValueError(
                f"{path} {source_name} IDs/order differ from the BRIGHTER test split."
            )
        truth = np.asarray([gold_by_id[sample_id] for sample_id in sample_ids])
        predictions = _binary_matrix(model_rows, LABELS, path)
        result[model] = _measure(model, None, sample_ids, truth, predictions)
    return result


def _load_transformer_run(
    root: Path,
    model: str,
    seed: int,
    gold_ids: Sequence[str],
    gold_by_id: Mapping[str, np.ndarray],
) -> SavedRun:
    folder = (
        root / "outputs" / "darija_bert" / "final_experiment_v1" / f"seed_{seed}"
        if model == "darijabert"
        else root / "outputs" / "xlmr_colab" / f"seed_{seed}"
    )
    path = folder / "test_predictions.csv"
    rows = _read_rows(path)
    sample_ids = [row.get("sample_id", "") for row in rows]
    _check_ids(sample_ids, path)
    if sample_ids != list(gold_ids):
        raise ValueError(f"{path} IDs/order differ from the BRIGHTER test split.")

    truth = _binary_matrix(
        rows, [f"true_{label}" for label in LABELS], path
    )
    expected_truth = np.asarray([gold_by_id[sample_id] for sample_id in sample_ids])
    if not np.array_equal(truth, expected_truth):
        raise ValueError(f"{path} gold labels differ from the BRIGHTER test split.")
    predictions = _binary_matrix(
        rows, [f"pred_{label}" for label in LABELS], path
    )
    try:
        probabilities = np.asarray(
            [[float(row[f"prob_{label}"]) for label in LABELS] for row in rows],
            dtype=float,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path} contains invalid saved probabilities.") from error
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError(f"{path} probabilities must be finite values in [0, 1].")

    threshold_path = folder / "thresholds.json"
    thresholds = _read_json(threshold_path)
    if set(thresholds) != set(LABELS):
        raise ValueError(f"{threshold_path} must contain one threshold per label.")
    threshold_vector = np.asarray([float(thresholds[label]) for label in LABELS])
    if not np.isfinite(threshold_vector).all() or np.any(
        (threshold_vector < 0.0) | (threshold_vector > 1.0)
    ):
        raise ValueError(f"{threshold_path} thresholds must be finite values in [0, 1].")
    if not np.array_equal(
        predictions, (probabilities >= threshold_vector).astype(np.int32)
    ):
        raise ValueError(f"{path} predictions do not match the saved thresholds.")
    return _measure(model, seed, sample_ids, truth, predictions)


def _metric_value(
    record: Mapping[str, object], name: str, label: str | None = None
) -> float:
    if "test_metrics" in record:
        record = record["test_metrics"]
    if "primary_target_macro_f1" in record:
        key = {
            "macro_f1": "primary_target_macro_f1",
            "micro_f1": "six_label_micro_f1",
        }.get(name, name)
        if label is None:
            return float(record[key])
        return float(record["per_label"][label][name])
    if label is None:
        return float(record[name])
    return float(record["per_emotion"][label][name])


def _check_against_source_metrics(
    root: Path, runs: Mapping[str, Sequence[SavedRun]]
) -> int:
    baseline = _read_json(root / "outputs" / "colab_baselines" / "metrics.json")
    baseline_sources = baseline["seed_metrics"]
    checks = 0
    for model in ("majority", "tfidf_logreg"):
        _compare_recorded_metrics(
            runs[model][0].metrics,
            baseline_sources[model][0],
            f"{MODEL_NAMES[model]} saved metrics",
        )
        checks += 1

    bilstm_records = baseline_sources["bilstm"]
    selected = max(bilstm_records, key=lambda record: float(record["best_dev_macro_f1"]))
    selected_seed = int(selected["seed"])
    if selected_seed != 42:
        raise ValueError(
            f"Saved best-development BiLSTM seed is {selected_seed}, expected 42."
        )
    _compare_recorded_metrics(
        runs["bilstm"][0].metrics,
        selected["test_metrics"],
        "Selected BiLSTM seed metrics",
    )
    aggregate = baseline["aggregates"]["bilstm"]
    for metric in ("macro_f1", "micro_f1"):
        _assert_close(
            float(aggregate[metric]["mean"]),
            float(
                np.mean(
                    [
                        _metric_value(record["test_metrics"], metric)
                        for record in bilstm_records
                    ]
                )
            ),
            f"BiLSTM saved three-seed mean {metric}",
        )
    checks += 1

    for model, source_dir in (
        ("darijabert", root / "outputs" / "darija_bert" / "final_experiment_v1"),
        ("xlmr", root / "outputs" / "xlmr_colab"),
    ):
        for run in runs[model]:
            saved = _read_json(source_dir / f"seed_{run.seed}" / "metrics.json")
            if "test_metrics" in saved:
                saved = saved["test_metrics"]
            _compare_recorded_metrics(
                run.metrics, saved, f"{MODEL_NAMES[model]} seed {run.seed} metrics"
            )
            checks += 1
    return checks


def _mean_std(
    records: Sequence[Mapping[str, object]], metric: str
) -> tuple[float, float]:
    values = np.asarray(
        [_metric_value(record, metric) for record in records], dtype=float
    )
    standard_deviation = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return float(values.mean()), standard_deviation


def _validate_comparison_tables(
    root: Path,
    runs: Mapping[str, Sequence[SavedRun]],
    comparison_metrics: Mapping[str, Sequence[Mapping[str, object]]],
) -> None:
    output_dir = root / "outputs" / "team_evaluation"

    summary_rows = _read_rows(output_dir / "final_model_comparison.csv")
    summary_models = {
        "DarijaBERT": "darijabert",
        "XLM-RoBERTa": "xlmr",
        "TF-IDF + LR": "tfidf_logreg",
        "BiLSTM": "bilstm",
        "Majority": "majority",
    }
    if {row["Model"] for row in summary_rows} != set(summary_models):
        raise ValueError("final_model_comparison.csv does not contain all five models.")
    for row in summary_rows:
        model_records = comparison_metrics[summary_models[row["Model"]]]
        for metric, mean_column, std_column in (
            ("macro_f1", "Macro-F1", "Macro-F1 Std"),
            ("micro_f1", "Micro-F1", "Micro-F1 Std"),
        ):
            mean, std = _mean_std(model_records, metric)
            _assert_close(mean, float(row[mean_column]), f"{row['Model']} {mean_column}")
            _assert_close(std, float(row[std_column]), f"{row['Model']} {std_column}")

    emotion_rows = _read_rows(output_dir / "per_emotion_comparison.csv")
    if [row[""] for row in emotion_rows] != list(LABELS):
        raise ValueError("per_emotion_comparison.csv label order is incorrect.")
    archive_columns = {
        "majority": "Majority",
        "tfidf_logreg": "TF-IDF + LR",
        "bilstm": "BiLSTM",
        "darijabert": "DarijaBERT",
        "xlmr": "XLM-RoBERTa",
    }
    for row in emotion_rows:
        label = row[""]
        for model, column in archive_columns.items():
            values = [
                _metric_value(record, "f1", label)
                for record in comparison_metrics[model]
            ]
            _assert_close(
                float(np.mean(values)),
                float(row[column]),
                f"{column} {label} mean F1",
            )

    error_runs = {
        "DarijaBERT": runs["darijabert"],
        "XLM-RoBERTa": runs["xlmr"],
        "tfidf_logreg": runs["tfidf_logreg"],
        "majority": runs["majority"],
        "bilstm_best_dev_seed": runs["bilstm"],
    }
    error_rows = _read_rows(output_dir / "comparative_error_analysis.csv")
    if {row["Model"] for row in error_rows} != set(error_runs):
        raise ValueError("comparative_error_analysis.csv does not contain all five models.")
    for row in error_rows:
        model_runs = error_runs[row["Model"]]
        expected = {
            "Errors": np.mean([run.metrics["errors"] for run in model_runs]),
            "Exact Match": np.mean([run.metrics["exact_match"] for run in model_runs]),
            "Hamming Loss": np.mean([run.metrics["hamming_loss"] for run in model_runs]),
            "Error Rate (%)": 100.0
            * (1.0 - np.mean([run.metrics["exact_match"] for run in model_runs])),
        }
        for metric, value in expected.items():
            _assert_close(float(value), float(row[metric]), f"{row['Model']} {metric}")

    verified_rows = _read_rows(output_dir / "verified_predictions_metrics.csv")
    expected_sources = {
        ("majority", "Saved run"): runs["majority"][0],
        ("tfidf_logreg", "Saved run"): runs["tfidf_logreg"][0],
        ("bilstm_best_dev_seed", "Saved run"): runs["bilstm"][0],
    }
    expected_sources.update(
        {
            (model, str(run.seed)): run
            for model in ("DarijaBERT", "XLM-RoBERTa")
            for run in runs["darijabert" if model == "DarijaBERT" else "xlmr"]
        }
    )
    if len(verified_rows) != len(expected_sources):
        raise ValueError("verified_predictions_metrics.csv has an unexpected row count.")
    seen = set()
    for row in verified_rows:
        key = (row["Model"], row["Seed"])
        if key not in expected_sources or key in seen:
            raise ValueError(f"Unexpected or duplicate verified metrics row: {key}.")
        seen.add(key)
        metrics = expected_sources[key].metrics
        for column, metric in (
            ("Target Macro-F1", "macro_f1"),
            ("Micro-F1", "micro_f1"),
            ("Exact Match", "exact_match"),
            ("Hamming Loss", "hamming_loss"),
            ("Errors", "errors"),
        ):
            _assert_close(float(metrics[metric]), float(row[column]), f"{key} {column}")


def run_evaluation(root: Path) -> Dict[str, object]:
    """Recompute scores and validate all supplied team-comparison tables."""
    root = root.resolve()
    gold_ids, gold = _load_gold(root)
    gold_by_id = {sample_id: gold[index] for index, sample_id in enumerate(gold_ids)}
    all_runs: Dict[str, List[SavedRun]] = {
        model: [run]
        for model, run in _load_baseline_runs(root, gold_by_id).items()
    }
    for model in ("darijabert", "xlmr"):
        all_runs[model] = [
            _load_transformer_run(root, model, seed, gold_ids, gold_by_id)
            for seed in SEEDS
        ]

    for model_runs in all_runs.values():
        for run in model_runs:
            if run.sample_ids != gold_ids or not np.array_equal(run.truth, gold):
                raise ValueError(f"{MODEL_NAMES[run.model]} test examples are misaligned.")

    source_metric_checks = _check_against_source_metrics(root, all_runs)
    baseline_metrics = _read_json(root / "outputs" / "colab_baselines" / "metrics.json")
    comparison_metrics: Dict[str, Sequence[Mapping[str, object]]] = {
        model: [run.metrics for run in model_runs]
        for model, model_runs in all_runs.items()
    }
    comparison_metrics["bilstm"] = baseline_metrics["seed_metrics"]["bilstm"]
    _validate_comparison_tables(root, all_runs, comparison_metrics)
    summaries = {}
    for model in ("darijabert", "xlmr", "tfidf_logreg", "bilstm", "majority"):
        macro_mean, macro_std = _mean_std(comparison_metrics[model], "macro_f1")
        micro_mean, micro_std = _mean_std(comparison_metrics[model], "micro_f1")
        summaries[MODEL_NAMES[model]] = {
            "target_macro_f1_mean": macro_mean,
            "target_macro_f1_std_sample": macro_std,
            "micro_f1_mean": micro_mean,
            "micro_f1_std_sample": micro_std,
        }
    per_emotion = {}
    for label in LABELS:
        per_emotion[label] = {}
        for model in ("darijabert", "xlmr", "tfidf_logreg", "bilstm", "majority"):
            values = [
                _metric_value(record, "f1", label)
                for record in comparison_metrics[model]
            ]
            per_emotion[label][MODEL_NAMES[model]] = {
                "mean": float(np.mean(values)),
                "std_sample": float(np.std(values, ddof=1))
                if len(values) > 1
                else 0.0,
            }
    selected_bilstm = max(
        baseline_metrics["seed_metrics"]["bilstm"],
        key=lambda record: float(record["best_dev_macro_f1"]),
    )
    return {
        "status": "passed",
        "test_examples": len(gold_ids),
        "models": summaries,
        "per_emotion_f1": per_emotion,
        "selected_bilstm": {
            "seed": int(selected_bilstm["seed"]),
            "best_dev_macro_f1": float(selected_bilstm["best_dev_macro_f1"]),
            "test_target_macro_f1": float(all_runs["bilstm"][0].metrics["macro_f1"]),
            "test_micro_f1": float(all_runs["bilstm"][0].metrics["micro_f1"]),
        },
        "saved_metric_records_checked": source_metric_checks,
        "comparison_tables_checked": 4,
        "external_evaluation_included": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root (defaults to the current checkout).",
    )
    args = parser.parse_args()
    print(json.dumps(run_evaluation(args.root), indent=2))


if __name__ == "__main__":
    main()
