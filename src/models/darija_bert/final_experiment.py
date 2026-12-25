"""Reproducible final training and evaluation across the selected seeds."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from importlib import metadata
import json
import math
import os
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_recall_fscore_support,
)

from src.models.darija_bert.threshold_tuning import (
    apply_thresholds,
    save_thresholds,
    tune_thresholds,
)
from src.models.darija_bert.train import (
    LABEL_ORDER,
    TARGET_LABELS,
    compute_macro_f1,
    predict_checkpoint_split,
    train_one_run,
)

SEEDS = (42, 43, 44)
EXPECTED_HPARAMS = {
    "lr": 3.0e-5,
    "batch_size": 16,
    "epochs": 5,
    "max_length": 64,
}
MODEL_NAME = "SI2M-Lab/DarijaBERT"
DATA_DIR = "data/raw/ary"
TRAIN_SOURCES = ["brighter"]
DEFAULT_CONFIG_PATH = "configs/experiment.yaml"
DEFAULT_BEST_HPARAMS_PATH = "outputs/darija_bert/search/best_hparams.yaml"
DEFAULT_OUTPUT_DIR = "outputs/darija_bert/final_experiment"


class FinalExperimentError(RuntimeError):
    """Raised after seed failures have been recorded in the output manifest."""


def load_best_hparams(path: str) -> Dict[str, Any]:
    """Load and strictly validate the selected flat hyperparameter YAML."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Best hyperparameters file not found: {path}")

    try:
        with open(path, "r", encoding="utf-8") as file:
            data = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise ValueError(f"Malformed best hyperparameters YAML '{path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Best hyperparameters YAML must contain a mapping.")

    missing = [key for key in EXPECTED_HPARAMS if key not in data]
    if missing:
        raise ValueError(f"Best hyperparameters are missing keys: {missing}")

    loaded: Dict[str, Any] = {}
    for key, expected in EXPECTED_HPARAMS.items():
        value = data[key]
        if key == "lr":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Hyperparameter '{key}' must be numeric.")
            if not math.isfinite(float(value)) or not math.isclose(
                float(value), expected, rel_tol=1e-12, abs_tol=0.0
            ):
                raise ValueError(
                    f"Hyperparameter '{key}' must be {expected}, got {value!r}."
                )
            loaded[key] = float(value)
        else:
            if type(value) is not int:
                raise ValueError(f"Hyperparameter '{key}' must be an integer.")
            if value != expected:
                raise ValueError(
                    f"Hyperparameter '{key}' must be {expected}, got {value!r}."
                )
            loaded[key] = value

    return loaded


def _validate_config(cfg: Mapping[str, Any]) -> None:
    if not isinstance(cfg, Mapping):
        raise ValueError("The darija_bert configuration must be a mapping.")

    expected = {
        "model_name": MODEL_NAME,
        "data_dir": DATA_DIR,
        "text_column": "text",
        "train_sources": TRAIN_SOURCES,
        "labels": LABEL_ORDER,
        "target_labels": TARGET_LABELS,
    }
    for key, expected_value in expected.items():
        if cfg.get(key) != expected_value:
            raise ValueError(
                f"Configuration '{key}' must be {expected_value!r}, "
                f"got {cfg.get(key)!r}."
            )

    if not isinstance(cfg.get("hparams"), Mapping):
        raise ValueError("Configuration 'hparams' must be a mapping.")


def _build_run_config(
    cfg: Mapping[str, Any],
    hparams: Dict[str, Any],
    output_dir: str,
) -> Dict[str, Any]:
    run_cfg = dict(cfg)
    run_cfg.update(
        {
            "model_name": MODEL_NAME,
            "data_dir": DATA_DIR,
            "text_column": "text",
            "train_sources": list(TRAIN_SOURCES),
            "labels": list(LABEL_ORDER),
            "target_labels": list(TARGET_LABELS),
            "output_root": output_dir,
            "variant": "",
            "hparams": {**dict(cfg["hparams"]), **hparams},
        }
    )
    return run_cfg


def _read_sample_ids(data_dir: str, split: str, expected_count: int) -> List[str]:
    path = os.path.join(data_dir, f"{split}.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset split not found: {path}")

    with open(path, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "id" not in reader.fieldnames:
            raise ValueError(f"Dataset split '{path}' must contain an 'id' column.")
        ids = [row["id"].strip() for row in reader]

    if len(ids) != expected_count:
        raise ValueError(
            f"Split '{split}' has {len(ids)} sample IDs but predictions contain "
            f"{expected_count} rows."
        )
    if any(not sample_id for sample_id in ids):
        raise ValueError(f"Split '{split}' contains an empty sample ID.")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Split '{split}' contains duplicate sample IDs.")
    return ids


def _validate_arrays(
    probs: np.ndarray,
    labels: np.ndarray,
    split: str,
) -> Tuple[np.ndarray, np.ndarray]:
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    expected_shape_tail = (len(LABEL_ORDER),)
    if probs.ndim != 2 or probs.shape[1:] != expected_shape_tail:
        raise ValueError(
            f"{split} probabilities must have shape [N, 6], got {probs.shape}."
        )
    if labels.shape != probs.shape:
        raise ValueError(
            f"{split} labels shape {labels.shape} does not match "
            f"probabilities shape {probs.shape}."
        )
    if probs.shape[0] == 0:
        raise ValueError(f"{split} split is empty.")
    if not np.all(np.isfinite(probs)) or np.any(probs < 0.0) or np.any(probs > 1.0):
        raise ValueError(f"{split} probabilities must be finite values in [0, 1].")
    if not np.all((labels == 0.0) | (labels == 1.0)):
        raise ValueError(f"{split} labels must contain only binary values.")
    return probs.astype(np.float32), labels.astype(np.float32)


def compute_test_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Calculate multilabel metrics in canonical label order.

    The project helper computes primary target macro-F1. Scikit-learn supplies
    the per-label, six-label micro, Hamming, and exact-match metrics not
    otherwise exposed by this project.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 2 or y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must be matching 2D arrays.")
    if y_true.shape[1] != len(LABEL_ORDER):
        raise ValueError(
            f"Expected {len(LABEL_ORDER)} label columns, got {y_true.shape[1]}."
        )
    if y_true.shape[0] == 0:
        raise ValueError("Cannot compute test metrics for an empty split.")
    if not np.all((y_true == 0) | (y_true == 1)) or not np.all(
        (y_pred == 0) | (y_pred == 1)
    ):
        raise ValueError("y_true and y_pred must contain only binary values.")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    target_macro_f1 = compute_macro_f1(
        y_true, y_pred, target_labels=TARGET_LABELS
    )
    per_label = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "prevalence": float(np.mean(y_true[:, index])),
        }
        for index, label in enumerate(LABEL_ORDER)
    }

    return {
        "primary_target_macro_f1": float(target_macro_f1),
        "six_label_macro_f1": float(np.mean(f1)),
        "six_label_micro_f1": float(
            f1_score(y_true, y_pred, average="micro", zero_division=0)
        ),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "exact_match_ratio": float(accuracy_score(y_true, y_pred)),
        "per_label": per_label,
    }


def _write_predictions(
    path: str,
    sample_ids: Sequence[str],
    y_true: np.ndarray,
    probs: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    columns = (
        ["sample_id"]
        + [f"true_{label}" for label in LABEL_ORDER]
        + [f"prob_{label}" for label in LABEL_ORDER]
        + [f"pred_{label}" for label in LABEL_ORDER]
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for row, sample_id in enumerate(sample_ids):
            writer.writerow(
                [sample_id]
                + y_true[row].astype(int).tolist()
                + probs[row].astype(float).tolist()
                + y_pred[row].astype(int).tolist()
            )


def _write_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)


def _package_versions() -> Dict[str, Optional[str]]:
    packages = ("numpy", "PyYAML", "scikit-learn", "torch", "transformers")
    versions: Dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _flatten_metrics(metrics: Mapping[str, Any]) -> Dict[str, float]:
    flat = {
        key: float(value)
        for key, value in metrics.items()
        if key != "per_label"
    }
    for label, label_metrics in metrics["per_label"].items():
        for name, value in label_metrics.items():
            flat[f"per_label.{label}.{name}"] = float(value)
    return flat


def _aggregate_metrics(metrics_by_seed: Mapping[int, Dict[str, Any]]) -> Dict[str, Any]:
    flattened = {
        seed: _flatten_metrics(metrics)
        for seed, metrics in metrics_by_seed.items()
    }
    metric_names = next(iter(flattened.values())).keys()
    return {
        "aggregation": "mean and population standard deviation (ddof=0)",
        "metrics": {
            name: {
                "mean": float(np.mean([values[name] for values in flattened.values()])),
                "std": float(np.std([values[name] for values in flattened.values()])),
            }
            for name in metric_names
        },
    }


def _write_aggregate_csv(path: str, aggregate: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "mean", "std"])
        for name, values in aggregate["metrics"].items():
            writer.writerow([name, values["mean"], values["std"]])


def _write_incomplete_aggregate(
    output_dir: str,
    completed_seeds: Sequence[int],
    failures: Sequence[Dict[str, Any]],
) -> None:
    _write_json(
        os.path.join(output_dir, "aggregate_metrics.json"),
        {
            "status": "incomplete",
            "expected_seeds": list(SEEDS),
            "completed_seeds": list(completed_seeds),
            "failures": list(failures),
            "metrics": {},
        },
    )
    path = os.path.join(output_dir, "aggregate_metrics.csv")
    os.makedirs(output_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "mean", "std", "status"])
        writer.writerow(["", "", "", "incomplete"])


def run_final_experiment(
    cfg: Mapping[str, Any],
    best_hparams_path: str = DEFAULT_BEST_HPARAMS_PATH,
    output_dir: str = DEFAULT_OUTPUT_DIR,
) -> Dict[str, Any]:
    """Run the three final seeds, keeping development and test stages isolated."""
    if os.path.exists(output_dir) and (
        not os.path.isdir(output_dir) or os.listdir(output_dir)
    ):
        raise FinalExperimentError(
            f"Output directory '{output_dir}' already exists and is not empty. "
            "Please provide a fresh, empty output directory."
        )

    _validate_config(cfg)
    selected_hparams = load_best_hparams(best_hparams_path)
    run_cfg = _build_run_config(cfg, selected_hparams, output_dir)
    package_versions = _package_versions()
    os.makedirs(output_dir, exist_ok=True)

    manifest_path = os.path.join(output_dir, "experiment_manifest.json")
    seed_status = {str(seed): {"status": "pending"} for seed in SEEDS}
    manifest: Dict[str, Any] = {
        "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": MODEL_NAME,
        "data_dir": DATA_DIR,
        "train_sources": list(TRAIN_SOURCES),
        "development_split": "dev",
        "test_split": "test",
        "label_order": list(LABEL_ORDER),
        "target_labels": list(TARGET_LABELS),
        "seeds": list(SEEDS),
        "sampling_note": (
            "The seeds are repeated runs on the same BRIGHTER splits, "
            "not independent datasets."
        ),
        "selected_hyperparameters": selected_hparams,
        "package_versions": package_versions,
        "seed_status": seed_status,
    }
    _write_json(manifest_path, manifest)
    _write_incomplete_aggregate(output_dir, [], [])

    successful_metrics: Dict[int, Dict[str, Any]] = {}
    failures: List[Dict[str, Any]] = []

    for seed in SEEDS:
        run_dir = os.path.join(output_dir, f"seed_{seed}")
        os.makedirs(run_dir, exist_ok=True)
        metadata_path = os.path.join(run_dir, "run_metadata.json")
        run_started = time.perf_counter()
        run_metadata: Dict[str, Any] = {
            "status": "running",
            "seed": seed,
            "model_name": MODEL_NAME,
            "data_dir": DATA_DIR,
            "train_sources": list(TRAIN_SOURCES),
            "development_split": "dev",
            "test_split": "test",
            "label_order": list(LABEL_ORDER),
            "target_labels": list(TARGET_LABELS),
            "hyperparameters": dict(run_cfg["hparams"]),
            "package_versions": package_versions,
        }
        _write_json(metadata_path, run_metadata)

        try:
            training_result = train_one_run(
                cfg=run_cfg,
                hparams=run_cfg["hparams"],
                seed=seed,
                save=True,
                evaluate_test=False,
            )
            dev_probs, dev_labels = _validate_arrays(
                training_result["dev_probs"],
                training_result["dev_labels"],
                "development",
            )
            thresholds = tune_thresholds(
                probs=dev_probs,
                labels=dev_labels,
                label_names=list(LABEL_ORDER),
            )
            if set(thresholds) != set(LABEL_ORDER):
                raise ValueError(
                    "Threshold tuning must return exactly one threshold per label."
                )
            thresholds = {label: float(thresholds[label]) for label in LABEL_ORDER}

            thresholds_path = os.path.join(run_dir, "thresholds.json")
            save_thresholds(thresholds, thresholds_path)
            dev_predictions = apply_thresholds(
                dev_probs, thresholds, label_names=list(LABEL_ORDER)
            )
            dev_ids = _read_sample_ids(
                run_cfg["data_dir"], "dev", len(dev_labels)
            )
            _write_predictions(
                os.path.join(run_dir, "dev_predictions.csv"),
                dev_ids,
                dev_labels,
                dev_probs,
                dev_predictions,
            )

            checkpoint_path = os.path.join(run_dir, "best_model.pt")
            test_probs_raw, test_labels_raw = predict_checkpoint_split(
                cfg=run_cfg,
                hparams=run_cfg["hparams"],
                checkpoint_path=checkpoint_path,
                split="test",
            )
            test_probs, test_labels = _validate_arrays(
                test_probs_raw, test_labels_raw, "test"
            )
            test_predictions = apply_thresholds(
                test_probs, thresholds, label_names=list(LABEL_ORDER)
            )
            test_ids = _read_sample_ids(
                run_cfg["data_dir"], "test", len(test_labels)
            )
            _write_predictions(
                os.path.join(run_dir, "test_predictions.csv"),
                test_ids,
                test_labels,
                test_probs,
                test_predictions,
            )

            test_metrics = compute_test_metrics(test_labels, test_predictions)
            runtime_seconds = time.perf_counter() - run_started
            metrics_document = {
                "seed": seed,
                "hyperparameters": selected_hparams,
                "runtime_seconds": runtime_seconds,
                "best_checkpoint_epoch": int(training_result["best_epoch"]),
                "test_metrics": test_metrics,
            }
            _write_json(os.path.join(run_dir, "metrics.json"), metrics_document)

            run_metadata.update(
                {
                    "status": "completed",
                    "best_checkpoint": "best_model.pt",
                    "best_checkpoint_epoch": int(training_result["best_epoch"]),
                    "thresholds_file": "thresholds.json",
                    "thresholds": thresholds,
                    "development_samples": int(len(dev_labels)),
                    "test_samples": int(len(test_labels)),
                    "runtime_seconds": runtime_seconds,
                }
            )
            successful_metrics[seed] = test_metrics
            seed_status[str(seed)] = {
                "status": "completed",
                "metrics_file": f"seed_{seed}/metrics.json",
            }
        except Exception as exc:
            failure = {
                "seed": seed,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            failures.append(failure)
            run_metadata.update(
                {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "runtime_seconds": time.perf_counter() - run_started,
                }
            )
            seed_status[str(seed)] = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

        _write_json(metadata_path, run_metadata)
        manifest["seed_status"] = seed_status
        manifest["completed_seeds"] = sorted(successful_metrics)
        manifest["failures"] = failures
        manifest["status"] = "incomplete"
        _write_json(manifest_path, manifest)
        _write_incomplete_aggregate(
            output_dir, sorted(successful_metrics), failures
        )

    if failures:
        raise FinalExperimentError(
            f"Final experiment incomplete: {len(failures)} seed(s) failed. "
            f"See {manifest_path} for details."
        )

    aggregate = _aggregate_metrics(successful_metrics)
    aggregate_document = {
        "status": "complete",
        "seeds": list(SEEDS),
        **aggregate,
    }
    _write_json(
        os.path.join(output_dir, "aggregate_metrics.json"),
        aggregate_document,
    )
    _write_aggregate_csv(
        os.path.join(output_dir, "aggregate_metrics.csv"), aggregate
    )
    manifest.update(
        {
            "status": "complete",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "completed_seeds": list(SEEDS),
        }
    )
    _write_json(manifest_path, manifest)
    return manifest


def _load_config(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Experiment configuration not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as file:
            full_config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise ValueError(f"Malformed experiment YAML '{path}': {exc}") from exc
    if not isinstance(full_config, dict) or not isinstance(
        full_config.get("darija_bert"), dict
    ):
        raise ValueError("Experiment YAML must contain a darija_bert mapping.")
    return full_config["darija_bert"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run final DarijaBERT training and evaluation."
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--best-hparams", default=DEFAULT_BEST_HPARAMS_PATH)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    run_final_experiment(
        cfg=_load_config(args.config),
        best_hparams_path=args.best_hparams,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
