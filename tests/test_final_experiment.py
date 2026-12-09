"""CPU-only tests for the final DarijaBERT experiment runner."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
import yaml

from src.models.darija_bert import final_experiment
from src.models.darija_bert.final_experiment import (
    EXPECTED_HPARAMS,
    LABEL_ORDER,
    SEEDS,
    TARGET_LABELS,
    FinalExperimentError,
    _aggregate_metrics,
    compute_test_metrics,
    load_best_hparams,
    run_final_experiment,
)
from src.models.darija_bert.threshold_tuning import apply_thresholds

DEV_LABELS = np.array(
    [
        [1, 0, 0, 0, 0, 1],
        [0, 0, 1, 0, 1, 0],
        [0, 0, 0, 1, 0, 1],
    ],
    dtype=np.float32,
)
DEV_PROBS = np.where(DEV_LABELS == 1, 0.8, 0.2).astype(np.float32)
TEST_LABELS = np.array(
    [
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [1, 0, 0, 0, 1, 0],
    ],
    dtype=np.float32,
)
TEST_PROBS = np.array(
    [
        [0.8, 0.3, 0.4, 0.2, 0.5, 0.9],
        [0.2, 0.7, 0.8, 0.6, 0.2, 0.1],
        [0.9, 0.2, 0.3, 0.4, 0.8, 0.4],
    ],
    dtype=np.float32,
)
THRESHOLDS = {
    "anger": 0.7,
    "disgust": 0.4,
    "fear": 0.6,
    "joy": 0.5,
    "sadness": 0.3,
    "surprise": 0.8,
}


def _write_best_hparams(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(EXPECTED_HPARAMS, file)


def _write_split(path: Path, prefix: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["id", "text", *LABEL_ORDER, "emotions"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for index in range(3):
            writer.writerow(
                [f"{prefix}-{index + 1}", "synthetic text", 0, 0, 0, 0, 0, 0, ""]
            )


def _make_config(data_dir: Path) -> dict:
    return {
        "model_name": "SI2M-Lab/DarijaBERT",
        "labels": list(LABEL_ORDER),
        "target_labels": list(TARGET_LABELS),
        "data_dir": str(data_dir),
        "text_column": "text",
        "train_sources": ["brighter"],
        "output_root": "unused",
        "variant": "raw",
        "hparams": {
            "lr": 2.0e-5,
            "batch_size": 16,
            "epochs": 5,
            "max_length": 128,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "dropout": 0.1,
            "use_pos_weight": False,
            "use_amp": True,
        },
    }


def _install_runner_mocks(
    monkeypatch,
    data_dir: Path,
    events: Optional[List[Any]] = None,
    failed_seed: Optional[int] = None,
):
    events = events if events is not None else []
    monkeypatch.setattr(final_experiment, "DATA_DIR", str(data_dir))
    train_calls = []
    tune_calls = []
    real_save_thresholds = final_experiment.save_thresholds

    def fake_train_one_run(*, cfg, hparams, seed, save, evaluate_test):
        events.append(("train", seed, evaluate_test))
        train_calls.append(
            {
                "cfg": cfg,
                "hparams": hparams,
                "seed": seed,
                "save": save,
                "evaluate_test": evaluate_test,
            }
        )
        if seed == failed_seed:
            raise RuntimeError("synthetic training failure")
        run_dir = Path(cfg["output_root"]) / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "best_model.pt").write_bytes(b"fake checkpoint")
        return {
            "dev_probs": DEV_PROBS.copy(),
            "dev_labels": DEV_LABELS.copy(),
            "best_epoch": 3,
            "test_probs": None,
            "test_labels": None,
        }

    def fake_tune_thresholds(*, probs, labels, label_names):
        events.append(("tune", tuple(label_names)))
        tune_calls.append(
            {"probs": probs.copy(), "labels": labels.copy(), "label_names": list(label_names)}
        )
        return dict(THRESHOLDS)

    def recording_save_thresholds(thresholds, path):
        events.append(("save_thresholds", path))
        real_save_thresholds(thresholds, path)

    def fake_predict_checkpoint_split(*, cfg, hparams, checkpoint_path, split):
        events.append(("predict", split))
        assert cfg["target_labels"] == TARGET_LABELS
        assert hparams["max_length"] == EXPECTED_HPARAMS["max_length"]
        assert os.path.isfile(checkpoint_path)
        return TEST_PROBS.copy(), TEST_LABELS.copy()

    monkeypatch.setattr(final_experiment, "train_one_run", fake_train_one_run)
    monkeypatch.setattr(final_experiment, "tune_thresholds", fake_tune_thresholds)
    monkeypatch.setattr(final_experiment, "save_thresholds", recording_save_thresholds)
    monkeypatch.setattr(
        final_experiment, "predict_checkpoint_split", fake_predict_checkpoint_split
    )
    return train_calls, tune_calls, events


def _successful_run(tmp_path: Path, monkeypatch, failed_seed=None):
    data_dir = tmp_path / "brighter"
    _write_split(data_dir / "dev.csv", "dev")
    _write_split(data_dir / "test.csv", "test")
    best_hparams = tmp_path / "search" / "best_hparams.yaml"
    _write_best_hparams(best_hparams)
    output_dir = tmp_path / "final_experiment"
    events = []
    train_calls, tune_calls, events = _install_runner_mocks(
        monkeypatch, data_dir, events=events, failed_seed=failed_seed
    )

    result = run_final_experiment(
        _make_config(data_dir),
        best_hparams_path=str(best_hparams),
        output_dir=str(output_dir),
    )
    return result, output_dir, train_calls, tune_calls, events


def test_load_best_hparams_validates_expected_values(tmp_path):
    path = tmp_path / "best_hparams.yaml"
    _write_best_hparams(path)

    assert load_best_hparams(str(path)) == EXPECTED_HPARAMS


def test_load_best_hparams_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_best_hparams(str(tmp_path / "missing.yaml"))


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("lr: [\n", "Malformed"),
        ("[not, a, mapping]", "mapping"),
        ("lr: 0.00002\nbatch_size: 16\nepochs: 5\nmax_length: 64\n", "must be"),
        ("lr: 0.00003\nbatch_size: 16.0\nepochs: 5\nmax_length: 64\n", "integer"),
        ("lr: 0.00003\nbatch_size: 16\nepochs: 5\n", "missing keys"),
    ],
)
def test_load_best_hparams_rejects_invalid_configuration(
    tmp_path, contents, message
):
    path = tmp_path / "invalid.yaml"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_best_hparams(str(path))


def test_compute_test_metrics_uses_target_labels_and_canonical_order():
    y_true = np.zeros((4, 6), dtype=np.int64)
    target_columns = [0, 2, 3, 4]
    y_true[np.arange(4), target_columns] = 1
    y_pred = y_true.copy()
    y_pred[:, 1] = 1
    y_pred[:, 5] = 1

    metrics = compute_test_metrics(y_true, y_pred)

    assert metrics["primary_target_macro_f1"] == 1.0
    assert metrics["six_label_macro_f1"] < 1.0
    assert list(metrics["per_label"]) == LABEL_ORDER


def test_runner_orders_dev_thresholds_before_test_and_writes_artifacts(
    tmp_path, monkeypatch
):
    result, output_dir, train_calls, tune_calls, events = _successful_run(
        tmp_path, monkeypatch
    )

    assert result["status"] == "complete"
    assert [call["seed"] for call in train_calls] == [42, 43, 44]
    assert len(train_calls) == len(SEEDS) == 3
    assert all(call["evaluate_test"] is False for call in train_calls)
    assert all(call["save"] is True for call in train_calls)
    for call in train_calls:
        assert call["cfg"]["target_labels"] == TARGET_LABELS
        assert call["hparams"]["lr"] == EXPECTED_HPARAMS["lr"]
        assert call["hparams"]["batch_size"] == EXPECTED_HPARAMS["batch_size"]
        assert call["hparams"]["epochs"] == EXPECTED_HPARAMS["epochs"]
        assert call["hparams"]["max_length"] == EXPECTED_HPARAMS["max_length"]

    assert len(tune_calls) == 3
    for call in tune_calls:
        assert call["label_names"] == LABEL_ORDER
        assert call["probs"].shape == (3, 6)
        assert np.array_equal(call["probs"], DEV_PROBS)
        assert np.array_equal(call["labels"], DEV_LABELS)
        assert not np.array_equal(call["labels"], TEST_LABELS)

    for index, seed in enumerate(SEEDS):
        seed_events = events[index * 4 : (index + 1) * 4]
        assert seed_events[0] == ("train", seed, False)
        assert seed_events[1] == ("tune", tuple(LABEL_ORDER))
        assert seed_events[2][0] == "save_thresholds"
        assert seed_events[3] == ("predict", "test")

        run_dir = output_dir / f"seed_{seed}"
        assert (run_dir / "best_model.pt").is_file()
        assert (run_dir / "thresholds.json").is_file()
        assert (run_dir / "dev_predictions.csv").is_file()
        assert (run_dir / "test_predictions.csv").is_file()
        assert (run_dir / "metrics.json").is_file()
        assert (run_dir / "run_metadata.json").is_file()

        saved_thresholds = json.loads(
            (run_dir / "thresholds.json").read_text(encoding="utf-8")
        )
        assert saved_thresholds == THRESHOLDS
        assert set(saved_thresholds) == set(LABEL_ORDER)

        with (run_dir / "test_predictions.csv").open(
            "r", encoding="utf-8", newline=""
        ) as file:
            reader = csv.DictReader(file)
            rows = list(reader)
            assert reader.fieldnames == (
                ["sample_id"]
                + [f"true_{label}" for label in LABEL_ORDER]
                + [f"prob_{label}" for label in LABEL_ORDER]
                + [f"pred_{label}" for label in LABEL_ORDER]
            )
        assert rows[0]["sample_id"] == "test-1"
        expected_predictions = apply_thresholds(
            TEST_PROBS, THRESHOLDS, label_names=LABEL_ORDER
        )
        assert [int(rows[0][f"pred_{label}"]) for label in LABEL_ORDER] == (
            expected_predictions[0].tolist()
        )

    assert (output_dir / "aggregate_metrics.json").is_file()
    assert (output_dir / "aggregate_metrics.csv").is_file()
    assert (output_dir / "experiment_manifest.json").is_file()


def test_runner_accepts_an_existing_empty_output_directory(tmp_path, monkeypatch):
    data_dir = tmp_path / "brighter"
    _write_split(data_dir / "dev.csv", "dev")
    _write_split(data_dir / "test.csv", "test")
    best_hparams = tmp_path / "search" / "best_hparams.yaml"
    _write_best_hparams(best_hparams)
    output_dir = tmp_path / "final_experiment"
    output_dir.mkdir()
    _install_runner_mocks(monkeypatch, data_dir)

    result = run_final_experiment(
        _make_config(data_dir),
        best_hparams_path=str(best_hparams),
        output_dir=str(output_dir),
    )

    assert result["status"] == "complete"
    assert (output_dir / "experiment_manifest.json").is_file()


def test_runner_rejects_non_empty_output_directory_without_changes(
    tmp_path, monkeypatch
):
    data_dir = tmp_path / "brighter"
    _write_split(data_dir / "dev.csv", "dev")
    _write_split(data_dir / "test.csv", "test")
    best_hparams = tmp_path / "search" / "best_hparams.yaml"
    _write_best_hparams(best_hparams)
    output_dir = tmp_path / "final_experiment"
    output_dir.mkdir()
    existing_file = output_dir / "preserve.txt"
    existing_file.write_bytes(b"do not overwrite")
    before = {
        path.relative_to(output_dir): path.read_bytes()
        for path in output_dir.rglob("*")
        if path.is_file()
    }
    _install_runner_mocks(monkeypatch, data_dir)

    with pytest.raises(FinalExperimentError, match="fresh, empty output directory"):
        run_final_experiment(
            _make_config(data_dir),
            best_hparams_path=str(best_hparams),
            output_dir=str(output_dir),
        )

    after = {
        path.relative_to(output_dir): path.read_bytes()
        for path in output_dir.rglob("*")
        if path.is_file()
    }
    assert after == before
    assert list(output_dir.iterdir()) == [existing_file]


def test_search_artifacts_are_read_only(tmp_path, monkeypatch):
    data_dir = tmp_path / "brighter"
    _write_split(data_dir / "dev.csv", "dev")
    _write_split(data_dir / "test.csv", "test")
    search_dir = tmp_path / "search"
    best_hparams = search_dir / "best_hparams.yaml"
    _write_best_hparams(best_hparams)
    results_file = search_dir / "search_results.csv"
    results_file.write_text("protected search results\n", encoding="utf-8")
    before = {
        best_hparams: best_hparams.read_bytes(),
        results_file: results_file.read_bytes(),
    }
    _install_runner_mocks(monkeypatch, data_dir)

    run_final_experiment(
        _make_config(data_dir),
        best_hparams_path=str(best_hparams),
        output_dir=str(tmp_path / "final_experiment"),
    )

    assert {path: path.read_bytes() for path in before} == before


def _metric_fixture(value: float) -> Dict[str, Any]:
    return {
        "primary_target_macro_f1": value,
        "six_label_macro_f1": value,
        "six_label_micro_f1": value,
        "hamming_loss": value,
        "exact_match_ratio": value,
        "per_label": {
            label: {
                "precision": value,
                "recall": value,
                "f1": value,
                "support": int(value * 10),
                "prevalence": value,
            }
            for label in LABEL_ORDER
        },
    }


def test_aggregate_metrics_reports_mean_and_population_std():
    aggregate = _aggregate_metrics(
        {42: _metric_fixture(0.2), 43: _metric_fixture(0.4), 44: _metric_fixture(0.6)}
    )
    summary = aggregate["metrics"]["primary_target_macro_f1"]

    assert summary["mean"] == pytest.approx(0.4)
    assert summary["std"] == pytest.approx(np.std([0.2, 0.4, 0.6]))
    assert aggregate["aggregation"].endswith("(ddof=0)")


def test_failed_seed_is_recorded_and_never_aggregated_as_complete(
    tmp_path, monkeypatch
):
    data_dir = tmp_path / "brighter"
    _write_split(data_dir / "dev.csv", "dev")
    _write_split(data_dir / "test.csv", "test")
    best_hparams = tmp_path / "search" / "best_hparams.yaml"
    _write_best_hparams(best_hparams)
    output_dir = tmp_path / "final_experiment"
    _install_runner_mocks(monkeypatch, data_dir, failed_seed=43)

    with pytest.raises(FinalExperimentError, match="1 seed"):
        run_final_experiment(
            _make_config(data_dir),
            best_hparams_path=str(best_hparams),
            output_dir=str(output_dir),
        )

    manifest = json.loads(
        (output_dir / "experiment_manifest.json").read_text(encoding="utf-8")
    )
    aggregate = json.loads(
        (output_dir / "aggregate_metrics.json").read_text(encoding="utf-8")
    )
    failed_run = json.loads(
        (output_dir / "seed_43" / "run_metadata.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "incomplete"
    assert manifest["completed_seeds"] == [42, 44]
    assert manifest["seed_status"]["43"]["status"] == "failed"
    assert failed_run["status"] == "failed"
    assert aggregate["status"] == "incomplete"
    assert aggregate["metrics"] == {}
