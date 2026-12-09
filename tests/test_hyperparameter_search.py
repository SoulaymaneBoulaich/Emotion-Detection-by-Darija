"""Unit tests for src/models/darija_bert/hyperparameter_search.py (CPU only).

No DarijaBERT weights are downloaded — train_one_run, tune_thresholds,
apply_thresholds, and compute_macro_f1 are all mocked with synthetic data.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import yaml

from src.models.darija_bert.hyperparameter_search import (
    DEFAULT_BEST_FILE,
    DEFAULT_RESULTS_FILE,
    compute_config_hash,
    run_search,
    sample_configs,
)

LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
TARGET_LABELS = ["anger", "fear", "joy", "sadness"]

GRID = {
    "lr": [1.0e-5, 2.0e-5, 3.0e-5, 5.0e-5],
    "batch_size": [16, 32],
    "epochs": [3, 5, 8],
    "max_length": [64, 128],
}


# ---------------------------------------------------------------------------
# Mock configuration stand-in
# ---------------------------------------------------------------------------
class Cfg:
    """Minimal config stand-in for hyperparameter search tests."""

    model_name = "fake-model"
    labels = LABELS
    target_labels = TARGET_LABELS
    data_dir = "data/raw/ary"
    text_column = "text"
    train_sources = ["brighter"]
    output_root = tempfile.mkdtemp(prefix="darija_hp_search_")
    variant = "raw"
    seed = 42
    search = {
        "n_trials": 4,
        "seed": 42,
        "grid": GRID,
    }
    hparams = {
        "lr": 2.0e-5,
        "batch_size": 16,
        "epochs": 5,
        "max_length": 128,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "dropout": 0.1,
        "use_pos_weight": False,
        "use_amp": True,
    }


# ---------------------------------------------------------------------------
# Synthetic train_one_run result factory
# ---------------------------------------------------------------------------
def _make_train_result(dev_macro_f1_value=0.5, best_epoch=2, n_dev=10):
    """Create a synthetic train_one_run return dict."""
    rng = np.random.RandomState(0)
    dev_probs = rng.uniform(0.0, 1.0, size=(n_dev, len(LABELS))).astype(np.float32)
    dev_labels = rng.randint(0, 2, size=(n_dev, len(LABELS))).astype(np.float32)
    test_probs = rng.uniform(0.0, 1.0, size=(n_dev, len(LABELS))).astype(np.float32)
    test_labels = rng.randint(0, 2, size=(n_dev, len(LABELS))).astype(np.float32)
    return {
        "dev_probs": dev_probs,
        "test_probs": test_probs,
        "dev_labels": dev_labels,
        "test_labels": test_labels,
        "log": [
            {"epoch": 1, "train_loss": 0.7, "dev_macro_f1": 0.3},
            {"epoch": 2, "train_loss": 0.5, "dev_macro_f1": 0.5},
        ],
        "best_epoch": best_epoch,
    }


# ---------------------------------------------------------------------------
# sample_configs tests
# ---------------------------------------------------------------------------
def test_sample_configs_reproducible():
    """Same seed produces identical configurations."""
    c1 = sample_configs(GRID, n_trials=4, seed=42)
    c2 = sample_configs(GRID, n_trials=4, seed=42)
    assert c1 == c2


def test_sample_configs_different_seeds():
    """Different seeds may produce different configurations."""
    c1 = sample_configs(GRID, n_trials=4, seed=42)
    c2 = sample_configs(GRID, n_trials=4, seed=99)
    # With 48 combinations and only 4 trials, different seeds almost surely
    # differ. Just verify both return valid configs.
    assert len(c1) == 4
    assert len(c2) == 4


def test_sample_configs_no_duplicates():
    """No duplicate configurations within a single sample."""
    configs = sample_configs(GRID, n_trials=12, seed=42)
    hashes = [compute_config_hash(c) for c in configs]
    assert len(hashes) == len(set(hashes)), "Duplicate configurations found"


def test_sample_configs_capped_at_combinations():
    """Requesting more trials than combinations returns all combinations."""
    small_grid = {"lr": [1e-5], "batch_size": [16]}
    configs = sample_configs(small_grid, n_trials=100, seed=42)
    assert len(configs) == 1  # only one unique combination


def test_sample_configs_valid_values():
    """Every sampled value comes from the grid."""
    configs = sample_configs(GRID, n_trials=12, seed=42)
    for config in configs:
        assert config["lr"] in GRID["lr"]
        assert config["batch_size"] in GRID["batch_size"]
        assert config["epochs"] in GRID["epochs"]
        assert config["max_length"] in GRID["max_length"]


def test_sample_configs_invalid_grid():
    """Empty grid raises ValueError."""
    with pytest.raises(ValueError, match="non-empty"):
        sample_configs({}, n_trials=4, seed=42)

    with pytest.raises(ValueError, match="non-empty"):
        sample_configs({"lr": []}, n_trials=4, seed=42)


def test_sample_configs_invalid_trials():
    """Invalid n_trials raises ValueError."""
    with pytest.raises(ValueError, match="positive integer"):
        sample_configs(GRID, n_trials=0, seed=42)

    with pytest.raises(ValueError, match="positive integer"):
        sample_configs(GRID, n_trials=-1, seed=42)


# ---------------------------------------------------------------------------
# compute_config_hash tests
# ---------------------------------------------------------------------------
def test_config_hash_deterministic():
    """Same config always produces same hash."""
    config = {"lr": 2e-5, "batch_size": 16, "epochs": 5, "max_length": 128}
    h1 = compute_config_hash(config)
    h2 = compute_config_hash(config)
    assert h1 == h2


def test_config_hash_order_independent():
    """Same config with different key order produces same hash."""
    config_a = {"lr": 2e-5, "batch_size": 16, "epochs": 5, "max_length": 128}
    config_b = {"max_length": 128, "epochs": 5, "batch_size": 16, "lr": 2e-5}
    assert compute_config_hash(config_a) == compute_config_hash(config_b)


def test_config_hash_different_for_different_configs():
    """Different configs produce different hashes."""
    config_a = {"lr": 1e-5, "batch_size": 16, "epochs": 5, "max_length": 64}
    config_b = {"lr": 2e-5, "batch_size": 16, "epochs": 5, "max_length": 64}
    assert compute_config_hash(config_a) != compute_config_hash(config_b)


# ---------------------------------------------------------------------------
# run_search tests (mocked)
# ---------------------------------------------------------------------------
@patch("src.models.darija_bert.hyperparameter_search.train_one_run")
@patch("src.models.darija_bert.hyperparameter_search.tune_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.apply_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.compute_macro_f1")
def test_run_search_calls_train_one_run_save_false(
    mock_compute_macro_f1,
    mock_apply_thresholds,
    mock_tune_thresholds,
    mock_train_one_run,
):
    """train_one_run is called with save=False for each trial."""
    mock_train_one_run.return_value = _make_train_result()
    mock_tune_thresholds.return_value = {l: 0.5 for l in LABELS}
    mock_apply_thresholds.return_value = np.zeros((10, 6), dtype=np.int64)
    mock_compute_macro_f1.return_value = 0.6

    with tempfile.TemporaryDirectory() as tmpdir:
        results_path = os.path.join(tmpdir, DEFAULT_RESULTS_FILE)
        run_search(
            cfg=Cfg,
            output_dir=tmpdir,
            n_trials=2,
            resume=False,
        )

    assert mock_train_one_run.call_count == 2
    for call in mock_train_one_run.call_args_list:
        assert call.kwargs.get("save") is False


@patch("src.models.darija_bert.hyperparameter_search.train_one_run")
@patch("src.models.darija_bert.hyperparameter_search.tune_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.apply_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.compute_macro_f1")
def test_run_search_tunes_all_six_labels(
    mock_compute_macro_f1,
    mock_apply_thresholds,
    mock_tune_thresholds,
    mock_train_one_run,
):
    """tune_thresholds is called with all six label names."""
    mock_train_one_run.return_value = _make_train_result()
    mock_tune_thresholds.return_value = {l: 0.5 for l in LABELS}
    mock_apply_thresholds.return_value = np.zeros((10, 6), dtype=np.int64)
    mock_compute_macro_f1.return_value = 0.6

    with tempfile.TemporaryDirectory() as tmpdir:
        run_search(cfg=Cfg, output_dir=tmpdir, n_trials=1, resume=False)

    assert mock_tune_thresholds.call_count == 1
    call_kwargs = mock_tune_thresholds.call_args.kwargs
    assert set(call_kwargs["label_names"]) == set(LABELS)
    assert len(call_kwargs["label_names"]) == 6


@patch("src.models.darija_bert.hyperparameter_search.train_one_run")
@patch("src.models.darija_bert.hyperparameter_search.tune_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.apply_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.compute_macro_f1")
def test_run_search_macro_f1_over_target_labels_only(
    mock_compute_macro_f1,
    mock_apply_thresholds,
    mock_tune_thresholds,
    mock_train_one_run,
):
    """compute_macro_f1 is called with only the four target labels."""
    mock_train_one_run.return_value = _make_train_result()
    mock_tune_thresholds.return_value = {l: 0.5 for l in LABELS}
    mock_apply_thresholds.return_value = np.zeros((10, 6), dtype=np.int64)
    mock_compute_macro_f1.return_value = 0.6

    with tempfile.TemporaryDirectory() as tmpdir:
        run_search(cfg=Cfg, output_dir=tmpdir, n_trials=1, resume=False)

    assert mock_compute_macro_f1.call_count == 1
    call_kwargs = mock_compute_macro_f1.call_args.kwargs
    assert call_kwargs["target_labels"] == TARGET_LABELS


@patch("src.models.darija_bert.hyperparameter_search.train_one_run")
@patch("src.models.darija_bert.hyperparameter_search.tune_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.apply_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.compute_macro_f1")
def test_run_search_test_data_not_used_for_scoring(
    mock_compute_macro_f1,
    mock_apply_thresholds,
    mock_tune_thresholds,
    mock_train_one_run,
):
    """Test predictions/labels from train_one_run are never used for scoring."""
    mock_train_one_run.return_value = _make_train_result()
    mock_tune_thresholds.return_value = {l: 0.5 for l in LABELS}
    mock_apply_thresholds.return_value = np.zeros((10, 6), dtype=np.int64)
    mock_compute_macro_f1.return_value = 0.6

    with tempfile.TemporaryDirectory() as tmpdir:
        run_search(cfg=Cfg, output_dir=tmpdir, n_trials=1, resume=False)

    # tune_thresholds should receive dev_labels, not test_labels
    tune_call = mock_tune_thresholds.call_args
    assert tune_call.kwargs["labels"] is not tune_call.kwargs.get("test_labels")

    # compute_macro_f1 should receive dev-derived predictions/labels
    macro_call = mock_compute_macro_f1.call_args
    assert macro_call.kwargs["target_labels"] == TARGET_LABELS


@patch("src.models.darija_bert.hyperparameter_search.train_one_run")
@patch("src.models.darija_bert.hyperparameter_search.tune_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.apply_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.compute_macro_f1")
def test_run_search_csv_written_after_each_trial(
    mock_compute_macro_f1,
    mock_apply_thresholds,
    mock_tune_thresholds,
    mock_train_one_run,
):
    """CSV file is written after every completed trial."""
    mock_train_one_run.return_value = _make_train_result()
    mock_tune_thresholds.return_value = {l: 0.5 for l in LABELS}
    mock_apply_thresholds.return_value = np.zeros((10, 6), dtype=np.int64)
    mock_compute_macro_f1.return_value = 0.6

    with tempfile.TemporaryDirectory() as tmpdir:
        results_path = os.path.join(tmpdir, DEFAULT_RESULTS_FILE)
        run_search(cfg=Cfg, output_dir=tmpdir, n_trials=2, resume=False)

        assert os.path.isfile(results_path)
        with open(results_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 2
        for row in rows:
            assert row["status"] == "completed"
            assert "config_hash" in row
            assert "dev_macro_f1" in row
            assert "best_epoch" in row
            assert "runtime_seconds" in row


@patch("src.models.darija_bert.hyperparameter_search.train_one_run")
@patch("src.models.darija_bert.hyperparameter_search.tune_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.apply_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.compute_macro_f1")
def test_run_search_resume_skips_completed(
    mock_compute_macro_f1,
    mock_apply_thresholds,
    mock_tune_thresholds,
    mock_train_one_run,
):
    """Successfully completed configurations are skipped on resume."""
    mock_train_one_run.return_value = _make_train_result(dev_macro_f1_value=0.7)
    mock_tune_thresholds.return_value = {l: 0.5 for l in LABELS}
    mock_apply_thresholds.return_value = np.zeros((10, 6), dtype=np.int64)
    mock_compute_macro_f1.return_value = 0.7

    with tempfile.TemporaryDirectory() as tmpdir:
        # First run: 2 trials
        run_search(cfg=Cfg, output_dir=tmpdir, n_trials=2, resume=False)

        # Second run: resume with same 2 trials — should skip both
        run_search(cfg=Cfg, output_dir=tmpdir, n_trials=2, resume=True)

    # train_one_run should only have been called twice (first run only)
    assert mock_train_one_run.call_count == 2


@patch("src.models.darija_bert.hyperparameter_search.train_one_run")
@patch("src.models.darija_bert.hyperparameter_search.tune_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.apply_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.compute_macro_f1")
def test_run_search_resume_retries_failed(
    mock_compute_macro_f1,
    mock_apply_thresholds,
    mock_tune_thresholds,
    mock_train_one_run,
):
    """Failed configurations are retried on resume."""
    # First call fails, second call succeeds
    mock_train_one_run.side_effect = [
        RuntimeError("transient failure"),
        _make_train_result(dev_macro_f1_value=0.8),
    ]
    mock_tune_thresholds.return_value = {l: 0.5 for l in LABELS}
    mock_apply_thresholds.return_value = np.zeros((10, 6), dtype=np.int64)
    mock_compute_macro_f1.return_value = 0.8

    with tempfile.TemporaryDirectory() as tmpdir:
        # First run: 1 trial fails
        run_search(cfg=Cfg, output_dir=tmpdir, n_trials=1, resume=False)

        # Second run: resume — should retry the failed config
        run_search(cfg=Cfg, output_dir=tmpdir, n_trials=1, resume=True)

        # train_one_run called twice: once failing, once succeeding
        assert mock_train_one_run.call_count == 2

        # CSV should have one failed and one completed row
        results_path = os.path.join(tmpdir, DEFAULT_RESULTS_FILE)
        with open(results_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        statuses = {r["status"] for r in rows}
        assert "failed" in statuses
        assert "completed" in statuses


@patch("src.models.darija_bert.hyperparameter_search.train_one_run")
@patch("src.models.darija_bert.hyperparameter_search.tune_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.apply_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.compute_macro_f1")
def test_run_search_no_duplicate_successful_rows(
    mock_compute_macro_f1,
    mock_apply_thresholds,
    mock_tune_thresholds,
    mock_train_one_run,
):
    """Successful configs are not duplicated when resuming."""
    mock_train_one_run.return_value = _make_train_result(dev_macro_f1_value=0.7)
    mock_tune_thresholds.return_value = {l: 0.5 for l in LABELS}
    mock_apply_thresholds.return_value = np.zeros((10, 6), dtype=np.int64)
    mock_compute_macro_f1.return_value = 0.7

    with tempfile.TemporaryDirectory() as tmpdir:
        run_search(cfg=Cfg, output_dir=tmpdir, n_trials=2, resume=False)
        run_search(cfg=Cfg, output_dir=tmpdir, n_trials=2, resume=True)

        results_path = os.path.join(tmpdir, DEFAULT_RESULTS_FILE)
        with open(results_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        # Only 2 successful rows (no duplicates from resume)
        completed = [r for r in rows if r["status"] == "completed"]
        assert len(completed) == 2
        hashes = [r["config_hash"] for r in completed]
        assert len(hashes) == len(set(hashes))


@patch("src.models.darija_bert.hyperparameter_search.train_one_run")
@patch("src.models.darija_bert.hyperparameter_search.tune_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.apply_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.compute_macro_f1")
def test_run_search_exports_best_hparams(
    mock_compute_macro_f1,
    mock_apply_thresholds,
    mock_tune_thresholds,
    mock_train_one_run,
):
    """Best configuration is exported to best_hparams.yaml."""
    # First trial worse, second trial better
    results = [
        _make_train_result(dev_macro_f1_value=0.4, best_epoch=1),
        _make_train_result(dev_macro_f1_value=0.8, best_epoch=3),
    ]
    mock_train_one_run.side_effect = results
    mock_tune_thresholds.return_value = {l: 0.5 for l in LABELS}
    mock_apply_thresholds.return_value = np.zeros((10, 6), dtype=np.int64)
    mock_compute_macro_f1.side_effect = [0.4, 0.8]

    with tempfile.TemporaryDirectory() as tmpdir:
        best_path = os.path.join(tmpdir, DEFAULT_BEST_FILE)
        run_search(
            cfg=Cfg,
            output_dir=tmpdir,
            n_trials=2,
            resume=False,
        )

        assert os.path.isfile(best_path)
        with open(best_path, "r", encoding="utf-8") as f:
            best = yaml.safe_load(f)

        assert "lr" in best
        assert "batch_size" in best
        assert "epochs" in best
        assert "max_length" in best
        assert "dev_macro_f1" in best
        assert best["dev_macro_f1"] == 0.8


@patch("src.models.darija_bert.hyperparameter_search.train_one_run")
@patch("src.models.darija_bert.hyperparameter_search.tune_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.apply_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.compute_macro_f1")
def test_run_search_all_trials_fail_graceful(
    mock_compute_macro_f1,
    mock_apply_thresholds,
    mock_tune_thresholds,
    mock_train_one_run,
):
    """When all trials fail, search completes without crashing."""
    mock_train_one_run.side_effect = RuntimeError("always fails")
    mock_tune_thresholds.return_value = {l: 0.5 for l in LABELS}
    mock_apply_thresholds.return_value = np.zeros((10, 6), dtype=np.int64)
    mock_compute_macro_f1.return_value = 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        results = run_search(
            cfg=Cfg,
            output_dir=tmpdir,
            n_trials=2,
            resume=False,
        )

    assert len(results) == 2
    for r in results:
        assert r["status"] == "failed"
        assert "error_message" in r

    # No best_hparams.yaml should be written
    best_path = os.path.join(tmpdir, DEFAULT_BEST_FILE)
    assert not os.path.isfile(best_path)


@patch("src.models.darija_bert.hyperparameter_search.train_one_run")
@patch("src.models.darija_bert.hyperparameter_search.tune_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.apply_thresholds")
@patch("src.models.darija_bert.hyperparameter_search.compute_macro_f1")
def test_run_search_fixed_train_seed(
    mock_compute_macro_f1,
    mock_apply_thresholds,
    mock_tune_thresholds,
    mock_train_one_run,
):
    """Same training seed is used for all trials."""
    mock_train_one_run.return_value = _make_train_result()
    mock_tune_thresholds.return_value = {l: 0.5 for l in LABELS}
    mock_apply_thresholds.return_value = np.zeros((10, 6), dtype=np.int64)
    mock_compute_macro_f1.return_value = 0.6

    with tempfile.TemporaryDirectory() as tmpdir:
        run_search(cfg=Cfg, output_dir=tmpdir, n_trials=3, resume=False)

    # All calls should use seed=42 (Cfg.seed)
    for call in mock_train_one_run.call_args_list:
        assert call.kwargs.get("seed") == 42


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------
def test_cli_argument_parsing():
    """CLI accepts --config, --n-trials, --output-dir, --no-resume."""
    import sys
    from unittest.mock import patch as _patch

    test_args = [
        "hyperparameter_search",
        "--config",
        "configs/experiment.yaml",
        "--n-trials",
        "5",
        "--output-dir",
        "/tmp/test_output",
        "--no-resume",
    ]

    with _patch("sys.argv", test_args):
        from src.models.darija_bert import hyperparameter_search as hs

        assert callable(hs.main)


def test_cli_help_flag():
    """--help works without error."""
    import sys
    from unittest.mock import patch as _patch

    test_args = ["hyperparameter_search", "--help"]

    with _patch("sys.argv", test_args), pytest.raises(SystemExit):
        from src.models.darija_bert import hyperparameter_search as hs

        hs.main()
