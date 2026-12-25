"""Hyperparameter search for DarijaBERT multilabel emotion classification.

Provides:

    sample_configs(grid, n_trials, seed)
        Reproducible, duplicate-free random configuration sampling.

    compute_config_hash(config)
        Deterministic, order-independent configuration hash.

    run_search(cfg, output_dir=None, n_trials=None, resume=True)
        Execute hyperparameter search trials via train_one_run,
        tune thresholds on dev probabilities, score with macro-F1,
        and persist results incrementally to CSV.

    export_best_hparams(results, path)
        Write the best configuration to best_hparams.yaml.

    CLI entry point: python -m src.models.darija_bert.hyperparameter_search \
        --config configs/experiment.yaml

The search tunes thresholds on development data only and scores using
macro-F1 over the four target labels (anger, fear, joy, sadness).
Test predictions and labels are never used for trial selection or ranking.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import yaml

from src.models.darija_bert.threshold_tuning import (
    apply_thresholds,
    tune_thresholds,
)
from src.models.darija_bert.train import (
    TARGET_LABELS,
    compute_macro_f1,
    train_one_run,
)

DEFAULT_RESULTS_DIR = "outputs/darija_bert"
DEFAULT_RESULTS_FILE = "search_results.csv"
DEFAULT_BEST_FILE = "best_hparams.yaml"


def _cfg_get(cfg: Union[Dict[str, Any], object], key: str, default: Any = None) -> Any:
    """Read a config value supporting both dict and attribute access."""
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def compute_config_hash(config: Dict[str, Any]) -> str:
    """Compute a deterministic hash for a hyperparameter configuration.

    The configuration is canonicalized by sorting keys, so the same
    configuration always produces the same hash regardless of dictionary
    insertion order.

    Parameters
    ----------
    config : dict[str, Any]
        Hyperparameter configuration (e.g. lr, batch_size, epochs, max_length).

    Returns
    -------
    hash : str
        Hexadecimal SHA-256 digest of the canonicalized configuration.
    """
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sample_configs(
    grid: Dict[str, List[Any]],
    n_trials: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Sample unique hyperparameter configurations from a grid.

    Parameters
    ----------
    grid : dict[str, list[Any]]
        Mapping from hyperparameter name to list of candidate values.
        Example: {"lr": [1e-5, 2e-5], "batch_size": [16, 32]}.
    n_trials : int
        Number of configurations to sample. Must be >= 1.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    configs : list[dict[str, Any]]
        List of unique configuration dictionaries. Length is at most
        min(n_trials, total_unique_combinations).

    Raises
    ------
    ValueError
        If the grid is empty, any grid value list is empty, or n_trials < 1.
    """
    if not isinstance(grid, dict) or len(grid) == 0:
        raise ValueError("grid must be a non-empty dictionary.")

    for key, values in grid.items():
        if not isinstance(values, (list, tuple)) or len(values) == 0:
            raise ValueError(
                f"Grid value for '{key}' must be a non-empty list or tuple."
            )

    if not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("n_trials must be a positive integer.")

    # Compute all unique combinations.
    keys = sorted(grid.keys())
    value_lists = [grid[k] for k in keys]
    all_combinations = list(itertools.product(*value_lists))

    total_combinations = len(all_combinations)
    n_to_sample = min(n_trials, total_combinations)

    rng = random.Random(seed)
    # Shuffle indices to sample reproducibly without replacement.
    indices = list(range(total_combinations))
    rng.shuffle(indices)
    selected_indices = indices[:n_to_sample]

    configs: List[Dict[str, Any]] = []
    for idx in selected_indices:
        combo = all_combinations[idx]
        config = {k: v for k, v in zip(keys, combo)}
        configs.append(config)

    return configs


def _load_existing_results(path: str) -> Tuple[List[Dict[str, Any]], set]:
    """Load existing search results from a CSV file.

    Returns a list of result rows and a set of config hashes that already
    have a successful (completed) result.
    """
    results: List[Dict[str, Any]] = []
    completed_hashes: set = set()

    if not os.path.isfile(path):
        return results, completed_hashes

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert numeric fields read back as strings from CSV.
            if row.get("dev_macro_f1"):
                try:
                    row["dev_macro_f1"] = float(row["dev_macro_f1"])
                except (ValueError, TypeError):
                    row["dev_macro_f1"] = ""
            if row.get("runtime_seconds"):
                try:
                    row["runtime_seconds"] = float(row["runtime_seconds"])
                except (ValueError, TypeError):
                    row["runtime_seconds"] = ""
            if row.get("best_epoch"):
                try:
                    row["best_epoch"] = int(row["best_epoch"])
                except (ValueError, TypeError):
                    row["best_epoch"] = ""
            results.append(row)
            status = row.get("status", "")
            config_hash = row.get("config_hash", "")
            if status == "completed" and config_hash:
                completed_hashes.add(config_hash)

    return results, completed_hashes


def _append_result(path: str, row: Dict[str, Any]) -> None:
    """Append a single result row to the CSV, writing the header if needed."""
    fieldnames = [
        "config_hash",
        "lr",
        "batch_size",
        "epochs",
        "max_length",
        "search_seed",
        "dev_macro_f1",
        "best_epoch",
        "runtime_seconds",
        "status",
        "error_message",
    ]

    file_exists = os.path.isfile(path) and os.path.getsize(path) > 0

    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def _run_single_trial(
    cfg: Union[Dict[str, Any], object],
    config: Dict[str, Any],
    search_seed: int,
    train_seed: int,
    labels: List[str],
    target_labels: List[str],
) -> Dict[str, Any]:
    """Run a single hyperparameter search trial.

    Parameters
    ----------
    cfg : dict or object
        Base configuration block.
    config : dict[str, Any]
        Hyperparameters for this trial (lr, batch_size, epochs, max_length).
    search_seed : int
        Fixed seed used for the search (recorded in results).
    train_seed : int
        Training seed passed to train_one_run (fixed across trials for
        comparability).
    labels : list[str]
        All six label names for threshold tuning.
    target_labels : list[str]
        The four target labels used for scoring macro-F1.

    Returns
    -------
    result : dict
        Dictionary with config_hash, metrics, best_epoch, runtime_seconds,
        status, and optional error_message.
    """
    start_time = time.time()
    config_hash = compute_config_hash(config)

    try:
        result = train_one_run(
            cfg=cfg,
            hparams=config,
            seed=train_seed,
            save=False,
            **({"evaluate_test": False} if _cfg_get(cfg, "defer_test", False) else {}),
        )

        dev_probs = result["dev_probs"]
        dev_labels = result["dev_labels"]
        best_epoch = result["best_epoch"]

        # Tune thresholds on development data only (all six labels).
        thresholds = tune_thresholds(
            probs=dev_probs,
            labels=dev_labels,
            label_names=labels,
        )

        # Apply thresholds using explicit label names to avoid
        # insertion-order-dependent column mapping.
        dev_preds = apply_thresholds(
            probs=dev_probs,
            thresholds=thresholds,
            label_names=labels,
        )

        # Compute macro-F1 over the four target labels only.
        dev_macro_f1 = compute_macro_f1(
            y_true=dev_labels,
            y_pred=dev_preds,
            target_labels=target_labels,
        )

        runtime_seconds = time.time() - start_time

        return {
            "config_hash": config_hash,
            "lr": config.get("lr"),
            "batch_size": config.get("batch_size"),
            "epochs": config.get("epochs"),
            "max_length": config.get("max_length"),
            "search_seed": search_seed,
            "dev_macro_f1": dev_macro_f1,
            "best_epoch": best_epoch,
            "runtime_seconds": runtime_seconds,
            "status": "completed",
            "error_message": "",
        }

    except Exception as exc:  # noqa: BLE001
        runtime_seconds = time.time() - start_time
        return {
            "config_hash": config_hash,
            "lr": config.get("lr"),
            "batch_size": config.get("batch_size"),
            "epochs": config.get("epochs"),
            "max_length": config.get("max_length"),
            "search_seed": search_seed,
            "dev_macro_f1": "",
            "best_epoch": "",
            "runtime_seconds": runtime_seconds,
            "status": "failed",
            "error_message": str(exc),
        }


def run_search(
    cfg: Union[Dict[str, Any], object],
    output_dir: Optional[str] = None,
    n_trials: Optional[int] = None,
    resume: bool = True,
) -> List[Dict[str, Any]]:
    """Execute hyperparameter search trials.

    For each sampled configuration:

    1. Calls train_one_run(cfg, hparams=config, seed=train_seed, save=False).
    2. Tunes thresholds on development probabilities for all six labels.
    3. Applies thresholds using explicit label_names.
    4. Computes macro-F1 over the four target labels.
    5. Records best epoch and runtime.
    6. Persists results incrementally to CSV.

    Test predictions and labels are never used for scoring or ranking.

    Parameters
    ----------
    cfg : dict or object
        Configuration block (the ``darija_bert`` section of experiment.yaml).
    output_dir : str or None
        Directory for search_results.csv and best_hparams.yaml.
        Defaults to ``<output_root>/darija_bert`` from the config.
    n_trials : int or None
        Number of trials to run. Defaults to cfg["search"]["n_trials"].
    resume : bool
        If True, load existing results and skip completed configurations.
        If False, start a fresh results file.

    Returns
    -------
    results : list[dict]
        List of trial result dictionaries.
    """
    # --- Resolve configuration ---------------------------------------------
    labels = _cfg_get(cfg, "labels", TARGET_LABELS + ["disgust", "surprise"])
    target_labels = _cfg_get(cfg, "target_labels", TARGET_LABELS)
    output_root = _cfg_get(cfg, "output_root", "outputs")
    variant = _cfg_get(cfg, "variant", "raw")
    search_cfg = _cfg_get(cfg, "search", {}) or {}
    search_seed = int(search_cfg.get("seed", 42))
    default_n_trials = int(search_cfg.get("n_trials", 12))
    grid = search_cfg.get("grid", {})

    if n_trials is None:
        n_trials = default_n_trials

    if output_dir is None:
        output_dir = os.path.join(output_root, variant)

    results_path = os.path.join(output_dir, DEFAULT_RESULTS_FILE)
    best_path = os.path.join(output_dir, DEFAULT_BEST_FILE)

    # --- Sample configurations ---------------------------------------------
    configs = sample_configs(grid=grid, n_trials=n_trials, seed=search_seed)

    # --- Load existing results (resume) ------------------------------------
    existing_results, completed_hashes = _load_existing_results(results_path)

    if not resume:
        existing_results = []
        completed_hashes = set()
        # Start fresh: do not delete unrelated files, just overwrite results.
        if os.path.isfile(results_path):
            os.remove(results_path)

    results = list(existing_results)

    # --- Run trials --------------------------------------------------------
    train_seed = int(_cfg_get(cfg, "seed", 42))

    for i, config in enumerate(configs, start=1):
        config_hash = compute_config_hash(config)

        if resume and config_hash in completed_hashes:
            print(
                f"[Trial {i}/{len(configs)}] SKIP "
                f"(already completed): {config}"
            )
            continue

        print(
            f"[Trial {i}/{len(configs)}] START "
            f"lr={config.get('lr')} batch_size={config.get('batch_size')} "
            f"epochs={config.get('epochs')} max_length={config.get('max_length')}"
        )

        trial_result = _run_single_trial(
            cfg=cfg,
            config=config,
            search_seed=search_seed,
            train_seed=train_seed,
            labels=labels,
            target_labels=target_labels,
        )

        results.append(trial_result)
        _append_result(results_path, trial_result)

        status = trial_result["status"]
        if status == "completed":
            print(
                f"[Trial {i}/{len(configs)}] DONE "
                f"dev_macro_f1={trial_result['dev_macro_f1']:.4f} "
                f"best_epoch={trial_result['best_epoch']} "
                f"runtime={trial_result['runtime_seconds']:.1f}s"
            )
        else:
            print(
                f"[Trial {i}/{len(configs)}] FAILED "
                f"{trial_result['error_message']}"
            )

    # --- Export best configuration -----------------------------------------
    successful = [r for r in results if r.get("status") == "completed"]
    if successful:
        best = max(successful, key=lambda r: float(r["dev_macro_f1"]))
        best_dev_macro_f1 = float(best["dev_macro_f1"])
        export_best_hparams(
            {
                "config": {
                    "lr": best["lr"],
                    "batch_size": best["batch_size"],
                    "epochs": best["epochs"],
                    "max_length": best["max_length"],
                },
                "dev_macro_f1": best_dev_macro_f1,
                "config_hash": best["config_hash"],
                "search_seed": best["search_seed"],
            },
            best_path,
        )
        print(
            f"BEST CONFIG: dev_macro_f1={best_dev_macro_f1:.4f} "
            f"hash={best['config_hash']} -> {best_path}"
        )
    else:
        print("No successful trials; best_hparams.yaml not written.")

    return results


def export_best_hparams(
    best_info: Dict[str, Any],
    path: str,
) -> None:
    """Export the best hyperparameter configuration to YAML.

    Parameters
    ----------
    best_info : dict
        Dictionary containing at least a "config" key with hyperparameters,
        plus optional metadata (dev_macro_f1, config_hash, search_seed).
    path : str
        Output YAML file path. Parent directories are created if needed.
    """
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    output: Dict[str, Any] = {}
    if "config" in best_info:
        output.update(best_info["config"])
    for key in ("dev_macro_f1", "config_hash", "search_seed"):
        if key in best_info:
            output[key] = best_info[key]

    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(output, f, default_flow_style=False, sort_keys=False)


def main() -> None:
    """CLI entry point.

    python -m src.models.darija_bert.hyperparameter_search \
        --config configs/experiment.yaml [--n-trials N] \
        [--output-dir DIR] [--no-resume]
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Run hyperparameter search for DarijaBERT emotion "
        "classification."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to experiment YAML config file.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Number of search trials (default: from config).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for search results (default: from config).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        default=False,
        help="Start a fresh search instead of resuming existing results.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)

    cfg = full_cfg["darija_bert"]

    run_search(
        cfg=cfg,
        output_dir=args.output_dir,
        n_trials=args.n_trials,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
