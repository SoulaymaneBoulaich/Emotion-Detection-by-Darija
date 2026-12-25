"""Run XLM-R with the shared encoder training and evaluation protocol."""
import argparse
import json
from pathlib import Path

import yaml

from src.models.darija_bert.final_experiment import (
    _aggregate_metrics, _read_sample_ids, _write_predictions,
    _write_aggregate_csv, compute_test_metrics,
)
from src.models.darija_bert.hyperparameter_search import run_search
from src.models.darija_bert.threshold_tuning import apply_thresholds, tune_thresholds
from src.models.darija_bert.train import predict_checkpoint_split, train_one_run


def configuration():
    shared = yaml.safe_load(Path("configs/experiment.yaml").read_text(encoding="utf8"))
    overrides = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text(encoding="utf8"))
    return {**shared["darija_bert"], **overrides}


def run(cfg):
    root = Path(cfg["output_root"]) / cfg["variant"]
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "experiment.json"
    if manifest.exists() and json.loads(manifest.read_text()) != cfg:
        raise ValueError("Choose a new output root for a different experiment")
    manifest.write_text(json.dumps(cfg, indent=2))
    search = root / "search"
    search.mkdir(exist_ok=True)
    trials = run_search({**cfg, "defer_test": True}, output_dir=str(search))
    completed = {r["config_hash"] for r in trials if r["status"] == "completed"}
    if len(completed) != cfg["search"]["n_trials"]:
        raise RuntimeError(f"Search incomplete. Check trial errors in {search} and resume.")
    best = yaml.safe_load((search / "best_hparams.yaml").read_text())
    hp = dict(cfg["hparams"])
    for key in cfg["search"]["grid"]:
        hp[key] = float(best[key]) if key == "lr" else int(best[key])
    scores = {}
    for seed in cfg["seeds"]:
        folder = root / f"seed_{seed}"
        metrics = folder / "metrics.json"
        if metrics.exists():
            scores[seed] = json.loads(metrics.read_text())
            continue
        fit = train_one_run(cfg=cfg, hparams=hp, seed=seed, save=True, evaluate_test=False)
        labels = cfg["labels"]
        thresholds = tune_thresholds(fit["dev_probs"], fit["dev_labels"], label_names=labels)
        (folder / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
        probs, gold = predict_checkpoint_split(
            cfg=cfg, hparams=hp, checkpoint_path=str(folder / "best_model.pt"), split="test"
        )
        preds = apply_thresholds(probs, thresholds, label_names=labels)
        ids = _read_sample_ids(cfg["data_dir"], "test", len(gold))
        _write_predictions(str(folder / "test_predictions.csv"), ids, gold, probs, preds)
        scores[seed] = compute_test_metrics(gold, preds)
        metrics.write_text(json.dumps(scores[seed], indent=2))
    summary = _aggregate_metrics(scores)
    _write_aggregate_csv(str(root / "summary.csv"), summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root")
    args = parser.parse_args()
    config = configuration()
    if args.output_root:
        config["output_root"] = args.output_root
    print(json.dumps(run(config), indent=2))
