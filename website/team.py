"""Read the submitted test predictions by sample ID and fit the team baseline."""
import csv
import json
from functools import lru_cache
from pathlib import Path

from ui.app import LABEL_ORDER

PROJECT = Path(__file__).resolve().parents[1]


def read_table(path):
    with (PROJECT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def labels(row, prefix=""):
    return [label for label in LABEL_ORDER if int(row[prefix + label])]


@lru_cache(maxsize=3)
def archive(seed):
    records = {}
    for row in read_table("data/raw/ary/test.csv"):
        records[row["id"]] = dict(id=row["id"], text=row["text"], gold=labels(row), models={}, evidence={})
    for row in read_table("outputs/colab_baselines/test_predictions.csv"):
        records[row["id"]]["models"][row["model"]] = labels(row)
    for name, directory in [("DarijaBERT", "darija_bert/final_experiment_v1"), ("XLM-R", "xlmr_colab")]:
        folder = PROJECT / "outputs" / directory / f"seed_{seed}"
        thresholds = json.loads((folder / "thresholds.json").read_text(encoding="utf8"))
        for row in read_table(folder / "test_predictions.csv"):
            records[row["sample_id"]]["evidence"][name] = {
                label: [float(row["prob_" + label]), thresholds[label]] for label in LABEL_ORDER
            }
            records[row["sample_id"]]["models"][name] = labels(row, "pred_")
    return list(records.values())


@lru_cache(maxsize=1)
def training_split():
    from src.models.darija_bert.data import load_split
    return load_split(PROJECT / "data/raw/ary/train.csv", list(LABEL_ORDER))


@lru_cache(maxsize=1)
def baseline():
    from src.models.baselines.tfidf_logreg import fit_tfidf_logreg
    return fit_tfidf_logreg(*training_split())


@lru_cache(maxsize=1)
def majority():
    from src.models.baselines.majority_baseline import MajorityBaseline
    return MajorityBaseline().fit(training_split()[1])


@lru_cache(maxsize=1)
def emotion_context():
    """Per-emotion test evidence shared by the live and archived views."""
    examples = read_table("data/raw/ary/test.csv")
    comparison = read_table("outputs/team_evaluation/per_emotion_comparison.csv")
    result = {}
    for entry in comparison:
        label = entry[""]
        annotated = [row for row in examples if int(row[label])]
        result[label] = {
            "support": len(annotated),
            "total": len(examples),
            "overlap": {other: sum(int(row[other]) for row in annotated)
                        for other in LABEL_ORDER if other != label},
            "f1": {system: float(value) for system, value in entry.items() if system}
        }
    return result
