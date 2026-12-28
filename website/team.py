"""Read the submitted test predictions by sample ID and fit the team baseline."""
import csv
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
        records[row["id"]] = dict(id=row["id"], text=row["text"], gold=labels(row), models={})
    for row in read_table("outputs/colab_baselines/test_predictions.csv"):
        records[row["id"]]["models"][row["model"]] = labels(row)
    for name, directory in [("DarijaBERT", "darija_bert/final_experiment_v1"), ("XLM-R", "xlmr_colab")]:
        for row in read_table(f"outputs/{directory}/seed_{seed}/test_predictions.csv"):
            records[row["sample_id"]]["models"][name] = labels(row, "pred_")
    return list(records.values())


@lru_cache(maxsize=1)
def baseline():
    from src.models.darija_bert.data import load_split
    from src.models.baselines.tfidf_logreg import fit_tfidf_logreg
    texts, targets = load_split(PROJECT / "data/raw/ary/train.csv", list(LABEL_ORDER))
    return fit_tfidf_logreg(texts, targets)

