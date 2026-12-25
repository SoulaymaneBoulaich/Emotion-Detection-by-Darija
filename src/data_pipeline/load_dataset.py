from pathlib import Path
import pandas as pd

EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]

# Project root = 2 levels above this file (src/data_pipeline/load_dataset.py)
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "ary"


def load_split(split: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load one split ('train', 'dev' or 'test') and keep only Moroccan examples."""
    df = pd.read_csv(raw_dir / f"{split}.csv")
    df = df[df["id"].str.startswith("ary")].reset_index(drop=True)
    return df


def load_all(raw_dir: Path = RAW_DIR) -> dict:
    """Return {'train': df, 'dev': df, 'test': df}."""
    return {s: load_split(s, raw_dir) for s in ("train", "dev", "test")}
import csv
from pathlib import Path

from .filter_ary import filter_ary

LABELS = ("anger", "disgust", "fear", "joy", "sadness", "surprise")


def load_dataset(source):
    splits = {}
    seen = set()
    for split in ("train", "dev", "test"):
        with (Path(source) / f"{split}.csv").open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not {"id", "text", *LABELS}.issubset(reader.fieldnames or []):
                raise ValueError(f"{split}: missing columns")
            rows = list(filter_ary(reader))
        if not rows:
            raise ValueError(f"{split}: no Moroccan examples")
        for row in rows:
            key = row["id"]
            if key in seen:
                raise ValueError(f"Duplicate ID: {key}")
            seen.add(key)
            if not (row["text"] or "").strip() or any(row[k] not in ("0", "1") for k in LABELS):
                raise ValueError(f"Invalid text or labels: {key}")
        splits[split] = rows
    return splits
