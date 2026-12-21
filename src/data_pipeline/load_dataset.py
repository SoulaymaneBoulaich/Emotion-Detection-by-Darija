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
