"""Build both variants and audit the original Moroccan splits."""
import csv
import json
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

from .load_dataset import LABELS, load_dataset
from .normalize import normalize, URL, MENTION


def script(text):
    # Exclude handles and links from the mixed-script proxy.
    text = MENTION.sub("", URL.sub("", text))
    names = {unicodedata.name(c, "").split(" ")[0] for c in text if c.isalpha()}
    if {"ARABIC", "LATIN"} <= names:
        return "mixed"
    if "ARABIC" in names:
        return "arabic"
    return "latin" if "LATIN" in names else "other"


def lengths(values):
    return dict(min=min(values), median=statistics.median(values),
                mean=round(statistics.mean(values), 2), max=max(values))


def build(source="data/raw/ary", output="data/processed"):
    splits = load_dataset(source)
    output = Path(output)
    audit = {}
    for split, rows in splits.items():
        texts = [r["text"] for r in rows]
        normalized = [dict(r, text=normalize(r["text"])) for r in rows]
        audit[split] = {
            "rows": len(rows),
            "positive": {k: sum(int(r[k]) for r in rows) for k in LABELS},
            "characters": lengths(list(map(len, texts))),
            "words": lengths([len(t.split()) for t in texts]),
            "scripts": dict(Counter(map(script, texts))),
            "changed": sum(a != b for a, b in zip(rows, normalized)),
        }
        for variant, records in (("ary_raw", rows), ("ary_normalized", normalized)):
            folder = output / variant
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / f"{split}.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(records)
    (output / "ary_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
