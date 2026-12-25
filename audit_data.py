"""Data audit script for BRIGHTER Darija dataset."""
import csv
import os
from collections import Counter

DATA_DIR = "data/raw/ary"
LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]

for split in ["train", "dev", "test"]:
    path = os.path.join(DATA_DIR, f"{split}.csv")
    print(f"\n{'='*60}")
    print(f"SPLIT: {split}")
    print(f"{'='*60}")

    if not os.path.isfile(path):
        print(f"MISSING: {path}")
        continue

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        print(f"Columns: {fieldnames}")
        print(f"Required columns present: {all(c in fieldnames for c in ['id','text']+LABELS)}")

        rows = list(reader)
        print(f"Row count: {len(rows)}")

        # Check missing text
        missing_text = [i for i, r in enumerate(rows) if not r.get("text", "").strip()]
        print(f"Rows with missing/empty text: {len(missing_text)}")

        # Check label binary values
        label_issues = []
        for lab in LABELS:
            for i, r in enumerate(rows):
                v = r.get(lab, "").strip()
                if v not in ("0", "1"):
                    label_issues.append((i, lab, v))
        print(f"Non-binary label values: {len(label_issues)}")
        if label_issues:
            print(f"  Examples: {label_issues[:5]}")

        # Label prevalence
        for lab in LABELS:
            pos = sum(1 for r in rows if r.get(lab, "").strip() == "1")
            neg = len(rows) - pos
            pct = (pos / len(rows) * 100) if rows else 0
            print(f"  {lab}: pos={pos}, neg={neg}, pos%={pct:.1f}")

        # Duplicate IDs
        ids = [r.get("id", "") for r in rows]
        id_counts = Counter(ids)
        dup_ids = {k: v for k, v in id_counts.items() if v > 1}
        print(f"Duplicate IDs: {len(dup_ids)}")
        if dup_ids:
            print(f"  Examples: {list(dup_ids.items())[:5]}")

        # Duplicate texts
        texts = [r.get("text", "") for r in rows]
        text_counts = Counter(texts)
        dup_texts = {k: v for k, v in text_counts.items() if v > 1}
        print(f"Duplicate texts: {len(dup_texts)}")
        if dup_texts:
            print(f"  Examples: {list(dup_texts.items())[:5]}")

# Cross-split checks
print(f"\n{'='*60}")
print(f"CROSS-SPLIT ANALYSIS")
print(f"{'='*60}")

train_ids = set()
dev_ids = set()
test_ids = set()
train_texts = set()
dev_texts = set()
test_texts = set()

for split, id_set, text_set in [("train", train_ids, train_texts),
                                  ("dev", dev_ids, dev_texts),
                                  ("test", test_ids, test_texts)]:
    path = os.path.join(DATA_DIR, f"{split}.csv")
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            id_set.add(r.get("id", ""))
            text_set.add(r.get("text", ""))

print(f"train IDs intersect dev IDs: {len(train_ids & dev_ids)}")
print(f"train IDs intersect test IDs: {len(train_ids & test_ids)}")
print(f"dev IDs intersect test IDs: {len(dev_ids & test_ids)}")
print(f"train texts intersect dev texts: {len(train_texts & dev_texts)}")
print(f"train texts intersect test texts: {len(train_texts & test_texts)}")
print(f"dev texts intersect test texts: {len(dev_texts & test_texts)}")
