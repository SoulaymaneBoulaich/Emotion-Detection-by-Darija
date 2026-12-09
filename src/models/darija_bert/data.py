"""Data pipeline for DarijaBERT emotion classification.

Provides CSV loading, a PyTorch Dataset, DataLoader construction, and
multi-source concatenation for the BRIGHTER / SemEval-2025 Track A dataset.
All labels and masks are float32; input IDs and attention masks are torch.long.
Unannotated labels are represented with a zero mask (never NaN).
"""

from __future__ import annotations

import csv
import os
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def load_split(
    path: str,
    labels: List[str],
    text_column: str = "text",
) -> Tuple[List[str], np.ndarray]:
    """Read a CSV split and return texts and a float32 label matrix.

    Parameters
    ----------
    path : str
        Path to the CSV file.
    labels : list of str
        Emotion label column names, in order.
    text_column : str
        Name of the text column.

    Returns
    -------
    texts : list of str
    labels_matrix : np.ndarray, shape [N, len(labels)], dtype float32
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Split file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing = [c for c in [text_column] + labels if c not in fieldnames]
        if missing:
            raise ValueError(
                f"Missing columns in {path}: {missing}. "
                f"Available columns: {fieldnames}"
            )

        texts: List[str] = []
        label_rows: List[List[float]] = []
        for row in reader:
            texts.append(row[text_column])
            label_vals: List[float] = []
            for lab in labels:
                raw = row.get(lab)
                v = raw.strip() if raw is not None else ""
                if v not in ("0", "1"):
                    raise ValueError(
                        f"Non-binary label {lab}={v!r} in {path}"
                    )
                label_vals.append(float(v))
            label_rows.append(label_vals)

    if label_rows:
        labels_matrix = np.array(label_rows, dtype=np.float32)
    else:
        labels_matrix = np.zeros((0, len(labels)), dtype=np.float32)

    return texts, labels_matrix


class EmotionDataset(Dataset):
    """Dataset of texts with multilabel emotion targets and an optional mask."""

    def __init__(
        self,
        texts: List[str],
        labels: np.ndarray,
        label_mask: Optional[np.ndarray] = None,
    ):
        self.texts = list(texts)
        self.labels = np.asarray(labels, dtype=np.float32)
        if label_mask is None:
            self.label_mask = np.ones_like(self.labels, dtype=np.float32)
        else:
            self.label_mask = np.asarray(label_mask, dtype=np.float32)

        if self.labels.shape != self.label_mask.shape:
            raise ValueError(
                f"labels shape {self.labels.shape} != label_mask shape "
                f"{self.label_mask.shape}"
            )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        return {
            "text": self.texts[idx],
            "labels": self.labels[idx],
            "label_mask": self.label_mask[idx],
        }


def make_loader(
    dataset: EmotionDataset,
    tokenizer,
    batch_size: int,
    max_length: int,
    shuffle: bool,
) -> DataLoader:
    """Build a DataLoader that tokenizes dynamically per batch.

    The collate function returns:
        input_ids        : torch.long,    [B, max_length]
        attention_mask   : torch.long,    [B, max_length]
        labels           : torch.float32, [B, num_labels]
        label_mask       : torch.float32, [B, num_labels]
    """

    def collate(batch: list) -> dict:
        texts = [item["text"] for item in batch]
        labels = torch.from_numpy(
            np.stack([item["labels"] for item in batch])
        ).float()
        label_mask = torch.from_numpy(
            np.stack([item["label_mask"] for item in batch])
        ).float()

        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": enc["input_ids"].long(),
            "attention_mask": enc["attention_mask"].long(),
            "labels": labels,
            "label_mask": label_mask,
        }

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
    )


def load_sources(cfg, split: str) -> EmotionDataset:
    """Concatenate all sources in cfg.train_sources for the given split.

    Each source is expected to live at <cfg.data_dir>/<split>.csv for now.
    The loop structure makes it trivial to add per-source paths later
    (e.g. Mendeley) without changing this function.
    """
    all_texts: List[str] = []
    all_labels: List[np.ndarray] = []
    all_masks: List[np.ndarray] = []

    train_sources = cfg["train_sources"] if isinstance(cfg, dict) else cfg.train_sources
    data_dir = cfg["data_dir"] if isinstance(cfg, dict) else cfg.data_dir
    label_list = cfg["labels"] if isinstance(cfg, dict) else cfg.labels
    text_column = (
        cfg["text_column"] if isinstance(cfg, dict) else cfg.text_column
    )

    for source in train_sources:
        if source == "brighter":
            path = os.path.join(data_dir, f"{split}.csv")
            texts, labels = load_split(path, label_list, text_column=text_column)
            mask = np.ones_like(labels, dtype=np.float32)
        else:
            raise ValueError(f"Unknown train source: {source}")

        all_texts.extend(texts)
        all_labels.append(labels)
        all_masks.append(mask)

    if all_labels:
        labels_cat = np.concatenate(all_labels, axis=0)
        masks_cat = np.concatenate(all_masks, axis=0)
    else:
        labels_cat = np.zeros((0, len(label_list)), dtype=np.float32)
        masks_cat = np.zeros((0, len(label_list)), dtype=np.float32)

    return EmotionDataset(all_texts, labels_cat, masks_cat)
