"""Unit tests for src/models/darija_bert/data.py (CPU only).

No DarijaBERT model is downloaded — a fake tokenizer stands in for the real one.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.darija_bert.data import (
    EmotionDataset,
    load_sources,
    load_split,
    make_loader,
)

DATA_DIR = "data/raw/ary"
LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]


class FakeTokenizer:
    """Stand-in for a real tokenizer; tests run without downloading models."""

    def __call__(self, texts, padding=True, truncation=True, max_length=None, return_tensors="pt"):
        batch_size = len(texts) if isinstance(texts, list) else 1
        seq_len = max_length or 16
        return {
            "input_ids": torch.zeros((batch_size, seq_len), dtype=torch.long),
            "attention_mask": torch.ones((batch_size, seq_len), dtype=torch.long),
        }


@pytest.fixture
def tokenizer():
    return FakeTokenizer()


def test_load_split_shapes_and_dtypes():
    texts, labels = load_split(
        f"{DATA_DIR}/train.csv", LABELS, text_column="text"
    )
    assert isinstance(texts, list)
    assert all(isinstance(t, str) for t in texts)
    assert labels.dtype == np.float32
    assert labels.ndim == 2
    assert labels.shape[1] == len(LABELS)
    assert labels.shape[0] == len(texts)


def test_load_split_dev_and_test():
    for split in ["dev", "test"]:
        texts, labels = load_split(
            f"{DATA_DIR}/{split}.csv", LABELS, text_column="text"
        )
        assert labels.shape[0] == len(texts)
        assert labels.shape[1] == len(LABELS)
        assert np.all((labels == 0.0) | (labels == 1.0))


def test_csv_column_validation():
    with pytest.raises(ValueError, match="Missing columns"):
        load_split(f"{DATA_DIR}/train.csv", ["nonexistent_label"], text_column="text")


def test_load_split_missing_file():
    with pytest.raises(FileNotFoundError):
        load_split("data/raw/ary/nonexistent.csv", LABELS, text_column="text")


def test_label_values_binary():
    texts, labels = load_split(f"{DATA_DIR}/train.csv", LABELS, text_column="text")
    assert np.all((labels == 0.0) | (labels == 1.0))


def test_dataset_default_mask_is_all_ones():
    texts = ["hello world", "test text"]
    labels = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], dtype=np.float32)
    ds = EmotionDataset(texts, labels)
    assert np.all(ds.label_mask == 1.0)
    assert ds.label_mask.dtype == np.float32


def test_dataset_custom_mask():
    texts = ["a", "b"]
    labels = np.ones((2, 6), dtype=np.float32)
    mask = np.array([[1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0]], dtype=np.float32)
    ds = EmotionDataset(texts, labels, label_mask=mask)
    assert np.array_equal(ds.label_mask, mask)
    assert ds[0]["label_mask"].dtype == np.float32


def test_dataset_getitem_keys_and_dtypes():
    texts = ["hello"]
    labels = np.zeros((1, 6), dtype=np.float32)
    ds = EmotionDataset(texts, labels)
    item = ds[0]
    assert set(item.keys()) == {"text", "labels", "label_mask"}
    assert isinstance(item["text"], str)
    assert item["labels"].dtype == np.float32
    assert item["label_mask"].dtype == np.float32


def test_collate_output_keys_and_dtypes(tokenizer):
    texts = ["hello world", "test"]
    labels = np.zeros((2, 6), dtype=np.float32)
    ds = EmotionDataset(texts, labels)
    loader = make_loader(ds, tokenizer, batch_size=2, max_length=32, shuffle=False)
    batch = next(iter(loader))
    assert set(batch.keys()) == {"input_ids", "attention_mask", "labels", "label_mask"}
    assert batch["input_ids"].dtype == torch.long
    assert batch["attention_mask"].dtype == torch.long
    assert batch["labels"].dtype == torch.float32
    assert batch["label_mask"].dtype == torch.float32
    assert batch["input_ids"].shape[0] == 2


def test_padding_and_truncation(tokenizer):
    short = ["hi"]
    long_text = ["a " * 200]
    ds_short = EmotionDataset(short, np.zeros((1, 6), dtype=np.float32))
    ds_long = EmotionDataset(long_text, np.zeros((1, 6), dtype=np.float32))

    loader_short = make_loader(ds_short, tokenizer, batch_size=1, max_length=16, shuffle=False)
    loader_long = make_loader(ds_long, tokenizer, batch_size=1, max_length=16, shuffle=False)

    b_short = next(iter(loader_short))
    b_long = next(iter(loader_long))

    assert b_short["input_ids"].shape[1] <= 16
    assert b_long["input_ids"].shape[1] <= 16


class Cfg:
    """Minimal config stand-in for load_sources tests."""

    train_sources = ["brighter"]
    data_dir = DATA_DIR
    labels = LABELS
    text_column = "text"


def test_load_sources_concatenation():
    ds = load_sources(Cfg, "train")
    assert isinstance(ds, EmotionDataset)
    assert len(ds) > 0
    assert ds.labels.shape[1] == len(LABELS)
    assert np.all(ds.label_mask == 1.0)


def test_load_sources_dev_split():
    ds = load_sources(Cfg, "dev")
    assert len(ds) > 0
    assert np.all(ds.label_mask == 1.0)
