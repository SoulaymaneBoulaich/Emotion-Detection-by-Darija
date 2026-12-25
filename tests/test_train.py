"""Unit tests for src/models/darija_bert/train.py (CPU only).

No DarijaBERT weights are downloaded — all components are faked or mocked.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import tempfile
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

from src.models.darija_bert import train as train_module
from src.models.darija_bert.train import (
    build_optimizer,
    build_scheduler,
    compute_macro_f1,
    evaluate,
    masked_bce_loss,
    predict,
    resolve_device,
    set_seed,
    train_one_run,
)

LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
TARGET_LABELS = ["anger", "fear", "joy", "sadness"]


# ---------------------------------------------------------------------------
# Fake model for end-to-end training tests
# ---------------------------------------------------------------------------
class FakeEncoderOutput:
    def __init__(self, last_hidden_state: torch.Tensor):
        self.last_hidden_state = last_hidden_state


class FakeEncoder(nn.Module):
    def __init__(self, hidden_size: int = 768):
        super().__init__()
        self.config = MagicMock()
        self.config.hidden_size = hidden_size

    def forward(self, input_ids, attention_mask, **kwargs):
        batch_size = input_ids.shape[0]
        seq_len = input_ids.shape[1]
        device = input_ids.device
        hidden = torch.zeros(
            batch_size, seq_len, self.config.hidden_size,
            dtype=torch.float32, device=device
        )
        # Non-trivial but deterministic dependence on inputs.
        scale = (input_ids.float() / 1000.0).unsqueeze(-1)
        hidden = hidden + scale
        return FakeEncoderOutput(last_hidden_state=hidden)


class TinyClassifier(nn.Module):
    """A tiny DarijaBertClassifier stand-in with a fake encoder."""

    def __init__(self, model_name: str = "fake", dropout: float = 0.1, hidden_size: int = 768, num_labels: int = 6):
        super().__init__()
        self.model_name = model_name
        self.num_labels = num_labels
        self.encoder = FakeEncoder(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask
        )
        cls_repr = outputs.last_hidden_state[:, 0, :]
        cls_repr = self.dropout(cls_repr)
        logits = self.classifier(cls_repr)
        return logits


# ---------------------------------------------------------------------------
# Fake tokenizer
# ---------------------------------------------------------------------------
class FakeTokenizer:
    def __call__(self, texts, padding=True, truncation=True, max_length=None, return_tensors="pt"):
        batch_size = len(texts) if isinstance(texts, list) else 1
        seq_len = max_length or 16
        return {
            "input_ids": torch.zeros((batch_size, seq_len), dtype=torch.long),
            "attention_mask": torch.ones((batch_size, seq_len), dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Config stand-in
# ---------------------------------------------------------------------------
class Cfg:
    model_name = "fake-model"
    labels = LABELS
    target_labels = TARGET_LABELS
    data_dir = "data/raw/ary"
    text_column = "text"
    train_sources = ["brighter"]
    output_root = tempfile.mkdtemp(prefix="darija_test_output_")
    variant = "raw"
    hparams = {
        "lr": 2.0e-5,
        "batch_size": 4,
        "epochs": 2,
        "max_length": 16,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "dropout": 0.1,
        "use_pos_weight": False,
    }
    seed = 42


# ---------------------------------------------------------------------------
# Synthetic dataset helpers
# ---------------------------------------------------------------------------
def _make_synthetic_dataset(num_examples: int, num_labels: int = 6):
    texts = [f"example text {i}" for i in range(num_examples)]
    rng = np.random.RandomState(0)
    labels = rng.randint(0, 2, size=(num_examples, num_labels)).astype(np.float32)
    from src.models.darija_bert.data import EmotionDataset

    return EmotionDataset(texts, labels)


def _make_loader(dataset, batch_size: int = 4):
    from torch.utils.data import DataLoader

    def collate(batch):
        texts = [item["text"] for item in batch]
        labels = torch.from_numpy(
            np.stack([item["labels"] for item in batch])
        ).float()
        label_mask = torch.from_numpy(
            np.stack([item["label_mask"] for item in batch])
        ).float()
        enc = FakeTokenizer()(
            texts,
            padding=True,
            truncation=True,
            max_length=16,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].long(),
            "attention_mask": enc["attention_mask"].long(),
            "labels": labels,
            "label_mask": label_mask,
        }

    return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_set_seed_reproducible():
    set_seed(42)
    a1 = torch.randn(5)
    a2 = np.random.randn(5)
    a3 = random.random()

    set_seed(42)
    b1 = torch.randn(5)
    b2 = np.random.randn(5)
    b3 = random.random()

    assert torch.allclose(a1, b1)
    assert np.allclose(a2, b2)
    assert a3 == b3


def test_set_seed_cudnn_flags():
    set_seed(123)
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def test_resolve_device_cpu():
    dev = resolve_device("cpu")
    assert dev.type == "cpu"


def test_resolve_device_auto_cpu():
    dev = resolve_device(None)
    if torch.cuda.is_available():
        assert dev.type == "cuda"
    else:
        assert dev.type == "cpu"


def test_build_optimizer_parameter_groups():
    model = TinyClassifier(hidden_size=64, num_labels=4)
    opt = build_optimizer(model, learning_rate=1e-3, weight_decay=0.01)

    decay_params = []
    no_decay_params = []
    for group in opt.param_groups:
        is_decay = group["weight_decay"] > 0
        for p in group["params"]:
            (decay_params if is_decay else no_decay_params).append(p)

    # Every parameter should be in exactly one group.
    all_params = dict(model.named_parameters())
    assigned = set(id(p) for p in decay_params) | set(id(p) for p in no_decay_params)
    assert len(assigned) == sum(1 for p in all_params.values() if p.requires_grad)

    # Bias and LayerNorm params should be in the no-decay group.
    for name, p in all_params.items():
        if not p.requires_grad:
            continue
        if "bias" in name or "LayerNorm" in name:
            assert id(p) in set(id(p2) for p2 in no_decay_params), (
                f"{name} should be excluded from weight decay"
            )


def test_build_scheduler_warmup_steps():
    model = TinyClassifier(hidden_size=64, num_labels=4)
    opt = build_optimizer(model, learning_rate=1e-3, weight_decay=0.01)
    total_steps = 100
    scheduler = build_scheduler(opt, total_steps=total_steps, warmup_ratio=0.1)

    # Warmup should be 10 steps.
    initial_lr = opt.param_groups[0]["lr"]
    assert initial_lr == 0.0  # warmup starts at 0

    for _ in range(10):
        scheduler.step()
    lr_after_warmup = opt.param_groups[0]["lr"]
    assert lr_after_warmup > initial_lr


def test_masked_bce_all_ones_mask():
    logits = torch.tensor([[2.0, -1.0], [0.5, 1.5]], dtype=torch.float32)
    labels = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    mask = torch.ones_like(labels)

    loss = masked_bce_loss(logits, labels, mask)
    expected = nn.BCEWithLogitsLoss(reduction="mean")(logits, labels)
    assert torch.allclose(loss, expected, atol=1e-5)


def test_masked_bce_partial_mask():
    logits = torch.tensor([[2.0, -1.0], [0.5, 1.5]], dtype=torch.float32)
    labels = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 0.0], [1.0, 1.0]], dtype=torch.float32)

    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    elementwise = loss_fn(logits, labels) * mask
    expected = elementwise.sum() / mask.sum()
    loss = masked_bce_loss(logits, labels, mask)
    assert torch.allclose(loss, expected, atol=1e-5)


def test_masked_bce_zero_mask():
    logits = torch.tensor([[2.0, -1.0]], dtype=torch.float32)
    labels = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    mask = torch.zeros_like(labels)

    loss = masked_bce_loss(logits, labels, mask)
    assert loss.item() == 0.0


def test_compute_macro_f1_perfect():
    # All 4 labels have at least one positive and predictions are perfect.
    y_true = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=np.float32,
    )
    y_pred = y_true.copy()
    f1 = compute_macro_f1(y_true, y_pred, target_labels=TARGET_LABELS)
    assert f1 == 1.0


def test_compute_macro_f1_maps_targets_in_six_label_order():
    y_true = np.zeros((4, 6), dtype=np.float32)
    target_columns = [0, 2, 3, 4]
    y_true[np.arange(4), target_columns] = 1.0
    y_pred = y_true.copy()
    y_pred[:, 1] = 1.0
    y_pred[:, 5] = 1.0

    f1 = compute_macro_f1(y_true, y_pred, target_labels=TARGET_LABELS)

    assert f1 == 1.0


def test_compute_macro_f1_maps_targets_in_six_label_order():
    y_true = np.zeros((4, 6), dtype=np.float32)
    target_columns = [0, 2, 3, 4]
    y_true[np.arange(4), target_columns] = 1.0
    y_pred = y_true.copy()
    y_pred[:, 1] = 1.0
    y_pred[:, 5] = 1.0

    f1 = compute_macro_f1(y_true, y_pred, target_labels=TARGET_LABELS)

    assert f1 == 1.0


def test_compute_macro_f1_worst():
    y_true = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=np.float32,
    )
    y_pred = np.array(
        [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=np.float32,
    )
    f1 = compute_macro_f1(y_true, y_pred, target_labels=TARGET_LABELS)
    assert f1 == 0.0


def test_compute_macro_f1_zero_division():
    # No positives in any label — macro-F1 should be 0.0, not NaN.
    y_true = np.zeros((4, 4), dtype=np.float32)
    y_pred = np.zeros((4, 4), dtype=np.float32)
    f1 = compute_macro_f1(y_true, y_pred, target_labels=TARGET_LABELS)
    assert f1 == 0.0


def test_predict_output_shape_and_dtype():
    model = TinyClassifier(hidden_size=64, num_labels=4)
    model.eval()
    dataset = _make_synthetic_dataset(8, num_labels=4)
    loader = _make_loader(dataset, batch_size=4)

    probs = predict(model, loader, device=torch.device("cpu"))

    assert isinstance(probs, np.ndarray)
    assert probs.dtype == np.float32
    assert probs.shape == (8, 4)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_evaluate_output():
    model = TinyClassifier(hidden_size=64, num_labels=4)
    model.eval()
    dataset = _make_synthetic_dataset(8, num_labels=4)
    loader = _make_loader(dataset, batch_size=4)

    f1, probs, labels = evaluate(model, loader, device=torch.device("cpu"), target_labels=TARGET_LABELS[:4])

    assert isinstance(f1, float)
    assert probs.shape == (8, 4)
    assert labels.shape == (8, 4)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


@patch("src.models.darija_bert.train.AutoTokenizer")
def test_train_one_run_executes(mock_auto_tok):
    """End-to-end training loop with fake model and tokenizer."""
    mock_auto_tok.from_pretrained.return_value = FakeTokenizer()

    # Patch DarijaBertClassifier to return our TinyClassifier.
    with patch.object(
        train_module, "DarijaBertClassifier", TinyClassifier
    ):
        result = train_one_run(
            cfg=Cfg,
            hparams=Cfg.hparams,
            seed=42,
            save=True,
        )

    assert "dev_probs" in result
    assert "test_probs" in result
    assert "dev_labels" in result
    assert "test_labels" in result
    assert "log" in result
    assert "best_epoch" in result

    assert isinstance(result["dev_probs"], np.ndarray)
    assert result["dev_probs"].dtype == np.float32
    assert result["dev_probs"].shape[1] == 6
    assert isinstance(result["log"], list)
    assert len(result["log"]) == Cfg.hparams["epochs"]
    assert 1 <= result["best_epoch"] <= Cfg.hparams["epochs"]

    # Each log entry has expected keys.
    for entry in result["log"]:
        assert set(entry.keys()) == {"epoch", "train_loss", "dev_macro_f1"}

    # Clean up output directory created by the test run.
    shutil.rmtree(Cfg.output_root, ignore_errors=True)


@patch("src.models.darija_bert.train.AutoTokenizer")
def test_train_one_run_save_false_no_artifacts(mock_auto_tok):
    """save=False should not leave persistent checkpoint files."""
    mock_auto_tok.from_pretrained.return_value = FakeTokenizer()

    with patch.object(
        train_module, "DarijaBertClassifier", TinyClassifier
    ):
        result = train_one_run(
            cfg=Cfg,
            hparams=Cfg.hparams,
            seed=42,
            save=False,
        )

    assert "dev_probs" in result
    assert "test_probs" in result
    # The temp directory should have been cleaned up.
    assert not os.path.exists(result.get("_tmp_dir", ""))


@patch("src.models.darija_bert.train.AutoTokenizer")
def test_train_one_run_best_epoch_selection(mock_auto_tok):
    """Best epoch should correspond to the highest dev macro-F1."""
    mock_auto_tok.from_pretrained.return_value = FakeTokenizer()

    with patch.object(
        train_module, "DarijaBertClassifier", TinyClassifier
    ):
        result = train_one_run(
            cfg=Cfg,
            hparams=Cfg.hparams,
            seed=42,
            save=True,
        )

    f1s = [entry["dev_macro_f1"] for entry in result["log"]]
    best_idx = int(np.argmax(f1s))
    expected_best_epoch = result["log"][best_idx]["epoch"]
    assert result["best_epoch"] == expected_best_epoch

    shutil.rmtree(Cfg.output_root, ignore_errors=True)


@patch("src.models.darija_bert.train.AutoTokenizer")
def test_train_one_run_checkpoint_reload(mock_auto_tok):
    """Reloading the best checkpoint should reproduce dev probabilities."""
    mock_auto_tok.from_pretrained.return_value = FakeTokenizer()
    device = torch.device("cpu")

    with patch.object(
        train_module, "DarijaBertClassifier", TinyClassifier
    ), patch.object(train_module, "resolve_device", return_value=device):
        result = train_one_run(
            cfg=Cfg,
            hparams=Cfg.hparams,
            seed=42,
            save=True,
        )

    # Reload and re-evaluate: probabilities should match dev_probs.
    model = TinyClassifier(hidden_size=768, num_labels=6).to(device)
    from src.models.darija_bert.data import EmotionDataset, load_sources

    # Rebuild dev loader from the same BRIGHTER dev.csv that train_one_run used,
    # so the reloaded model's predictions match result["dev_probs"].
    class _DataCfg:
        train_sources = ["brighter"]
        data_dir = "data/raw/ary"
        labels = LABELS
        text_column = "text"

    dev_ds = load_sources(_DataCfg, "dev")
    loader = _make_loader(dev_ds, batch_size=4)

    ckpt_path = os.path.join(Cfg.output_root, "raw", "seed_42", "best_model.pt")
    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    probs = predict(model, loader, device=device)
    assert probs.shape == result["dev_probs"].shape
    assert np.allclose(probs, result["dev_probs"], atol=1e-5)

    shutil.rmtree(Cfg.output_root, ignore_errors=True)


@patch("src.models.darija_bert.train.AutoTokenizer")
def test_train_one_run_can_defer_test_split(mock_auto_tok):
    mock_auto_tok.from_pretrained.return_value = FakeTokenizer()
    loaded_splits = []

    def fake_load_sources(cfg, split):
        loaded_splits.append(split)
        return _make_synthetic_dataset(4, num_labels=6)

    with patch.object(
        train_module, "DarijaBertClassifier", TinyClassifier
    ), patch.object(
        train_module, "resolve_device", return_value=torch.device("cpu")
    ), patch.object(
        train_module, "load_sources", side_effect=fake_load_sources
    ):
        result = train_one_run(
            cfg=Cfg,
            hparams={**Cfg.hparams, "epochs": 1},
            seed=42,
            save=False,
            evaluate_test=False,
        )

    assert loaded_splits == ["train", "dev"]
    assert result["test_probs"] is None
    assert result["test_labels"] is None


def test_train_one_run_reuses_grad_scaler_across_batches_and_epochs(
    monkeypatch,
):
    """AMP creates one scaler per run and reuses it for every batch."""
    fake_tokenizer = FakeTokenizer()
    scaler = MagicMock()
    scaler.scale.side_effect = lambda loss: loss
    scaler.step.side_effect = lambda optimizer: optimizer.step()

    def fake_load_sources(cfg, split):
        examples = {"train": 4, "dev": 4, "test": 4}[split]
        return _make_synthetic_dataset(examples, num_labels=6)

    monkeypatch.setattr(train_module, "AutoTokenizer", MagicMock())
    train_module.AutoTokenizer.from_pretrained.return_value = fake_tokenizer
    monkeypatch.setattr(train_module, "DarijaBertClassifier", TinyClassifier)
    monkeypatch.setattr(
        train_module, "resolve_device", lambda: torch.device("cuda")
    )
    monkeypatch.setattr(train_module, "load_sources", fake_load_sources)
    monkeypatch.setattr(train_module, "_load_checkpoint", lambda *args: None)
    monkeypatch.setattr(
        torch.Tensor, "to", lambda self, *args, **kwargs: self
    )
    monkeypatch.setattr(
        torch, "autocast", lambda *args, **kwargs: nullcontext()
    )

    with patch.object(
        torch.amp, "GradScaler", return_value=scaler
    ) as scaler_factory:
        train_one_run(
            cfg=Cfg,
            hparams={
                **Cfg.hparams,
                "batch_size": 2,
                "epochs": 2,
                "use_amp": True,
            },
            seed=42,
            save=False,
            evaluate_test=False,
        )

    scaler_factory.assert_called_once_with("cuda", enabled=True)
    assert scaler.scale.call_count == 4
    assert scaler.step.call_count == 4
    assert scaler.update.call_count == 4


def test_train_one_run_keeps_fp32_fallback_when_amp_is_unavailable(
    monkeypatch,
):
    """CPU training uses ordinary backward/step without invoking the scaler."""
    scaler = MagicMock()

    def fake_load_sources(cfg, split):
        examples = {"train": 4, "dev": 4}[split]
        return _make_synthetic_dataset(examples, num_labels=6)

    monkeypatch.setattr(train_module, "AutoTokenizer", MagicMock())
    train_module.AutoTokenizer.from_pretrained.return_value = FakeTokenizer()
    monkeypatch.setattr(train_module, "DarijaBertClassifier", TinyClassifier)
    monkeypatch.setattr(
        train_module, "resolve_device", lambda: torch.device("cpu")
    )
    monkeypatch.setattr(train_module, "load_sources", fake_load_sources)
    monkeypatch.setattr(train_module, "_load_checkpoint", lambda *args: None)

    with patch.object(
        torch.amp, "GradScaler", return_value=scaler
    ) as scaler_factory:
        train_one_run(
            cfg=Cfg,
            hparams={
                **Cfg.hparams,
                "batch_size": 2,
                "epochs": 1,
                "use_amp": True,
            },
            seed=42,
            save=False,
            evaluate_test=False,
        )

    scaler_factory.assert_called_once_with("cuda", enabled=False)
    scaler.scale.assert_not_called()
    scaler.step.assert_not_called()
    scaler.update.assert_not_called()


def test_cpu_training_no_amp():
    """Verify training runs on CPU without AMP errors."""
    device = torch.device("cpu")
    assert device.type == "cpu"

    model = TinyClassifier(hidden_size=64, num_labels=4)
    model.to(device)
    model.train()

    dataset = _make_synthetic_dataset(4, num_labels=4)
    loader = _make_loader(dataset, batch_size=2)

    opt = build_optimizer(model, learning_rate=1e-3, weight_decay=0.01)

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        label_mask = batch["label_mask"].to(device)

        opt.zero_grad()
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = masked_bce_loss(logits, labels, label_mask)
        loss.backward()
        opt.step()

    # If we get here without error, CPU training works.
    assert True


@pytest.fixture(autouse=True)
def cleanup_output_root():
    """Clean up the test output root after each test."""
    yield
    shutil.rmtree(Cfg.output_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Import random for test_set_seed_reproducible
# ---------------------------------------------------------------------------
