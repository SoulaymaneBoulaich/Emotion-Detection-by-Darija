"""Training engine for DarijaBERT multilabel emotion classification.

Provides:

    set_seed(seed)              Reproducibility across random, NumPy, torch.
    resolve_device(device)      Automatic CUDA/CPU detection with optional override.
    build_optimizer(...)        AdamW with weight-decay exclusions (bias, LayerNorm).
    build_scheduler(...)        Linear warmup + decay schedule.
    compute_macro_f1(...)       Macro-F1 over the four target labels.
    evaluate(model, loader, ...) Dev-set evaluation with sigmoid probabilities.
    predict(model, loader, ...) NumPy probability arrays.
    train_one_run(...)          One full training run with checkpointing.
    CLI entry point: python -m src.models.darija_bert.train --config ...

All loss computations support the label-mask convention from data.py.
BRIGHTER uses all-ones masks; masked BCE equals ordinary multilabel BCE.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.models.darija_bert.data import EmotionDataset, load_sources
from src.models.darija_bert.model import DarijaBertClassifier

TARGET_LABELS = ["anger", "fear", "joy", "sadness"]
LABEL_ORDER = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (RuntimeError, NotImplementedError):
        # Some operations do not have deterministic implementations;
        # warn_only=True logs a warning instead of crashing.
        pass


def resolve_device(device: Optional[str] = None) -> torch.device:
    """Return a torch.device, preferring CUDA when available.

    Parameters
    ----------
    device : str or None
        "cpu", "cuda", or None for automatic selection.
    """
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = device.lower()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is available.")
    return torch.device(device)


def _cfg_get(cfg: Union[Dict[str, Any], object], key: str, default: Any = None) -> Any:
    """Read a config value supporting both dict and attribute access."""
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def build_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
) -> AdamW:
    """Build an AdamW optimizer with weight-decay exclusions.

    Weight decay is applied to normal weights but excluded from bias terms
    and LayerNorm parameters, following standard transformer practice.
    """
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay) and p.requires_grad
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay) and p.requires_grad
            ],
            "weight_decay": 0.0,
        },
    ]
    return AdamW(optimizer_grouped_parameters, lr=learning_rate)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Build a linear warmup + linear decay scheduler.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
    total_steps : int
        Total number of optimizer steps across all epochs.
    warmup_ratio : float
        Fraction of total steps used for warmup.
    """
    num_warmup_steps = max(0, int(total_steps * warmup_ratio))
    return get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=total_steps,
    )


def compute_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_labels: Optional[List[str]] = None,
) -> float:
    """Compute macro-F1 over the specified target labels.

    Parameters
    ----------
    y_true : np.ndarray, shape [N, num_labels]
        Ground-truth binary labels.
    y_pred : np.ndarray, shape [N, num_labels]
        Predicted binary labels (after thresholding).
    target_labels : list of str or None
        Label names to include in the macro average. If None, all labels
        are used. Callers are expected to pass the four target emotion
        labels (anger, fear, joy, sadness).

    Returns
    -------
    f1 : float
        Macro-F1 score with zero_division=0.
    """
    if target_labels is not None:
        label_names = TARGET_LABELS if target_labels == "default" else target_labels
        if y_true.ndim != 2 or y_pred.ndim != 2 or y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred must be matching 2D arrays.")
        if y_true.shape[1] == len(label_names):
            # A target-only matrix is already in the caller's label order.
            pass
        elif y_true.shape[1] == len(LABEL_ORDER):
            col_indices = [LABEL_ORDER.index(label) for label in label_names]
            y_true = y_true[:, col_indices]
            y_pred = y_pred[:, col_indices]
        else:
            raise ValueError(
                "The number of prediction columns must match target_labels "
                f"({len(label_names)}) or the full label order ({len(LABEL_ORDER)})."
            )

    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def masked_bce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_mask: torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute masked binary cross-entropy loss.

    L = sum(BCE(logits, labels) * mask) / sum(mask)

    A zero denominator is protected against (returns 0.0 loss).
    """
    loss_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    elementwise = loss_fn(logits, labels) * label_mask
    denom = label_mask.sum()
    if denom == 0:
        return torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
    return elementwise.sum() / denom


def _compute_pos_weight(labels: np.ndarray) -> Optional[torch.Tensor]:
    """Compute pos_weight from training labels if configured.

    pos_weight = (num_negatives / num_positives) per label.
    Labels with no positives get weight 1.0 (neutral).
    Returns None if computation is not possible (empty labels).
    """
    if labels.size == 0:
        return None
    num_samples = labels.shape[0]
    num_pos = labels.sum(axis=0)
    num_neg = num_samples - num_pos
    # Avoid division by zero: labels with no positives get weight 1.0.
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.where(num_pos > 0, num_neg / np.maximum(num_pos, 1), 1.0)
    return torch.tensor(weights, dtype=torch.float32)


def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Return sigmoid probabilities for all examples in a loader.

    Parameters
    ----------
    model : nn.Module
    loader : DataLoader
    device : torch.device

    Returns
    -------
    probs : np.ndarray, shape [N, num_labels], dtype float32
    """
    model.eval()
    all_probs: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with torch.autocast(
                device_type="cuda", enabled=device.type == "cuda"
            ):
                logits = model(
                    input_ids=input_ids, attention_mask=attention_mask
                )
                probs = torch.sigmoid(logits)
            all_probs.append(probs.cpu().numpy())
    if not all_probs:
        return np.zeros((0, model.num_labels), dtype=np.float32)
    return np.concatenate(all_probs, axis=0).astype(np.float32)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_labels: Optional[List[str]] = None,
    threshold: float = 0.5,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate the model on a loader.

    Returns macro-F1, probabilities, and ground-truth labels.
    """
    model.eval()
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast(
                device_type="cuda", enabled=device.type == "cuda"
            ):
                logits = model(
                    input_ids=input_ids, attention_mask=attention_mask
                )
                probs = torch.sigmoid(logits)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    if not all_probs:
        probs = np.zeros((0, model.num_labels), dtype=np.float32)
        labels_arr = np.zeros((0, model.num_labels), dtype=np.float32)
        return 0.0, probs, labels_arr

    probs = np.concatenate(all_probs, axis=0).astype(np.float32)
    labels_arr = np.concatenate(all_labels, axis=0).astype(np.float32)
    y_pred = (probs >= threshold).astype(np.float32)
    macro_f1 = compute_macro_f1(labels_arr, y_pred, target_labels=target_labels)
    return macro_f1, probs, labels_arr


def _save_checkpoint(
    model: nn.Module,
    path: str,
) -> None:
    """Save model state dict to a file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)


def _load_checkpoint(
    model: nn.Module,
    path: str,
    device: torch.device,
) -> None:
    """Load model state dict from a file."""
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)


def _write_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _to_serializable(obj: Any) -> Any:
    """Convert config values to JSON-serializable primitives."""
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    return str(obj)


def train_one_run(
    cfg: Union[Dict[str, Any], object],
    hparams: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    save: bool = True,
    evaluate_test: bool = True,
) -> Dict[str, Any]:
    """Run one complete training experiment.

    Parameters
    ----------
    cfg : dict or object
        Configuration block (the `darija_bert` section of experiment.yaml).
        Supports both dict and attribute access.
    hparams : dict or None
        Override hyperparameters (lr, batch_size, epochs, max_length,
        weight_decay, warmup_ratio, dropout, use_pos_weight).
        If None, values are read from cfg.
    seed : int
        Random seed for reproducibility.
    save : bool
        If True, persist checkpoint, training log, and config to disk.
        If False, use a temporary directory and clean up afterward.
    evaluate_test : bool
        If False, defer loading and evaluating the test split. The best
        checkpoint is still reloaded and development predictions are returned.

    Returns
    -------
    result : dict
        {
            "dev_probs": np.ndarray [N_dev, num_labels] float32,
            "test_probs": np.ndarray [N_test, num_labels] float32,
            "dev_labels": np.ndarray [N_dev, num_labels] float32,
            "test_labels": np.ndarray [N_test, num_labels] float32,
            "log": list of per-epoch dicts,
            "best_epoch": int,
        }
    """
    # --- Resolve configuration ---------------------------------------------
    if hparams is None:
        hparams = {}
    model_name = _cfg_get(cfg, "model_name", "SI2M-Lab/DarijaBERT")
    labels = _cfg_get(cfg, "labels", TARGET_LABELS + ["disgust", "surprise"])
    target_labels = _cfg_get(cfg, "target_labels", TARGET_LABELS)
    data_dir = _cfg_get(cfg, "data_dir", "data/raw/ary")
    text_column = _cfg_get(cfg, "text_column", "text")
    train_sources = _cfg_get(cfg, "train_sources", ["brighter"])
    output_root = _cfg_get(cfg, "output_root", "outputs")
    variant = _cfg_get(cfg, "variant", "raw")

    lr = float(_cfg_get(hparams, "lr", _cfg_get(cfg, "hparams", {}).get("lr", 2.0e-5)))
    batch_size = int(
        _cfg_get(hparams, "batch_size", _cfg_get(cfg, "hparams", {}).get("batch_size", 16))
    )
    epochs = int(
        _cfg_get(hparams, "epochs", _cfg_get(cfg, "hparams", {}).get("epochs", 5))
    )
    max_length = int(
        _cfg_get(hparams, "max_length", _cfg_get(cfg, "hparams", {}).get("max_length", 128))
    )
    weight_decay = float(
        _cfg_get(hparams, "weight_decay", _cfg_get(cfg, "hparams", {}).get("weight_decay", 0.01))
    )
    warmup_ratio = float(
        _cfg_get(hparams, "warmup_ratio", _cfg_get(cfg, "hparams", {}).get("warmup_ratio", 0.1))
    )
    dropout = float(
        _cfg_get(hparams, "dropout", _cfg_get(cfg, "hparams", {}).get("dropout", 0.1))
    )
    use_pos_weight = bool(
        _cfg_get(hparams, "use_pos_weight", _cfg_get(cfg, "hparams", {}).get("use_pos_weight", False))
    )
    use_amp = bool(
        _cfg_get(hparams, "use_amp", _cfg_get(cfg, "hparams", {}).get("use_amp", True))
    )

    num_labels = len(labels)

    # --- Seed, device, tokenizer -------------------------------------------
    set_seed(seed)
    device = resolve_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # --- Datasets and loaders ----------------------------------------------
    # Build a lightweight config object for load_sources.
    # Capture values in locals with distinct names to avoid
    # class-body name-shadowing issues.
    _train_sources = train_sources
    _data_dir = data_dir
    _labels = labels
    _text_column = text_column

    class _DataCfg:
        train_sources = _train_sources
        data_dir = _data_dir
        labels = _labels
        text_column = _text_column

    train_ds = load_sources(_DataCfg, "train")
    dev_ds = load_sources(_DataCfg, "dev")
    test_ds = load_sources(_DataCfg, "test") if evaluate_test else None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_make_collate(tokenizer, max_length),
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_make_collate(tokenizer, max_length),
    )
    test_loader = (
        DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=_make_collate(tokenizer, max_length),
        )
        if test_ds is not None
        else None
    )

    # --- Model -------------------------------------------------------------
    model = DarijaBertClassifier(
        model_name=model_name,
        dropout=dropout,
        num_labels=num_labels,
    )
    model.to(device)

    # --- Optimizer and scheduler -------------------------------------------
    optimizer = build_optimizer(model, lr, weight_decay)
    total_steps = len(train_loader) * epochs
    scheduler = build_scheduler(optimizer, total_steps, warmup_ratio)

    # --- Optional pos_weight -----------------------------------------------
    pos_weight = None
    if use_pos_weight:
        train_labels = train_ds.labels
        pos_weight = _compute_pos_weight(train_labels)
        if pos_weight is not None:
            pos_weight = pos_weight.to(device)

    # --- Output directory --------------------------------------------------
    if save:
        run_dir = os.path.join(output_root, variant, f"seed_{seed}")
        os.makedirs(run_dir, exist_ok=True)
        ckpt_path = os.path.join(run_dir, "best_model.pt")
    else:
        tmp_dir = tempfile.mkdtemp(prefix="darija_bert_run_")
        ckpt_path = os.path.join(tmp_dir, "best_model.pt")

    # --- Training loop -----------------------------------------------------
    best_dev_f1 = -1.0
    best_epoch = 0
    log: List[Dict[str, Any]] = []
    use_amp_here = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp_here)

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss_sum = 0.0
        epoch_loss_count = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            label_mask = batch["label_mask"].to(device)

            optimizer.zero_grad()

            with torch.autocast(
                device_type="cuda", enabled=use_amp_here
            ):
                logits = model(
                    input_ids=input_ids, attention_mask=attention_mask
                )
                loss = masked_bce_loss(
                    logits, labels, label_mask, pos_weight=pos_weight
                )

            if use_amp_here:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            scheduler.step()

            epoch_loss_sum += loss.item()
            epoch_loss_count += 1

        avg_train_loss = epoch_loss_sum / max(epoch_loss_count, 1)

        # --- Dev evaluation ------------------------------------------------
        dev_f1, dev_probs, dev_labels = evaluate(
            model, dev_loader, device, target_labels=target_labels, threshold=0.5
        )

        log.append(
            {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "dev_macro_f1": dev_f1,
            }
        )

        # --- Checkpoint selection ------------------------------------------
        if dev_f1 > best_dev_f1:
            best_dev_f1 = dev_f1
            best_epoch = epoch
            _save_checkpoint(model, ckpt_path)

    # --- Final predictions with best checkpoint ----------------------------
    _load_checkpoint(model, ckpt_path, device)
    model.to(device)

    dev_f1_final, dev_probs, dev_labels = evaluate(
        model, dev_loader, device, target_labels=target_labels, threshold=0.5
    )
    test_f1 = None
    test_probs = None
    test_labels = None
    if test_loader is not None:
        test_f1, test_probs, test_labels = evaluate(
            model, test_loader, device, target_labels=target_labels, threshold=0.5
        )

    # --- Save artifacts ----------------------------------------------------
    if save:
        _write_json(
            os.path.join(run_dir, "config.yaml"),
            _to_serializable(
                {
                    "model_name": model_name,
                    "labels": labels,
                    "target_labels": target_labels,
                    "data_dir": data_dir,
                    "text_column": text_column,
                    "train_sources": train_sources,
                    "hparams": {
                        "lr": lr,
                        "batch_size": batch_size,
                        "epochs": epochs,
                        "max_length": max_length,
                        "weight_decay": weight_decay,
                        "warmup_ratio": warmup_ratio,
                        "dropout": dropout,
                        "use_pos_weight": use_pos_weight,
                        "use_amp": use_amp,
                    },
                    "seed": seed,
                }
            ),
        )
        _write_json(
            os.path.join(run_dir, "train_log.json"),
            log,
        )
        _write_json(
            os.path.join(run_dir, "summary.json"),
            {
                "best_epoch": best_epoch,
                "best_dev_macro_f1": best_dev_f1,
                "final_dev_macro_f1": dev_f1_final,
                "final_test_macro_f1": test_f1,
                "seed": seed,
            },
        )
    else:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "dev_probs": dev_probs,
        "test_probs": test_probs,
        "dev_labels": dev_labels,
        "test_labels": test_labels,
        "log": log,
        "best_epoch": best_epoch,
    }


def predict_checkpoint_split(
    cfg: Union[Dict[str, Any], object],
    hparams: Dict[str, Any],
    checkpoint_path: str,
    split: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reload a saved run and return probabilities and labels for one split."""
    if split not in ("dev", "test"):
        raise ValueError(f"Unsupported prediction split: {split}")

    model_name = _cfg_get(cfg, "model_name", "SI2M-Lab/DarijaBERT")
    labels = _cfg_get(cfg, "labels", TARGET_LABELS + ["disgust", "surprise"])
    data_cfg = {
        "train_sources": _cfg_get(cfg, "train_sources", ["brighter"]),
        "data_dir": _cfg_get(cfg, "data_dir", "data/raw/ary"),
        "labels": labels,
        "text_column": _cfg_get(cfg, "text_column", "text"),
    }
    dataset = load_sources(data_cfg, split)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    loader = DataLoader(
        dataset,
        batch_size=int(hparams["batch_size"]),
        shuffle=False,
        collate_fn=_make_collate(tokenizer, int(hparams["max_length"])),
    )

    model = DarijaBertClassifier(
        model_name=model_name,
        dropout=float(hparams.get("dropout", 0.1)),
        num_labels=len(labels),
    )
    device = resolve_device()
    model.to(device)
    _load_checkpoint(model, checkpoint_path, device)
    return predict(model, loader, device), dataset.labels


def _make_collate(tokenizer, max_length: int):
    """Create a collate function for dynamic tokenization."""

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

    return collate


def main() -> None:
    """CLI entry point.

    python -m src.models.darija_bert.train --config configs/experiment.yaml [--device cpu|cuda]
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Train DarijaBERT emotion classifier."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to experiment YAML config file.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None,
        help="Device override (default: auto-detect).",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)

    cfg = full_cfg["darija_bert"]
    hparams = cfg.get("hparams", {})
    seed = cfg.get("seed", 42)
    save = True

    result = train_one_run(
        cfg=cfg,
        hparams=hparams,
        seed=seed,
        save=save,
    )
    print(
        f"Training complete. Best epoch: {result['best_epoch']}, "
        f"log entries: {len(result['log'])}"
    )


if __name__ == "__main__":
    main()
