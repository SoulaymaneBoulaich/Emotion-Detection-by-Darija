"""Small BiLSTM multi-label classifier trained from scratch with PyTorch."""

from __future__ import annotations

import random
import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def tokenize(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(str(text).lower())


def build_vocabulary(
    texts: Iterable[str], min_frequency: int = 1, max_vocabulary: int = 30000
) -> Dict[str, int]:
    if min_frequency < 1 or max_vocabulary < 2:
        raise ValueError("min_frequency must be >= 1 and max_vocabulary >= 2.")
    counts = Counter(token for text in texts for token in tokenize(text))
    words = sorted(
        (word for word, count in counts.items() if count >= min_frequency),
        key=lambda word: (-counts[word], word),
    )[: max_vocabulary - 2]
    return {PAD_TOKEN: 0, UNK_TOKEN: 1, **{word: i + 2 for i, word in enumerate(words)}}


def encode_texts(
    texts: Sequence[str], vocabulary: Dict[str, int], max_length: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    if max_length < 1:
        raise ValueError("max_length must be positive.")
    encoded = torch.zeros((len(texts), max_length), dtype=torch.long)
    lengths = torch.ones(len(texts), dtype=torch.long)
    for row, text in enumerate(texts):
        tokens = tokenize(text)[:max_length]
        token_ids = [vocabulary.get(token, vocabulary[UNK_TOKEN]) for token in tokens]
        if not token_ids:
            token_ids = [vocabulary[UNK_TOKEN]]
        encoded[row, : len(token_ids)] = torch.tensor(token_ids, dtype=torch.long)
        lengths[row] = len(token_ids)
    return encoded, lengths


class BiLSTMClassifier(nn.Module):
    """Embedding + bidirectional LSTM + linear multi-label head."""

    def __init__(
        self,
        vocabulary_size: int,
        num_labels: int,
        embedding_dim: int = 128,
        hidden_size: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_labels)

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.forward_embeddings(self.embedding(token_ids), lengths)

    def forward_embeddings(
        self, embeddings: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        packed = pack_padded_sequence(
            embeddings,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed)
        representation = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.classifier(self.dropout(representation))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def predict_bilstm(
    model: BiLSTMClassifier,
    vocabulary: Dict[str, int],
    texts: Sequence[str],
    max_length: int = 128,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    device = torch.device(device)
    model = model.to(device)
    token_ids, lengths = encode_texts(texts, vocabulary, max_length)
    loader = DataLoader(TensorDataset(token_ids, lengths), batch_size=batch_size)
    outputs = []
    model.eval()
    with torch.no_grad():
        for batch_ids, batch_lengths in loader:
            logits = model(batch_ids.to(device), batch_lengths.to(device))
            outputs.append(torch.sigmoid(logits).cpu().numpy())
    if not outputs:
        return np.zeros((0, model.classifier.out_features), dtype=np.float32)
    return np.concatenate(outputs).astype(np.float32)


def train_bilstm(
    train_texts: Sequence[str],
    y_train: np.ndarray,
    dev_texts: Sequence[str],
    y_dev: np.ndarray,
    labels: Sequence[str],
    target_labels: Sequence[str] | None = None,
    seed: int = 42,
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    embedding_dim: int = 128,
    hidden_size: int = 128,
    dropout: float = 0.3,
    max_length: int = 128,
    min_frequency: int = 1,
    max_vocabulary: int = 30000,
    device: str | torch.device = "cpu",
) -> Dict[str, object]:
    """Train one seed and restore the checkpoint with best dev target macro-F1."""
    from src.evaluation.metrics import evaluate_multilabel

    y_train = np.asarray(y_train, dtype=np.float32)
    y_dev = np.asarray(y_dev, dtype=np.int32)
    if y_train.shape != (len(train_texts), len(labels)):
        raise ValueError("train_texts and y_train have incompatible shapes.")
    if y_dev.shape != (len(dev_texts), len(labels)):
        raise ValueError("dev_texts and y_dev have incompatible shapes.")
    if not (len(train_texts) and len(dev_texts) and epochs > 0 and batch_size > 0):
        raise ValueError("Training/dev data, epochs, and batch_size must be non-empty.")

    set_seed(seed)
    vocabulary = build_vocabulary(train_texts, min_frequency, max_vocabulary)
    train_ids, train_lengths = encode_texts(train_texts, vocabulary, max_length)
    dev_ids, dev_lengths = encode_texts(dev_texts, vocabulary, max_length)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(train_ids, train_lengths, torch.tensor(y_train)),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    device = torch.device(device)
    model = BiLSTMClassifier(
        len(vocabulary), len(labels), embedding_dim, hidden_size, dropout
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    best_f1 = -1.0
    best_state = None
    history = []
    target_labels = list(target_labels or labels)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for batch_ids, batch_lengths, batch_targets in train_loader:
            batch_ids = batch_ids.to(device)
            batch_lengths = batch_lengths.to(device)
            batch_targets = batch_targets.to(device)
            optimizer.zero_grad()
            logits = model(batch_ids, batch_lengths)
            loss = criterion(logits, batch_targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_ids)
            seen += len(batch_ids)

        dev_probabilities = _predict_encoded(
            model, dev_ids, dev_lengths, batch_size, device
        )
        dev_metrics = evaluate_multilabel(
            y_dev, (dev_probabilities >= 0.5).astype(np.int32), labels, target_labels
        )
        dev_f1 = float(dev_metrics["macro_f1"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / seen,
                "dev_macro_f1": dev_f1,
                "dev_micro_f1": float(dev_metrics["micro_f1"]),
            }
        )
        if dev_f1 > best_f1:
            best_f1 = dev_f1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("BiLSTM training completed without a checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)
    return {
        "model": model,
        "vocabulary": vocabulary,
        "history": history,
        "best_dev_macro_f1": best_f1,
        "best_epoch": max(history, key=lambda row: row["dev_macro_f1"])["epoch"],
        "seed": seed,
    }


def _predict_encoded(
    model: BiLSTMClassifier,
    token_ids: torch.Tensor,
    lengths: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    loader = DataLoader(TensorDataset(token_ids, lengths), batch_size=batch_size)
    predictions = []
    model.eval()
    with torch.no_grad():
        for batch_ids, batch_lengths in loader:
            logits = model(batch_ids.to(device), batch_lengths.to(device))
            predictions.append(torch.sigmoid(logits).cpu().numpy())
    if not predictions:
        return np.zeros((0, model.classifier.out_features), dtype=np.float32)
    return np.concatenate(predictions).astype(np.float32)


def integrated_gradients_attribution(
    model: BiLSTMClassifier,
    vocabulary: Dict[str, int],
    text: str,
    label_index: int,
    max_length: int = 128,
    steps: int = 32,
    device: str | torch.device = "cpu",
) -> List[Dict[str, float | str]]:
    """Return Captum Integrated Gradients token scores for one output label."""
    try:
        from captum.attr import IntegratedGradients
    except ImportError as exc:
        raise ImportError(
            "Token attributions require Captum; install it with `pip install captum`."
        ) from exc

    if not 0 <= label_index < model.classifier.out_features:
        raise ValueError("label_index is outside the model output range.")
    tokens = tokenize(text)[:max_length]
    if not tokens:
        tokens = [UNK_TOKEN]
    ids, lengths = encode_texts([text], vocabulary, max_length)
    device = torch.device(device)
    model = model.to(device)
    ids = ids.to(device)
    lengths = lengths.to(device)
    model.eval()
    embeddings = model.embedding(ids)

    def selected_probability(input_embeddings: torch.Tensor, token_lengths: torch.Tensor):
        return torch.sigmoid(
            model.forward_embeddings(input_embeddings, token_lengths)
        )[:, label_index]

    attributor = IntegratedGradients(selected_probability)
    # Captum's backward pass through an eval-mode cuDNN RNN is unsupported.
    # Keep cuDNN disabled only for attribution, not for GPU training.
    with torch.backends.cudnn.flags(enabled=False):
        scores = attributor.attribute(
            embeddings,
            baselines=torch.zeros_like(embeddings),
            additional_forward_args=(lengths,),
            n_steps=steps,
        )
    token_scores = scores.sum(dim=-1).squeeze(0).detach().cpu().numpy()
    return [
        {"token": token, "attribution": float(token_scores[index])}
        for index, token in enumerate(tokens)
    ]