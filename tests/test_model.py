"""Unit tests for src/models/darija_bert/model.py (CPU only).

No DarijaBERT weights are downloaded — AutoModel is mocked with a fake encoder.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from src.models.darija_bert.model import DarijaBertClassifier


class FakeEncoderOutput:
    """Stand-in for a transformers model output."""

    def __init__(self, last_hidden_state: torch.Tensor):
        self.last_hidden_state = last_hidden_state


class FakeEncoder(nn.Module):
    """Fake DarijaBERT encoder that returns a deterministic hidden state."""

    def __init__(self, hidden_size: int = 768):
        super().__init__()
        self.config = MagicMock()
        self.config.hidden_size = hidden_size

    def forward(self, input_ids, attention_mask, **kwargs):
        batch_size = input_ids.shape[0]
        seq_len = input_ids.shape[1]
        hidden = torch.zeros(
            batch_size, seq_len, self.config.hidden_size, dtype=torch.float32
        )
        # Non-trivial dependence on inputs so the graph is meaningful.
        hidden = hidden + input_ids.float().unsqueeze(-1) * 0.01
        return FakeEncoderOutput(last_hidden_state=hidden)


@pytest.fixture
def mock_auto_model():
    with patch("src.models.darija_bert.model.AutoModel") as mock:
        yield mock


def test_model_initialization(mock_auto_model):
    mock_auto_model.from_pretrained.return_value = FakeEncoder(hidden_size=768)
    model = DarijaBertClassifier(
        model_name="SI2M-Lab/DarijaBERT",
        dropout=0.1,
        num_labels=6,
    )
    assert isinstance(model, nn.Module)
    assert model.model_name == "SI2M-Lab/DarijaBERT"
    assert model.num_labels == 6
    assert model.dropout.p == 0.1
    assert isinstance(model.classifier, nn.Linear)
    assert model.classifier.in_features == 768
    assert model.classifier.out_features == 6
    mock_auto_model.from_pretrained.assert_called_once_with("SI2M-Lab/DarijaBERT")


def test_output_shape(mock_auto_model):
    mock_auto_model.from_pretrained.return_value = FakeEncoder(hidden_size=768)
    model = DarijaBertClassifier(
        model_name="SI2M-Lab/DarijaBERT", dropout=0.1, num_labels=6
    )
    model.eval()

    input_ids = torch.randint(0, 1000, (4, 32), dtype=torch.long)
    attention_mask = torch.ones((4, 32), dtype=torch.long)

    logits = model(input_ids=input_ids, attention_mask=attention_mask)
    assert logits.shape == (4, 6)
    assert logits.dtype == torch.float32


def test_different_batch_sizes(mock_auto_model):
    mock_auto_model.from_pretrained.return_value = FakeEncoder(hidden_size=768)
    model = DarijaBertClassifier(
        model_name="SI2M-Lab/DarijaBERT", dropout=0.1, num_labels=6
    )
    model.eval()

    for batch_size in [1, 2, 8]:
        input_ids = torch.randint(0, 1000, (batch_size, 16), dtype=torch.long)
        attention_mask = torch.ones((batch_size, 16), dtype=torch.long)
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        assert logits.shape == (batch_size, 6)


def test_attention_mask_handling(mock_auto_model):
    mock_auto_model.from_pretrained.return_value = FakeEncoder(hidden_size=768)
    model = DarijaBertClassifier(
        model_name="SI2M-Lab/DarijaBERT", dropout=0.1, num_labels=6
    )
    model.eval()

    input_ids = torch.randint(0, 1000, (2, 16), dtype=torch.long)
    mask_all = torch.ones((2, 16), dtype=torch.long)
    mask_partial = torch.ones((2, 16), dtype=torch.long)
    mask_partial[:, 8:] = 0

    logits_all = model(input_ids=input_ids, attention_mask=mask_all)
    logits_partial = model(input_ids=input_ids, attention_mask=mask_partial)

    assert logits_all.shape == (2, 6)
    assert logits_partial.shape == (2, 6)


def test_raw_logits_not_probabilities(mock_auto_model):
    mock_auto_model.from_pretrained.return_value = FakeEncoder(hidden_size=768)
    model = DarijaBertClassifier(
        model_name="SI2M-Lab/DarijaBERT", dropout=0.1, num_labels=6
    )
    model.eval()

    input_ids = torch.randint(0, 1000, (2, 16), dtype=torch.long)
    attention_mask = torch.ones((2, 16), dtype=torch.long)
    logits = model(input_ids=input_ids, attention_mask=attention_mask)

    # Values are raw logits — sigmoid is not applied internally.
    probs = torch.sigmoid(logits)
    assert not torch.allclose(logits, probs)


def test_gradients_flow_through_head(mock_auto_model):
    mock_auto_model.from_pretrained.return_value = FakeEncoder(hidden_size=768)
    model = DarijaBertClassifier(
        model_name="SI2M-Lab/DarijaBERT", dropout=0.1, num_labels=6
    )
    model.train()

    input_ids = torch.randint(0, 1000, (2, 16), dtype=torch.long)
    attention_mask = torch.ones((2, 16), dtype=torch.long)
    logits = model(input_ids=input_ids, attention_mask=attention_mask)

    loss = logits.sum()
    loss.backward()

    assert model.classifier.weight.grad is not None
    assert model.classifier.bias.grad is not None
    assert model.classifier.weight.grad.abs().sum() > 0


def test_encoder_parameters_trainable(mock_auto_model):
    mock_auto_model.from_pretrained.return_value = FakeEncoder(hidden_size=768)
    model = DarijaBertClassifier(
        model_name="SI2M-Lab/DarijaBERT", dropout=0.1, num_labels=6
    )

    for param in model.encoder.parameters():
        assert param.requires_grad is True


def test_configurable_dropout(mock_auto_model):
    mock_auto_model.from_pretrained.return_value = FakeEncoder(hidden_size=768)
    model = DarijaBertClassifier(
        model_name="SI2M-Lab/DarijaBERT", dropout=0.3, num_labels=6
    )
    assert model.dropout.p == 0.3


def test_configurable_num_labels(mock_auto_model):
    mock_auto_model.from_pretrained.return_value = FakeEncoder(hidden_size=768)
    model = DarijaBertClassifier(
        model_name="SI2M-Lab/DarijaBERT", dropout=0.1, num_labels=4
    )
    assert model.num_labels == 4
    assert model.classifier.out_features == 4

    input_ids = torch.randint(0, 1000, (2, 16), dtype=torch.long)
    attention_mask = torch.ones((2, 16), dtype=torch.long)
    logits = model(input_ids=input_ids, attention_mask=attention_mask)
    assert logits.shape == (2, 4)


def test_model_name_and_dropout_from_config(mock_auto_model):
    """Verify constructor accepts values read from configs/experiment.yaml."""
    import yaml

    with open("configs/experiment.yaml") as f:
        cfg = yaml.safe_load(f)["darija_bert"]

    mock_auto_model.from_pretrained.return_value = FakeEncoder(hidden_size=768)
    model = DarijaBertClassifier(
        model_name=cfg["model_name"],
        dropout=cfg["hparams"]["dropout"],
        num_labels=len(cfg["labels"]),
    )
    assert model.model_name == "SI2M-Lab/DarijaBERT"
    assert model.dropout.p == 0.1
    assert model.num_labels == 6
