"""DarijaBERT classifier for multilabel emotion detection.

Architecture:

    Input IDs + Attention Mask
        |
        v
    DarijaBERT Encoder (AutoModel)
        |
        v
    Last Hidden State
        |
        v
    CLS Token Representation (last_hidden_state[:, 0, :])
        |
        v
    Dropout
        |
        v
    Linear Classification Head (num_labels logits)
        |
        v
    Raw logits [batch_size, num_labels]

The pretrained encoder remains trainable. No sigmoid or softmax is applied
inside the model — raw logits are returned for use with BCEWithLogitsLoss.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel


class DarijaBertClassifier(nn.Module):
    """Multilabel emotion classifier built on a pretrained DarijaBERT encoder.

    Parameters
    ----------
    model_name : str
        Hugging Face model identifier for the pretrained DarijaBERT encoder.
    dropout : float
        Dropout probability applied to the CLS representation before the
        classification head.
    num_labels : int
        Number of emotion labels (default 6).
    """

    def __init__(
        self,
        model_name: str,
        dropout: float = 0.1,
        num_labels: int = 6,
    ) -> None:
        super().__init__()

        self.model_name = model_name
        self.num_labels = num_labels

        # Pretrained encoder (trainable by default; parameters are not frozen).
        self.encoder = AutoModel.from_pretrained(model_name)

        # Read hidden dimension dynamically from the encoder config.
        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

        # Standard PyTorch initialization for the classification head.
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run a forward pass.

        Parameters
        ----------
        input_ids : torch.Tensor, shape [batch_size, seq_len]
        attention_mask : torch.Tensor, shape [batch_size, seq_len]

        Returns
        -------
        logits : torch.Tensor, shape [batch_size, num_labels]
            Raw logits (no sigmoid / softmax applied).
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        cls_repr = outputs.last_hidden_state[:, 0, :]
        cls_repr = self.dropout(cls_repr)
        logits = self.classifier(cls_repr)
        return logits
