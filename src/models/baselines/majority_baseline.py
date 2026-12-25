"""Per-label majority-class baseline for multi-label classification."""

from __future__ import annotations

import numpy as np


class MajorityBaseline:
    """Predict the most frequent binary class independently for each label."""

    def fit(self, y_train: np.ndarray) -> "MajorityBaseline":
        targets = np.asarray(y_train)
        if targets.ndim != 2 or not targets.shape[0]:
            raise ValueError("y_train must be a non-empty 2D array.")
        if not np.isin(targets, [0, 1]).all():
            raise ValueError("y_train must contain only binary values.")
        self.majority = (targets.mean(axis=0) > 0.5).astype(np.int32)
        self.prevalence = targets.mean(axis=0).astype(float)
        return self

    def predict(self, n_examples: int) -> np.ndarray:
        if not hasattr(self, "majority"):
            raise RuntimeError("Call fit before predict.")
        if n_examples < 0:
            raise ValueError("n_examples cannot be negative.")
        return np.tile(self.majority, (n_examples, 1))

    def predict_proba(self, n_examples: int) -> np.ndarray:
        if not hasattr(self, "prevalence"):
            raise RuntimeError("Call fit before predict_proba.")
        if n_examples < 0:
            raise ValueError("n_examples cannot be negative.")
        return np.tile(self.prevalence, (n_examples, 1))