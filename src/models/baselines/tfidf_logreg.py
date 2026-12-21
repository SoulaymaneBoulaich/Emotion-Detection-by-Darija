"""Character TF-IDF and one-vs-rest logistic-regression baseline."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline


def build_tfidf_logreg(
    random_state: int = 42,
    min_df: int = 2,
    ngram_range: tuple = (2, 5),
) -> Pipeline:
    """Build the character n-gram TF-IDF model used for Darija text."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=ngram_range,
                    min_df=min_df,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            (
                "classifier",
                OneVsRestClassifier(
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    )
                ),
            ),
        ]
    )


def fit_tfidf_logreg(
    texts: Sequence[str],
    y_train: np.ndarray,
    random_state: int = 42,
    min_df: int = 2,
    ngram_range: tuple = (2, 5),
) -> Pipeline:
    """Fit and return the TF-IDF/logistic-regression baseline."""
    targets = np.asarray(y_train)
    if targets.ndim != 2 or len(texts) != targets.shape[0]:
        raise ValueError("texts and y_train must have the same number of rows.")
    if not len(texts):
        raise ValueError("Cannot fit the baseline on an empty training set.")
    model = build_tfidf_logreg(random_state, min_df, ngram_range)
    model.fit(list(texts), targets)
    return model


def predict_tfidf_logreg(
    model: Pipeline, texts: Sequence[str], threshold: float = 0.5
) -> tuple:
    """Return binary predictions and class probabilities."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")
    probabilities = np.asarray(model.predict_proba(list(texts)))
    return (probabilities >= threshold).astype(np.int32), probabilities