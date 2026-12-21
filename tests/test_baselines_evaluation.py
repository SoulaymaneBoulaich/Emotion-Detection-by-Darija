"""Focused tests for the scratch baselines and evaluation helpers."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.error_analysis import analyze_errors, infer_error_cause
from src.evaluation.metrics import aggregate_seed_metrics, evaluate_multilabel
from src.models.baselines.majority_baseline import MajorityBaseline


LABELS = ["anger", "disgust", "fear"]


def test_multilabel_metrics_include_target_macro_and_all_label_micro():
    truth = np.array([[1, 0, 0], [0, 1, 1]], dtype=np.int32)
    prediction = np.array([[1, 0, 0], [0, 0, 1]], dtype=np.int32)

    metrics = evaluate_multilabel(truth, prediction, LABELS, ["anger", "fear"])

    assert metrics["per_emotion"]["disgust"]["recall"] == 0.0
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert metrics["micro_f1"] == pytest.approx(4 / 5)


def test_seed_aggregation_uses_sample_standard_deviation():
    first = evaluate_multilabel(
        np.array([[1, 0, 0]]), np.array([[1, 0, 0]]), LABELS
    )
    second = evaluate_multilabel(
        np.array([[1, 0, 0]]), np.array([[0, 0, 0]]), LABELS
    )

    summary = aggregate_seed_metrics([first, second])

    assert summary["n_seeds"] == 2
    assert summary["macro_f1"]["mean"] == pytest.approx(1 / 6)
    assert summary["macro_f1"]["std"] == pytest.approx(1 / (3 * 2 ** 0.5))


def test_majority_baseline_predicts_per_label_majority_and_rejects_unfit():
    model = MajorityBaseline()
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(2)

    model.fit(np.array([[0, 1], [0, 0], [1, 0]], dtype=np.int32))

    np.testing.assert_array_equal(model.predict(3), [[0, 0], [0, 0], [0, 0]])
    assert model.predict_proba(1).shape == (1, 2)


def test_error_analysis_reports_label_errors_and_heuristic_causes():
    analysis = analyze_errors(
        ["سلام hello", "مزيان بزاف ههههه"],
        np.array([[1, 0], [0, 1]], dtype=np.int32),
        np.array([[0, 0], [1, 1]], dtype=np.int32),
        ["anger", "joy"],
        sample_ids=["a", "b"],
    )

    assert analysis["n_errors"] == 2
    assert set(analysis["by_cause"]) == {"code_switching", "possible_sarcasm"}
    assert analysis["cause_counts"]["code_switching"] == 1
    assert analysis["errors"][0]["cause"] == "code_switching"
    assert analysis["errors"][0]["false_negative_labels"] == "anger"
    assert analysis["errors"][1]["cause"] == "possible_sarcasm"
    assert infer_error_cause("worddddd", []) == "spelling_variation"
    assert infer_error_cause("دواوير", []) == "other_or_needs_manual_review"
    assert infer_error_cause("wow!!!!!", []) == "other_or_needs_manual_review"


def test_bilstm_vocabulary_encodes_unknown_and_empty_text():
    torch = pytest.importorskip("torch")
    from src.models.baselines.bilstm import build_vocabulary, encode_texts

    vocabulary = build_vocabulary(["دارجة hello"])
    ids, lengths = encode_texts(["hello unseen", ""], vocabulary, max_length=4)

    assert ids.shape == (2, 4)
    assert lengths.tolist() == [2, 1]
    assert ids[0, 1].item() == vocabulary["<unk>"]
    assert ids.dtype == torch.long


def test_integrated_gradients_scopes_cudnn_disable_to_attribution(monkeypatch):
    torch = pytest.importorskip("torch")
    captum_attr = pytest.importorskip("captum.attr")
    from src.models.baselines.bilstm import (
        BiLSTMClassifier,
        integrated_gradients_attribution,
    )

    vocabulary = {"<pad>": 0, "<unk>": 1, "hello": 2, "world": 3}
    model = BiLSTMClassifier(
        vocabulary_size=len(vocabulary),
        num_labels=2,
        embedding_dim=4,
        hidden_size=4,
    )
    original_enabled = torch.backends.cudnn.enabled
    attribute = captum_attr.IntegratedGradients.attribute
    observed_enabled_states = []

    def check_attribute_context(self, *args, **kwargs):
        observed_enabled_states.append(torch.backends.cudnn.enabled)
        return attribute(self, *args, **kwargs)

    monkeypatch.setattr(
        captum_attr.IntegratedGradients,
        "attribute",
        check_attribute_context,
    )
    attributions = integrated_gradients_attribution(
        model,
        vocabulary,
        "hello world",
        label_index=0,
        steps=2,
        device="cpu",
    )

    assert observed_enabled_states == [False]
    assert torch.backends.cudnn.enabled == original_enabled
    assert [item["token"] for item in attributions] == ["hello", "world"]


def test_cooccurrence_and_single_emotion_charts_are_written(tmp_path):
    pytest.importorskip("matplotlib")
    from src.evaluation.charts import (
        plot_label_cooccurrence,
        plot_single_emotion_confusion,
    )

    truth = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int32)
    prediction = np.array([[1, 0], [0, 0], [1, 0]], dtype=np.int32)
    cooccurrence_path = tmp_path / "cooccurrence.png"
    confusion_path = tmp_path / "confusion.png"

    plot_label_cooccurrence(truth, prediction, ["anger", "joy"], str(cooccurrence_path))
    plot_single_emotion_confusion(truth, prediction, ["anger", "joy"], str(confusion_path))

    assert cooccurrence_path.stat().st_size > 0
    assert confusion_path.stat().st_size > 0
