"""Unit tests for src/models/darija_bert/threshold_tuning.py (CPU only).

No model downloads are required. Tests use synthetic probabilities and labels
to verify threshold selection logic end-to-end.
"""

from __future__ import annotations

import json
import os
import tempfile
from unittest.mock import patch

import numpy as np
import pytest

from src.models.darija_bert.threshold_tuning import (
    apply_thresholds,
    DEFAULT_GRID,
    DEFAULT_THRESHOLD,
    load_thresholds,
    save_thresholds,
    tune_thresholds,
)

LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]


# ---------------------------------------------------------------------------
# Helper: build a synthetic dev set where the optimal threshold is known
# ---------------------------------------------------------------------------
def _make_known_threshold_dataset():
    """Build probs/labels where anger's optimal threshold is clearly 0.5.

    For anger: positives have high probs (>=0.7), negatives have low probs
    (<=0.3). Any threshold in [0.3, 0.7) gives perfect F1=1.0. The tie-break
    rule picks the threshold closest to 0.5.
    """
    rng = np.random.RandomState(42)
    n = 100

    # anger: clear separation
    anger_probs = np.concatenate([
        rng.uniform(0.7, 0.95, size=40),   # positives
        rng.uniform(0.05, 0.25, size=60),  # negatives
    ])
    anger_labels = np.concatenate([
        np.ones(40, dtype=np.float32),
        np.zeros(60, dtype=np.float32),
    ])

    # disgust: moderate separation, optimal around 0.4
    disgust_probs = np.concatenate([
        rng.uniform(0.45, 0.8, size=30),
        rng.uniform(0.1, 0.35, size=70),
    ])
    disgust_labels = np.concatenate([
        np.ones(30, dtype=np.float32),
        np.zeros(70, dtype=np.float32),
    ])

    probs = np.column_stack([anger_probs, disgust_probs] + [
        rng.uniform(0.0, 1.0, size=n) for _ in range(4)
    ])
    labels = np.column_stack([anger_labels, disgust_labels] + [
        rng.randint(0, 2, size=n).astype(np.float32) for _ in range(4)
    ])

    return probs, labels


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_tune_thresholds_known_optimal():
    """Synthetic data where anger has a clearly known optimal threshold."""
    probs, labels = _make_known_threshold_dataset()
    thresholds = tune_thresholds(probs, labels, LABELS)

    assert "anger" in thresholds
    assert "disgust" in thresholds

    # anger: all thresholds in [0.25, 0.7) give perfect F1=1.0,
    # tie-break picks closest to 0.5 -> exactly 0.5 (in grid).
    assert thresholds["anger"] == pytest.approx(0.5, abs=1e-6)

    # disgust: verify it's within the grid and sensible.
    assert 0.05 <= thresholds["disgust"] <= 0.95
    assert thresholds["disgust"] in DEFAULT_GRID


def test_tune_thresholds_independent_per_label():
    """Each label gets its own threshold, not a shared one."""
    probs, labels = _make_known_threshold_dataset()
    thresholds = tune_thresholds(probs, labels, LABELS)

    # All labels present.
    assert set(thresholds.keys()) == set(LABELS)
    assert len(thresholds) == len(LABELS)

    # Values should be in [0, 1].
    for label, thresh in thresholds.items():
        assert 0.0 <= thresh <= 1.0, f"{label} threshold {thresh} out of range"


def test_tune_thresholds_tie_break_toward_05():
    """When multiple thresholds give the same max F1, pick closest to 0.5."""
    n = 50
    # Perfect separation: positives at 0.9, negatives at 0.1.
    # Any threshold in [0.1, 0.9) gives F1=1.0. Closest to 0.5 is 0.5.
    probs = np.column_stack([
        np.concatenate([np.ones(25) * 0.9, np.zeros(25) * 0.1]),
        np.concatenate([np.ones(25) * 0.9, np.zeros(25) * 0.1]),
    ])
    labels = np.column_stack([
        np.concatenate([np.ones(25), np.zeros(25)]),
        np.concatenate([np.ones(25), np.zeros(25)]),
    ])

    thresholds = tune_thresholds(probs, labels, ["label_a", "label_b"])
    assert thresholds["label_a"] == pytest.approx(0.5, abs=1e-6)
    assert thresholds["label_b"] == pytest.approx(0.5, abs=1e-6)


def test_tune_thresholds_tie_break_lower_when_equidistant():
    """When two thresholds are equally distant from 0.5, pick the lower one."""
    n = 40
    # Construct data where thresholds 0.4 and 0.6 both give perfect F1=1.0,
    # and 0.5 is NOT in the grid (or gives lower F1).
    # Use a custom grid with only 0.4 and 0.6.
    probs = np.column_stack([
        np.concatenate([np.ones(20) * 0.9, np.zeros(20) * 0.1]),
    ])
    labels = np.column_stack([
        np.concatenate([np.ones(20), np.zeros(20)]),
    ])

    custom_grid = np.array([0.4, 0.6])
    thresholds = tune_thresholds(probs, labels, ["x"], grid=custom_grid)

    # Both 0.4 and 0.6 give F1=1.0, equidistant from 0.5 -> pick lower (0.4).
    assert thresholds["x"] == pytest.approx(0.4, abs=1e-6)


def test_tune_thresholds_no_positives_fallback():
    """Label with no positives gets threshold 0.5 and a warning."""
    n = 50
    probs = np.column_stack([
        np.random.RandomState(1).uniform(0.0, 1.0, size=n),
        np.random.RandomState(2).uniform(0.0, 1.0, size=n),
    ])
    # label_a has no positives; label_b has positives.
    labels = np.column_stack([
        np.zeros(n, dtype=np.float32),
        np.concatenate([np.ones(10), np.zeros(n - 10)]),
    ])

    with patch("src.models.darija_bert.threshold_tuning.warnings.warn") as mock_warn:
        thresholds = tune_thresholds(probs, labels, ["label_a", "label_b"])

    assert thresholds["label_a"] == pytest.approx(DEFAULT_THRESHOLD, abs=1e-6)
    mock_warn.assert_called_once()
    assert "no positive examples" in str(mock_warn.call_args).lower()


def test_tune_thresholds_all_positives_tie_break():
    """All-positive labels: tie-break rule (max F1 → closest to 0.5 → lower).

    With all-positive ground truth, any threshold that predicts all-positive
    yields F1=1.0. The selected threshold must be the one closest to 0.5
    among all thresholds giving F1=1.0.

    Case A: All probs >= 0.5 → threshold 0.5 itself gives F1=1.0 (distance 0
    to 0.5), so it is selected.
    Case B: All probs >= 0.8, custom grid [0.3, 0.7] → both give F1=1.0,
    equidistant from 0.5 → pick lower (0.3).
    """
    # Case A: all probs >= 0.5 → threshold 0.5 predicts all-positive → F1=1.0
    n = 40
    probs_a = np.full((n, 1), 0.7)
    labels_a = np.ones((n, 1), dtype=np.float32)
    thresholds_a = tune_thresholds(probs_a, labels_a, ["all_pos"])
    assert thresholds_a["all_pos"] == pytest.approx(0.5, abs=1e-6), (
        f"Expected 0.5 (closest to itself), got {thresholds_a['all_pos']}"
    )

    # Case B: all probs >= 0.8 → both 0.3 and 0.7 give F1=1.0,
    # equidistant from 0.5 → pick lower (0.3).
    probs_b = np.full((n, 1), 0.8)
    labels_b = np.ones((n, 1), dtype=np.float32)
    custom_grid = np.array([0.3, 0.7])
    thresholds_b = tune_thresholds(probs_b, labels_b, ["all_pos"], grid=custom_grid)
    assert thresholds_b["all_pos"] == pytest.approx(0.3, abs=1e-6), (
        f"Expected 0.3 (lower of tied thresholds), got {thresholds_b['all_pos']}"
    )


def test_tune_thresholds_shape_validation():
    """Validate probs/labels shapes."""
    probs_1d = np.array([0.1, 0.2, 0.3])
    labels_1d = np.array([0, 1, 0])

    with pytest.raises(ValueError, match="2D"):
        tune_thresholds(probs_1d, labels_1d, ["x"])

    probs_mismatch = np.zeros((5, 2))
    labels_mismatch = np.zeros((5, 3))
    with pytest.raises(ValueError, match="shape"):
        tune_thresholds(probs_mismatch, labels_mismatch, ["a", "b", "c"])

    probs_empty = np.zeros((5, 0))
    labels_empty = np.zeros((5, 0))
    with pytest.raises(ValueError):
        tune_thresholds(probs_empty, labels_empty, [])


def test_tune_thresholds_invalid_probabilities():
    """Reject non-finite or out-of-range probabilities."""
    n = 10
    labels = np.zeros((n, 1), dtype=np.float32)

    probs_nan = np.full((n, 1), np.nan)
    with pytest.raises(ValueError, match="non-finite"):
        tune_thresholds(probs_nan, labels, ["x"])

    probs_neg = np.full((n, 1), -0.1)
    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        tune_thresholds(probs_neg, labels, ["x"])

    probs_gt1 = np.full((n, 1), 1.1)
    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        tune_thresholds(probs_gt1, labels, ["x"])


def test_tune_thresholds_invalid_labels():
    """Reject non-binary labels."""
    probs = np.random.RandomState(5).uniform(0, 1, (10, 1))
    labels_bad = np.full((10, 1), 2.0, dtype=np.float32)
    with pytest.raises(ValueError, match="binary"):
        tune_thresholds(probs, labels_bad, ["x"])


def test_tune_thresholds_label_names_mismatch():
    """Reject label_names length != num columns."""
    probs = np.zeros((5, 2))
    labels = np.zeros((5, 2))
    with pytest.raises(ValueError, match="length"):
        tune_thresholds(probs, labels, ["only_one"])


def test_tune_thresholds_grid_validation():
    """Reject invalid grid values."""
    probs = np.random.RandomState(6).uniform(0, 1, (10, 1))
    labels = np.zeros((10, 1), dtype=np.float32)

    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        tune_thresholds(probs, labels, ["x"], grid=np.array([-0.1, 0.5]))

    with pytest.raises(ValueError, match="at least one"):
        tune_thresholds(probs, labels, ["x"], grid=np.array([]))


def test_apply_thresholds_correct_output():
    """apply_thresholds produces correct binary outputs."""
    probs = np.array([
        [0.9, 0.2],
        [0.4, 0.8],
        [0.6, 0.3],
    ])
    thresholds = {"anger": 0.5, "disgust": 0.5}

    preds = apply_thresholds(probs, thresholds, label_names=["anger", "disgust"])
    expected = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.int64)
    assert np.array_equal(preds, expected)
    assert preds.dtype == np.int64
    assert np.all((preds == 0) | (preds == 1))


def test_apply_thresholds_threshold_validation():
    """Validate threshold values in apply_thresholds."""
    probs = np.random.RandomState(7).uniform(0, 1, (5, 2))

    # Threshold out of range.
    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        apply_thresholds(probs, {"anger": 1.5, "disgust": 0.5})

    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        apply_thresholds(probs, {"anger": -0.1, "disgust": 0.5})

    # Wrong number of thresholds.
    with pytest.raises(ValueError, match="one threshold per label"):
        apply_thresholds(probs, {"anger": 0.5})


def test_apply_thresholds_with_label_names():
    """apply_thresholds with explicit label_names maps keys to columns by name."""
    probs = np.array([
        [0.9, 0.2],
        [0.4, 0.8],
        [0.6, 0.3],
    ])

    # Different thresholds per label to expose column-order dependence.
    thresholds = {"anger": 0.3, "disgust": 0.6}

    # With label_names matching column order: col 0 = anger (0.3), col 1 = disgust (0.6)
    preds = apply_thresholds(probs, thresholds, label_names=["anger", "disgust"])
    expected = np.array([[1, 0], [1, 1], [1, 0]], dtype=np.int64)
    assert np.array_equal(preds, expected)
    assert preds.dtype == np.int64

    # Same thresholds but different label_names order should produce
    # different results, proving explicit name-to-column mapping.
    preds_swapped = apply_thresholds(
        probs, thresholds, label_names=["disgust", "anger"]
    )
    # col 0 = disgust (0.6), col 1 = anger (0.3)
    expected_swapped = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int64)
    assert np.array_equal(preds_swapped, expected_swapped)


def test_apply_thresholds_label_names_missing_key():
    """apply_thresholds with label_names raises KeyError for missing threshold."""
    probs = np.array([[0.9, 0.2], [0.4, 0.8]])
    thresholds = {"anger": 0.5}  # missing "disgust"

    with pytest.raises(KeyError, match="No threshold provided"):
        apply_thresholds(probs, thresholds, label_names=["anger", "disgust"])


def test_apply_thresholds_label_names_length_mismatch():
    """apply_thresholds with label_names raises ValueError on length mismatch."""
    probs = np.array([[0.9, 0.2], [0.4, 0.8]])
    thresholds = {"anger": 0.5, "disgust": 0.5}

    with pytest.raises(ValueError, match="label_names length"):
        apply_thresholds(probs, thresholds, label_names=["anger"])


def test_apply_thresholds_preserves_input():
    """apply_thresholds must not modify the input probabilities."""
    probs = np.array([
        [0.9, 0.2],
        [0.4, 0.8],
    ])
    probs_copy = probs.copy()
    thresholds = {"anger": 0.5, "disgust": 0.5}
    apply_thresholds(probs, thresholds)
    assert np.array_equal(probs, probs_copy)


def test_apply_thresholds_shape_validation():
    """Reject non-2D probs in apply_thresholds."""
    probs_1d = np.array([0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="2D"):
        apply_thresholds(probs_1d, {"x": 0.5})


def test_save_load_round_trip():
    """JSON save/load preserves thresholds exactly."""
    thresholds = {"anger": 0.42, "disgust": 0.31, "fear": 0.67}

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "thresholds.json")
        save_thresholds(thresholds, path)
        assert os.path.isfile(path)

        loaded = load_thresholds(path)
        assert loaded == thresholds
        assert all(isinstance(v, float) for v in loaded.values())


def test_save_thresholds_creates_parent_dirs():
    """save_thresholds creates parent directories when needed."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "sub", "dir", "thresholds.json")
        save_thresholds({"anger": 0.5}, path)
        assert os.path.isfile(path)


def test_save_thresholds_validation():
    """save_thresholds validates input."""
    with pytest.raises(ValueError, match="non-empty"):
        save_thresholds({}, "/tmp/whatever.json")

    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        save_thresholds({"anger": 1.5}, "/tmp/whatever.json")


def test_load_thresholds_missing_file():
    """load_thresholds raises FileNotFoundError for missing files."""
    with pytest.raises(FileNotFoundError):
        load_thresholds("/tmp/nonexistent_thresholds.json")


def test_load_thresholds_malformed_json():
    """load_thresholds raises ValueError for malformed JSON."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "bad.json")
        with open(path, "w") as f:
            f.write("{not valid json")

        with pytest.raises(ValueError, match="Malformed JSON"):
            load_thresholds(path)


def test_load_thresholds_invalid_structure():
    """load_thresholds validates JSON structure."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Not a dict.
        path = os.path.join(tmpdir, "list.json")
        with open(path, "w") as f:
            json.dump([0.5, 0.3], f)
        with pytest.raises(ValueError, match="non-empty JSON object"):
            load_thresholds(path)

        # Empty dict.
        path2 = os.path.join(tmpdir, "empty.json")
        with open(path2, "w") as f:
            json.dump({}, f)
        with pytest.raises(ValueError, match="non-empty JSON object"):
            load_thresholds(path2)

        # Non-numeric threshold.
        path3 = os.path.join(tmpdir, "nonnum.json")
        with open(path3, "w") as f:
            json.dump({"anger": "high"}, f)
        with pytest.raises(ValueError, match="numeric"):
            load_thresholds(path3)

        # Out-of-range threshold.
        path4 = os.path.join(tmpdir, "oor.json")
        with open(path4, "w") as f:
            json.dump({"anger": 1.5}, f)
        with pytest.raises(ValueError, match=r"within \[0, 1\]"):
            load_thresholds(path4)


def test_returns_dict_with_all_labels():
    """tune_thresholds returns a dict keyed by all label names."""
    probs, labels = _make_known_threshold_dataset()
    thresholds = tune_thresholds(probs, labels, LABELS)

    assert isinstance(thresholds, dict)
    assert set(thresholds.keys()) == set(LABELS)
    for label in LABELS:
        assert isinstance(thresholds[label], float)


def test_thresholds_in_grid():
    """All selected thresholds are from the default grid."""
    probs, labels = _make_known_threshold_dataset()
    thresholds = tune_thresholds(probs, labels, LABELS)

    for label, thresh in thresholds.items():
        assert thresh in DEFAULT_GRID, f"{label} threshold {thresh} not in grid"


if __name__ == "__main__":
    import sys
    pytest.main([__file__, "-v"])
