import numpy as np

from ui.app import LABEL_ORDER, build_prediction_rows, label_order_matches


def test_metadata_label_order_accepts_list_and_tuple_without_reordering():
    assert label_order_matches({"label_order": list(LABEL_ORDER)})
    assert label_order_matches({"label_order": LABEL_ORDER})
    assert not label_order_matches({"label_order": list(reversed(LABEL_ORDER))})
    assert not label_order_matches({})


def test_demo_rows_preserve_label_order_and_apply_per_label_thresholds():
    probabilities = np.asarray([0.6, 0.3, 0.8, 0.4, 0.7, 0.2])
    thresholds = {
        "anger": 0.5,
        "disgust": 0.4,
        "fear": 0.75,
        "joy": 0.4,
        "sadness": 0.8,
        "surprise": 0.2,
    }

    rows = build_prediction_rows(
        [
            {
                "seed": 42,
                "probabilities": probabilities,
                "thresholds": thresholds,
            }
        ]
    )

    assert [row[1] for row in rows] == [
        "Anger",
        "Disgust",
        "Fear",
        "Joy",
        "Sadness",
        "Surprise",
    ]
    assert [row[4] for row in rows] == [
        "Activated",
        "Not activated",
        "Activated",
        "Activated",
        "Not activated",
        "Activated",
    ]
    assert [row[2] for row in rows] == list(probabilities)
    assert [row[0] for row in rows] == [42] * len(LABEL_ORDER)
