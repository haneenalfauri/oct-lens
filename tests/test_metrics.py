import pytest

from octlens.utils.metrics import classification_metrics, confusion_matrix, merge_classes

CLASSES = ["A", "B", "C"]


def test_confusion_matrix_rows_are_true_labels():
    cm = confusion_matrix([0, 0, 1, 2], [0, 1, 1, 2], 3)
    assert cm == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


def test_perfect_predictions():
    m = classification_metrics([0, 1, 2, 2], [0, 1, 2, 2], CLASSES)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0


def test_macro_f1_penalizes_ignored_minority_class():
    y_true = [0] * 9 + [1]
    y_pred = [0] * 10
    m = classification_metrics(y_true, y_pred, ["major", "minor"])
    assert m["accuracy"] == 0.9
    assert m["per_class"]["minor"]["recall"] == 0.0
    assert m["macro_f1"] == pytest.approx((18 / 19) / 2, abs=1e-4)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        classification_metrics([0, 1], [0], CLASSES)


def test_merge_classes():
    classes = ["CNV", "DME", "DRUSEN", "NORMAL"]
    labels, merged = merge_classes([0, 1, 2, 3], classes, {"CNV": "AMD", "DRUSEN": "AMD"})
    assert merged == ["AMD", "DME", "NORMAL"]
    assert labels == [0, 1, 0, 2]
