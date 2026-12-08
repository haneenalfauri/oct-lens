"""Classification metrics with no heavy dependencies."""

from __future__ import annotations


def confusion_matrix(y_true: list[int], y_pred: list[int], num_classes: int) -> list[list[int]]:
    """Return a confusion matrix with true labels as rows and predictions as columns."""
    cm = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(y_true, y_pred, strict=True):
        cm[t][p] += 1
    return cm


def classification_metrics(y_true: list[int], y_pred: list[int], classes: list[str]) -> dict:
    """Accuracy, macro-F1, per-class precision/recall/F1 and the confusion matrix.

    Macro-F1 averages classes equally, so a small class such as DRUSEN counts as much
    as CNV. Accuracy alone would hide poor performance on minority classes.
    """
    k = len(classes)
    cm = confusion_matrix(y_true, y_pred, k)
    per_class, f1s = {}, []
    for i, name in enumerate(classes):
        tp = cm[i][i]
        fn = sum(cm[i]) - tp
        fp = sum(cm[r][i] for r in range(k)) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }

    total = len(y_true)
    correct = sum(cm[i][i] for i in range(k))
    return {
        "accuracy": round(correct / total, 4) if total else 0.0,
        "macro_f1": round(sum(f1s) / k, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def merge_classes(
    labels: list[int], classes: list[str], groups: dict[str, str]
) -> tuple[list[int], list[str]]:
    """Relabel class indices after merging classes, e.g. ``{"CNV": "AMD", "DRUSEN": "AMD"}``.

    Classes not named in ``groups`` keep their own name. Merged names keep first-seen order.
    """
    names = [groups.get(c, c) for c in classes]
    merged = list(dict.fromkeys(names))
    index = {name: i for i, name in enumerate(merged)}
    return [index[names[label]] for label in labels], merged
