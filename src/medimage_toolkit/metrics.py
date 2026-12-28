"""Binary segmentation-mask metrics: Dice, IoU, sensitivity, specificity,
precision.

Masks are nested lists; any non-zero value is foreground. Empty-mask
conventions are explicit and documented per function — no metric here makes
any claim about a model, a dataset, or clinical performance; these are plain
overlap/counting formulas over the two masks you pass in.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ._validation import validate_mask, validate_same_shape


@dataclass(frozen=True)
class ConfusionCounts:
    """Pixel-wise confusion counts between a prediction and ground truth."""

    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int

    @property
    def total(self) -> int:
        """Total number of compared pixels."""
        return (
            self.true_positive
            + self.false_positive
            + self.false_negative
            + self.true_negative
        )


def confusion_counts(
    prediction: Sequence[Sequence[object]],
    ground_truth: Sequence[Sequence[object]],
) -> ConfusionCounts:
    """Count TP / FP / FN / TN between two same-shaped binary masks."""
    pred = validate_mask(prediction, name="prediction")
    truth = validate_mask(ground_truth, name="ground_truth")
    validate_same_shape(pred, truth)

    tp = fp = fn = tn = 0
    for pred_row, truth_row in zip(pred, truth, strict=True):
        for p, t in zip(pred_row, truth_row, strict=True):
            if p and t:
                tp += 1
            elif p and not t:
                fp += 1
            elif not p and t:
                fn += 1
            else:
                tn += 1
    return ConfusionCounts(tp, fp, fn, tn)


def dice_coefficient(
    prediction: Sequence[Sequence[object]],
    ground_truth: Sequence[Sequence[object]],
) -> float:
    """Dice similarity coefficient ``2TP / (2TP + FP + FN)``.

    Two empty masks score 1.0 (perfect agreement on "nothing here").
    """
    c = confusion_counts(prediction, ground_truth)
    denom = 2 * c.true_positive + c.false_positive + c.false_negative
    if denom == 0:
        return 1.0
    return (2 * c.true_positive) / denom


def iou(
    prediction: Sequence[Sequence[object]],
    ground_truth: Sequence[Sequence[object]],
) -> float:
    """Intersection over union (Jaccard) ``TP / (TP + FP + FN)``.

    Two empty masks score 1.0.
    """
    c = confusion_counts(prediction, ground_truth)
    denom = c.true_positive + c.false_positive + c.false_negative
    if denom == 0:
        return 1.0
    return c.true_positive / denom


def sensitivity(
    prediction: Sequence[Sequence[object]],
    ground_truth: Sequence[Sequence[object]],
) -> float:
    """Sensitivity / recall ``TP / (TP + FN)``.

    With no ground-truth foreground the ratio is undefined; this returns 1.0
    (nothing was missed) by documented convention.
    """
    c = confusion_counts(prediction, ground_truth)
    denom = c.true_positive + c.false_negative
    if denom == 0:
        return 1.0
    return c.true_positive / denom


def specificity(
    prediction: Sequence[Sequence[object]],
    ground_truth: Sequence[Sequence[object]],
) -> float:
    """Specificity ``TN / (TN + FP)``.

    With no ground-truth background this returns 1.0 by convention.
    """
    c = confusion_counts(prediction, ground_truth)
    denom = c.true_negative + c.false_positive
    if denom == 0:
        return 1.0
    return c.true_negative / denom


def precision(
    prediction: Sequence[Sequence[object]],
    ground_truth: Sequence[Sequence[object]],
) -> float:
    """Precision ``TP / (TP + FP)``.

    An empty prediction scores 1.0 when the ground truth is also empty, and
    0.0 when foreground existed but none of it was predicted.
    """
    c = confusion_counts(prediction, ground_truth)
    denom = c.true_positive + c.false_positive
    if denom == 0:
        return 1.0 if c.false_negative == 0 else 0.0
    return c.true_positive / denom


def all_metrics(
    prediction: Sequence[Sequence[object]],
    ground_truth: Sequence[Sequence[object]],
) -> dict[str, float]:
    """Return all five metrics as a dict, computed from one confusion pass.

    Example:
        >>> all_metrics([[1, 0], [0, 1]], [[1, 1], [0, 0]])
        {'dice': 0.5, 'iou': 0.3333333333333333, 'sensitivity': 0.5, 'specificity': 0.5, 'precision': 0.5}
    """
    c = confusion_counts(prediction, ground_truth)
    tp, fp, fn, tn = (
        c.true_positive,
        c.false_positive,
        c.false_negative,
        c.true_negative,
    )
    return {
        "dice": 1.0 if (2 * tp + fp + fn) == 0 else (2 * tp) / (2 * tp + fp + fn),
        "iou": 1.0 if (tp + fp + fn) == 0 else tp / (tp + fp + fn),
        "sensitivity": 1.0 if (tp + fn) == 0 else tp / (tp + fn),
        "specificity": 1.0 if (tn + fp) == 0 else tn / (tn + fp),
        "precision": (
            (1.0 if fn == 0 else 0.0) if (tp + fp) == 0 else tp / (tp + fp)
        ),
    }
