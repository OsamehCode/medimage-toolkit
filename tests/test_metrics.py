"""Tests for binary mask metrics (synthetic masks only)."""

import pytest

from medimage_toolkit import (
    all_metrics,
    confusion_counts,
    dice_coefficient,
    iou,
    precision,
    sensitivity,
    specificity,
)

PRED = [[1, 0], [0, 1]]
TRUTH = [[1, 1], [0, 0]]


def test_confusion_counts():
    counts = confusion_counts(PRED, TRUTH)
    assert (counts.true_positive, counts.false_positive) == (1, 1)
    assert (counts.false_negative, counts.true_negative) == (1, 1)
    assert counts.total == 4


def test_known_values():
    assert dice_coefficient(PRED, TRUTH) == pytest.approx(0.5)
    assert iou(PRED, TRUTH) == pytest.approx(1 / 3)
    assert sensitivity(PRED, TRUTH) == pytest.approx(0.5)
    assert specificity(PRED, TRUTH) == pytest.approx(0.5)
    assert precision(PRED, TRUTH) == pytest.approx(0.5)


def test_perfect_match_scores_one():
    mask = [[1, 0], [0, 1]]
    assert all(value == 1.0 for value in all_metrics(mask, mask).values())


def test_both_empty_masks_score_one():
    empty = [[0, 0], [0, 0]]
    assert dice_coefficient(empty, empty) == 1.0
    assert iou(empty, empty) == 1.0
    assert precision(empty, empty) == 1.0


def test_empty_prediction_with_foreground_truth():
    empty = [[0, 0]]
    truth = [[1, 0]]
    assert dice_coefficient(empty, truth) == 0.0
    assert sensitivity(empty, truth) == 0.0
    assert precision(empty, truth) == 0.0
    assert specificity(empty, truth) == 1.0


def test_nonzero_and_bool_values_count_as_foreground():
    assert dice_coefficient([[255, True]], [[1, 1]]) == 1.0


def test_all_metrics_keys_and_consistency():
    metrics = all_metrics(PRED, TRUTH)
    assert set(metrics) == {"dice", "iou", "sensitivity", "specificity", "precision"}
    assert metrics["dice"] == dice_coefficient(PRED, TRUTH)
    assert metrics["iou"] == iou(PRED, TRUTH)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        dice_coefficient([[1, 0]], [[1], [0]])


def test_ragged_mask_raises():
    with pytest.raises(ValueError):
        iou([[1], [1, 0]], [[1], [0, 1]])
