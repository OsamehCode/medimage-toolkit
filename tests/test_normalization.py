"""Tests for intensity normalization (synthetic arrays only)."""

import math

import pytest

from medimage_toolkit import (
    min_max_normalize,
    percentile,
    percentile_clip,
    percentile_normalize,
    z_score_normalize,
)


def test_min_max_basic():
    assert min_max_normalize([[0, 5], [10, 5]]) == [[0.0, 0.5], [1.0, 0.5]]


def test_min_max_custom_range():
    assert min_max_normalize([[0, 10]], out_min=-1.0, out_max=1.0) == [[-1.0, 1.0]]


def test_min_max_constant_image_maps_to_out_min():
    assert min_max_normalize([[7, 7], [7, 7]], out_min=0.25) == [[0.25, 0.25], [0.25, 0.25]]


def test_min_max_rejects_bad_range():
    with pytest.raises(ValueError):
        min_max_normalize([[1]], out_min=1.0, out_max=1.0)


def test_min_max_does_not_mutate_input():
    image = [[0, 10]]
    min_max_normalize(image)
    assert image == [[0, 10]]


def test_z_score_zero_mean_unit_variance():
    result = z_score_normalize([[1, 2], [3, 4]])
    values = [v for row in result for v in row]
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    assert mean == pytest.approx(0.0, abs=1e-9)
    assert math.sqrt(variance) == pytest.approx(1.0, abs=1e-6)


def test_z_score_constant_image_is_zero():
    assert z_score_normalize([[3, 3], [3, 3]]) == [[0.0, 0.0], [0.0, 0.0]]


def test_percentile_linear_interpolation():
    assert percentile([0, 10, 20, 30], 0) == 0.0
    assert percentile([0, 10, 20, 30], 50) == 15.0
    assert percentile([0, 10, 20, 30], 100) == 30.0
    assert percentile([5], 90) == 5.0


def test_percentile_rejects_out_of_range_q():
    with pytest.raises(ValueError):
        percentile([1, 2], 101)


def test_percentile_clip():
    # 50th percentile of [0, 50, 100, 1000] interpolates to 75.
    assert percentile_clip([[0, 50], [100, 1000]], lower=0, upper=50) == [
        [0.0, 50.0],
        [75.0, 75.0],
    ]


def test_percentile_clip_rejects_inverted_bounds():
    with pytest.raises(ValueError):
        percentile_clip([[1]], lower=90, upper=10)


def test_percentile_normalize_clips_outlier_then_scales():
    result = percentile_normalize([[0, 50], [100, 1000]], lower=0, upper=75)
    flat = [v for row in result for v in row]
    assert min(flat) == pytest.approx(0.0)
    assert max(flat) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "bad",
    [[], [[]], [[1, 2], [3]], [[1, float("nan")]], [[1, float("inf")]], [["a"]]],
)
def test_invalid_images_raise(bad):
    with pytest.raises(ValueError):
        min_max_normalize(bad)
