"""Tests for windowing and histogram equalization (synthetic arrays only)."""

import pytest

from medimage_toolkit import (
    apply_window,
    compute_histogram,
    histogram_equalization,
    window_bounds,
)


def test_window_bounds():
    assert window_bounds(level=40, width=80) == (0.0, 80.0)
    assert window_bounds(level=0, width=10) == (-5.0, 5.0)


def test_window_bounds_rejects_non_positive_width():
    with pytest.raises(ValueError):
        window_bounds(level=0, width=0)


def test_apply_window_linear_and_clamped():
    assert apply_window([[-10, 0, 40, 80, 200]], level=40, width=80) == [
        [0.0, 0.0, 0.5, 1.0, 1.0]
    ]


def test_apply_window_custom_output_range():
    assert apply_window([[0, 80]], level=40, width=80, out_min=0, out_max=255) == [
        [0.0, 255.0]
    ]


def test_compute_histogram_counts_sum_to_pixels():
    counts = compute_histogram([[0, 0], [10, 10]], bins=2)
    assert counts == [2, 2]
    assert sum(counts) == 4


def test_compute_histogram_constant_image():
    assert compute_histogram([[5, 5]], bins=4) == [2, 0, 0, 0]


def test_histogram_equalization_two_levels():
    assert histogram_equalization([[0, 0], [10, 10]], bins=2) == [
        [0.0, 0.0],
        [1.0, 1.0],
    ]


def test_histogram_equalization_output_in_range_and_monotonic():
    image = [[0, 10, 20], [30, 40, 100]]
    result = histogram_equalization(image, bins=16)
    flat_in = [v for row in image for v in row]
    flat_out = [v for row in result for v in row]
    assert all(0.0 <= v <= 1.0 for v in flat_out)
    pairs = sorted(zip(flat_in, flat_out, strict=True))
    outputs = [out for _, out in pairs]
    assert outputs == sorted(outputs)  # brighter in -> not darker out


def test_histogram_equalization_constant_image():
    assert histogram_equalization([[9, 9], [9, 9]]) == [[0.0, 0.0], [0.0, 0.0]]


def test_histogram_equalization_rejects_single_bin():
    with pytest.raises(ValueError):
        histogram_equalization([[1, 2]], bins=1)
