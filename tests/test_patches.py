"""Tests for 2-D patch extraction / reconstruction (synthetic arrays only)."""

import pytest

from medimage_toolkit import extract_patches, patch_positions, reconstruct_from_patches

IMAGE = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
]


def test_valid_patches_count_and_content():
    patches = extract_patches(IMAGE, patch_size=2, stride=2)
    assert len(patches) == 4
    assert patches[0].data == [[1.0, 2.0], [5.0, 6.0]]
    assert (patches[0].row, patches[0].col) == (0, 0)
    assert patches[-1].data == [[11.0, 12.0], [15.0, 16.0]]
    assert patches[-1].shape == (2, 2)


def test_overlapping_stride_positions():
    positions = patch_positions((4, 4), patch_size=3, stride=1)
    assert positions == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_rectangular_patch_and_stride():
    patches = extract_patches(IMAGE, patch_size=(2, 3), stride=(2, 1))
    assert len(patches) == 4  # rows {0,2} x cols {0,1}
    assert patches[1].data == [[2.0, 3.0, 4.0], [6.0, 7.0, 8.0]]


def test_valid_padding_oversized_patch_yields_nothing():
    assert extract_patches([[1, 2]], patch_size=4) == []


def test_constant_padding_covers_edges():
    # 5x5 image, 3x3 patches, stride 3: starts clamp to {0, 2} per axis.
    image = [[float(r * 5 + c) for c in range(5)] for r in range(5)]
    positions = patch_positions((5, 5), patch_size=3, stride=3, padding="constant")
    assert positions == [(0, 0), (0, 2), (2, 0), (2, 2)]
    patches = extract_patches(image, patch_size=3, stride=3, padding="constant")
    assert patches[-1].data[-1][-1] == 24.0  # bottom-right corner covered


def test_constant_padding_fills_oversized_patch():
    patches = extract_patches([[1]], patch_size=2, padding="constant", pad_value=-1)
    assert len(patches) == 1
    assert patches[0].data == [[1.0, -1.0], [-1.0, -1.0]]


def test_reconstruct_round_trip_non_overlapping():
    patches = extract_patches(IMAGE, patch_size=2, stride=2)
    rebuilt = reconstruct_from_patches(patches, (4, 4))
    assert rebuilt == [[float(v) for v in row] for row in IMAGE]


def test_reconstruct_round_trip_overlapping_averages_back():
    patches = extract_patches(IMAGE, patch_size=3, stride=1)
    rebuilt = reconstruct_from_patches(patches, (4, 4))
    for r in range(4):
        for c in range(4):
            assert rebuilt[r][c] == pytest.approx(float(IMAGE[r][c]))


def test_reconstruct_uncovered_pixels_get_fill_value():
    patches = extract_patches(IMAGE, patch_size=2, stride=4)  # only top-left
    rebuilt = reconstruct_from_patches(patches, (4, 4), fill_value=-9)
    assert rebuilt[3][3] == -9.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"patch_size": 0},
        {"patch_size": 2, "stride": 0},
        {"patch_size": (2,)},
        {"patch_size": 2, "padding": "reflect"},
    ],
)
def test_invalid_patch_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        extract_patches(IMAGE, **kwargs)
