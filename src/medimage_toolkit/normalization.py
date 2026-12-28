"""Intensity normalization for 2-D medical-style images.

All functions take and return plain nested lists of floats, never mutate their
input, and use only the standard library.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from ._validation import Image, flatten, validate_image


def min_max_normalize(
    image: Sequence[Sequence[float]],
    *,
    out_min: float = 0.0,
    out_max: float = 1.0,
) -> Image:
    """Scale intensities linearly into ``[out_min, out_max]``.

    A constant image (min == max) maps every pixel to ``out_min`` — there is
    no contrast to stretch, and this avoids a division by zero.

    Example:
        >>> min_max_normalize([[0, 5], [10, 5]])
        [[0.0, 0.5], [1.0, 0.5]]
    """
    if out_max <= out_min:
        raise ValueError(f"out_max ({out_max}) must be greater than out_min ({out_min})")
    img = validate_image(image)
    values = flatten(img)
    lo, hi = min(values), max(values)
    if hi == lo:
        return [[float(out_min) for _ in row] for row in img]
    scale = (out_max - out_min) / (hi - lo)
    return [[out_min + (v - lo) * scale for v in row] for row in img]


def z_score_normalize(
    image: Sequence[Sequence[float]],
    *,
    epsilon: float = 1e-8,
) -> Image:
    """Standardize intensities to zero mean and unit (population) variance.

    ``epsilon`` is added to the standard deviation for numerical stability;
    a constant image therefore maps to all zeros.

    Example:
        >>> z_score_normalize([[1, 1], [1, 1]])
        [[0.0, 0.0], [0.0, 0.0]]
    """
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    img = validate_image(image)
    values = flatten(img)
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    std = math.sqrt(variance)
    denom = std + epsilon
    return [[(v - mean) / denom for v in row] for row in img]


def percentile(values: Sequence[float], q: float) -> float:
    """Return the ``q``-th percentile (0-100) with linear interpolation.

    This matches the default ``linear`` method used by common numeric
    libraries, implemented here in pure Python.

    Example:
        >>> percentile([0, 10, 20, 30], 50)
        15.0
    """
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"q must be in [0, 100], got {q}")
    data = sorted(float(v) for v in values)
    if not data:
        raise ValueError("values must not be empty")
    if len(data) == 1:
        return data[0]
    rank = (q / 100.0) * (len(data) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return data[int(rank)]
    fraction = rank - low
    return data[low] * (1.0 - fraction) + data[high] * fraction


def percentile_clip(
    image: Sequence[Sequence[float]],
    *,
    lower: float = 1.0,
    upper: float = 99.0,
) -> Image:
    """Clip intensities to the ``[lower, upper]`` percentile range.

    Useful for taming outlier voxels/pixels before a subsequent
    :func:`min_max_normalize`. Values inside the range are unchanged.

    Example:
        >>> percentile_clip([[0, 50], [100, 1000]], lower=0, upper=50)
        [[0.0, 50.0], [75.0, 75.0]]
    """
    if lower > upper:
        raise ValueError(f"lower percentile ({lower}) must be <= upper ({upper})")
    img = validate_image(image)
    values = flatten(img)
    lo = percentile(values, lower)
    hi = percentile(values, upper)
    return [[min(max(v, lo), hi) for v in row] for row in img]


def percentile_normalize(
    image: Sequence[Sequence[float]],
    *,
    lower: float = 1.0,
    upper: float = 99.0,
    out_min: float = 0.0,
    out_max: float = 1.0,
) -> Image:
    """Percentile-clip, then min-max scale into ``[out_min, out_max]``.

    The scaling uses the percentile bounds themselves (not the clipped
    image's min/max), so the mapping is exactly the clipped range.
    """
    if out_max <= out_min:
        raise ValueError(f"out_max ({out_max}) must be greater than out_min ({out_min})")
    clipped = percentile_clip(image, lower=lower, upper=upper)
    values = flatten(validate_image(image))
    lo = percentile(values, lower)
    hi = percentile(values, upper)
    if hi == lo:
        return [[float(out_min) for _ in row] for row in clipped]
    scale = (out_max - out_min) / (hi - lo)
    return [[out_min + (v - lo) * scale for v in row] for row in clipped]
