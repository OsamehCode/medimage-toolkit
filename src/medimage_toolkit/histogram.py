"""Histogram computation and histogram equalization (pure Python)."""

from __future__ import annotations

from collections.abc import Sequence

from ._validation import Image, flatten, validate_image


def compute_histogram(
    image: Sequence[Sequence[float]],
    *,
    bins: int = 256,
    value_range: tuple[float, float] | None = None,
) -> list[int]:
    """Return per-bin pixel counts for ``image``.

    Bins are equal-width over ``value_range`` (default: the image's own
    min/max). The maximum value falls into the last bin. Values outside an
    explicitly given range are clamped into the edge bins.
    """
    if bins < 1:
        raise ValueError(f"bins must be >= 1, got {bins}")
    img = validate_image(image)
    values = flatten(img)
    lo, hi = value_range if value_range is not None else (min(values), max(values))
    if hi < lo:
        raise ValueError(f"value_range must satisfy low <= high, got {(lo, hi)}")
    counts = [0] * bins
    if hi == lo:
        counts[0] = len(values)
        return counts
    width = (hi - lo) / bins
    for v in values:
        index = int((v - lo) / width)
        index = min(max(index, 0), bins - 1)
        counts[index] += 1
    return counts


def histogram_equalization(
    image: Sequence[Sequence[float]],
    *,
    bins: int = 256,
    out_min: float = 0.0,
    out_max: float = 1.0,
) -> Image:
    """Equalize contrast via the image's cumulative distribution function.

    Intensities are quantized into ``bins`` equal-width bins over the image's
    own min/max range, then each bin is remapped through the normalized CDF
    (with the standard ``cdf_min`` correction) into ``[out_min, out_max]``.
    A constant image maps to ``out_min`` everywhere.

    Example:
        >>> histogram_equalization([[0, 0], [10, 10]], bins=2)
        [[0.0, 0.0], [1.0, 1.0]]
    """
    if bins < 2:
        raise ValueError(f"bins must be >= 2, got {bins}")
    if out_max <= out_min:
        raise ValueError(f"out_max ({out_max}) must be greater than out_min ({out_min})")
    img = validate_image(image)
    values = flatten(img)
    lo, hi = min(values), max(values)
    if hi == lo:
        return [[float(out_min) for _ in row] for row in img]

    counts = compute_histogram(img, bins=bins, value_range=(lo, hi))
    total = len(values)

    cdf: list[int] = []
    running = 0
    for count in counts:
        running += count
        cdf.append(running)
    cdf_min = next(c for c in cdf if c > 0)
    denom = total - cdf_min

    width = (hi - lo) / bins

    def bin_index(v: float) -> int:
        return min(max(int((v - lo) / width), 0), bins - 1)

    if denom == 0:  # all pixels in a single bin despite lo != hi (defensive)
        return [[float(out_min) for _ in row] for row in img]

    lut = [
        out_min + ((c - cdf_min) / denom) * (out_max - out_min) if c > 0 else float(out_min)
        for c in cdf
    ]
    return [[lut[bin_index(v)] for v in row] for row in img]
