"""Window level / window width (WL/WW) intensity mapping.

Windowing is the classic display transform for wide-dynamic-range images:
intensities at or below ``level - width / 2`` map to ``out_min``, intensities
at or above ``level + width / 2`` map to ``out_max``, and everything between
is scaled linearly.
"""

from __future__ import annotations

from collections.abc import Sequence

from ._validation import Image, validate_image


def window_bounds(level: float, width: float) -> tuple[float, float]:
    """Return the ``(low, high)`` intensity bounds for a window.

    Example:
        >>> window_bounds(level=40, width=80)
        (0.0, 80.0)
    """
    if width <= 0:
        raise ValueError(f"window width must be positive, got {width}")
    half = width / 2.0
    return (float(level) - half, float(level) + half)


def apply_window(
    image: Sequence[Sequence[float]],
    *,
    level: float,
    width: float,
    out_min: float = 0.0,
    out_max: float = 1.0,
) -> Image:
    """Apply a window level/width transform to a 2-D image.

    Args:
        image: Nested-list image of finite numbers.
        level: Center of the window (window level, WL).
        width: Width of the window (window width, WW); must be positive.
        out_min: Output value at/below the lower bound.
        out_max: Output value at/above the upper bound.

    Example:
        >>> apply_window([[0, 40, 80]], level=40, width=80)
        [[0.0, 0.5, 1.0]]
    """
    if out_max <= out_min:
        raise ValueError(f"out_max ({out_max}) must be greater than out_min ({out_min})")
    lo, hi = window_bounds(level, width)
    img = validate_image(image)
    scale = (out_max - out_min) / (hi - lo)
    return [
        [out_min + (min(max(v, lo), hi) - lo) * scale for v in row]
        for row in img
    ]
