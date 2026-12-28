"""Shared input validation for 2-D array-like images and masks.

The toolkit deliberately works on plain nested sequences (``list[list[float]]``)
so it has zero runtime dependencies. Anything that behaves like a sequence of
sequences of numbers — including a NumPy array, if the caller already has one —
is accepted, but NumPy is never imported here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Image = list[list[float]]
Mask = list[list[int]]


def validate_image(image: Sequence[Sequence[float]], *, name: str = "image") -> Image:
    """Return ``image`` as a rectangular ``list[list[float]]`` or raise.

    Raises:
        ValueError: If the image is empty, ragged, or contains non-finite or
            non-numeric values.
    """
    if isinstance(image, (str, bytes)) or not isinstance(image, Sequence):
        raise ValueError(f"{name} must be a 2-D sequence of numbers")
    if len(image) == 0:
        raise ValueError(f"{name} must not be empty")

    rows: Image = []
    width: int | None = None
    for r, row in enumerate(image):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise ValueError(f"{name}[{r}] must be a sequence of numbers")
        if width is None:
            width = len(row)
            if width == 0:
                raise ValueError(f"{name} rows must not be empty")
        elif len(row) != width:
            raise ValueError(
                f"{name} must be rectangular: row 0 has {width} columns, "
                f"row {r} has {len(row)}"
            )
        converted: list[float] = []
        for c, value in enumerate(row):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                # Accept other real-number-like objects (e.g. numpy scalars)
                # via float() without importing numpy.
                try:
                    value = float(value)  # type: ignore[arg-type]
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{name}[{r}][{c}] is not a number: {value!r}") from exc
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"{name}[{r}][{c}] must be finite, got {number!r}")
            converted.append(number)
        rows.append(converted)
    return rows


def validate_mask(mask: Sequence[Sequence[object]], *, name: str = "mask") -> Mask:
    """Return ``mask`` as a rectangular ``list[list[int]]`` of 0/1 values.

    Any non-zero numeric value counts as foreground (1); zero is background.
    Booleans are accepted as 1/0.
    """
    if isinstance(mask, (str, bytes)) or not isinstance(mask, Sequence):
        raise ValueError(f"{name} must be a 2-D sequence")
    if len(mask) == 0:
        raise ValueError(f"{name} must not be empty")

    rows: Mask = []
    width: int | None = None
    for r, row in enumerate(mask):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise ValueError(f"{name}[{r}] must be a sequence")
        if width is None:
            width = len(row)
            if width == 0:
                raise ValueError(f"{name} rows must not be empty")
        elif len(row) != width:
            raise ValueError(
                f"{name} must be rectangular: row 0 has {width} columns, "
                f"row {r} has {len(row)}"
            )
        converted: list[int] = []
        for c, value in enumerate(row):
            if isinstance(value, bool):
                converted.append(1 if value else 0)
                continue
            try:
                number = float(value)  # type: ignore[arg-type]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name}[{r}][{c}] is not a number: {value!r}") from exc
            if not math.isfinite(number):
                raise ValueError(f"{name}[{r}][{c}] must be finite, got {number!r}")
            converted.append(1 if number != 0.0 else 0)
        rows.append(converted)
    return rows


def validate_same_shape(a: Sequence[Sequence[object]], b: Sequence[Sequence[object]],
                        *, a_name: str = "prediction", b_name: str = "ground_truth") -> None:
    """Raise ``ValueError`` unless two validated 2-D arrays share a shape."""
    if len(a) != len(b) or (a and b and len(a[0]) != len(b[0])):
        shape_a = (len(a), len(a[0]) if a else 0)
        shape_b = (len(b), len(b[0]) if b else 0)
        raise ValueError(f"shape mismatch: {a_name} is {shape_a}, {b_name} is {shape_b}")


def flatten(image: Sequence[Sequence[float]]) -> list[float]:
    """Flatten a validated 2-D image into a row-major list of floats."""
    return [value for row in image for value in row]
