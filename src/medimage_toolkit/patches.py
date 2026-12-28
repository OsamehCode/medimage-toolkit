"""2-D patch extraction (and overlap-averaged reconstruction).

Patches are returned as :class:`Patch` objects carrying their data plus the
``(row, col)`` position of their top-left corner in the (possibly padded)
image coordinates, so callers can map results back to image space.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from ._validation import Image, validate_image

PaddingMode = Literal["valid", "constant"]


@dataclass(frozen=True)
class Patch:
    """One extracted patch and where it came from."""

    data: Image
    row: int
    col: int

    @property
    def shape(self) -> tuple[int, int]:
        """``(height, width)`` of the patch data."""
        return (len(self.data), len(self.data[0]) if self.data else 0)


def _as_pair(value: int | tuple[int, int], *, name: str) -> tuple[int, int]:
    if isinstance(value, int):
        pair = (value, value)
    else:
        if len(value) != 2:
            raise ValueError(f"{name} must be an int or a (height, width) pair")
        pair = (int(value[0]), int(value[1]))
    if pair[0] <= 0 or pair[1] <= 0:
        raise ValueError(f"{name} entries must be positive, got {pair}")
    return pair


def patch_positions(
    image_shape: tuple[int, int],
    patch_size: int | tuple[int, int],
    stride: int | tuple[int, int] = 1,
    *,
    padding: PaddingMode = "valid",
) -> list[tuple[int, int]]:
    """List top-left ``(row, col)`` positions for patches over an image.

    With ``padding="valid"`` only positions fully inside the image are
    returned (empty list if the patch is larger than the image). With
    ``padding="constant"`` the grid is extended so the far edges are covered:
    the last position on each axis is clamped so the patch ends exactly at
    the image edge, and positions may repeat the edge only once.
    """
    height, width = image_shape
    if height <= 0 or width <= 0:
        raise ValueError(f"image_shape entries must be positive, got {image_shape}")
    patch_h, patch_w = _as_pair(patch_size, name="patch_size")
    stride_h, stride_w = _as_pair(stride, name="stride")
    if padding not in ("valid", "constant"):
        raise ValueError(f"padding must be 'valid' or 'constant', got {padding!r}")

    def axis_starts(length: int, patch: int, step: int) -> list[int]:
        if padding == "valid":
            if patch > length:
                return []
            return list(range(0, length - patch + 1, step))
        # constant: cover the whole axis, clamping the final start so the
        # patch ends at (or, for oversized patches, beyond) the edge.
        last = max(length - patch, 0)
        starts = list(range(0, last + 1, step))
        if not starts or starts[-1] != last:
            starts.append(last)
        return starts

    rows = axis_starts(height, patch_h, stride_h)
    cols = axis_starts(width, patch_w, stride_w)
    return [(r, c) for r in rows for c in cols]


def extract_patches(
    image: Sequence[Sequence[float]],
    patch_size: int | tuple[int, int],
    stride: int | tuple[int, int] = 1,
    *,
    padding: PaddingMode = "valid",
    pad_value: float = 0.0,
) -> list[Patch]:
    """Extract 2-D patches from ``image`` in row-major order.

    Args:
        image: Nested-list image.
        patch_size: Patch height/width, or a single int for square patches.
        stride: Step between patch origins (int or ``(row, col)`` pair).
        padding: ``"valid"`` keeps only fully-inside patches;
            ``"constant"`` extends coverage to the image edges, filling any
            out-of-bounds area (only possible when a patch dimension exceeds
            the image) with ``pad_value``.
        pad_value: Fill value for padded area.

    Example:
        >>> patches = extract_patches([[1, 2, 3], [4, 5, 6]], 2, stride=1)
        >>> [p.data for p in patches]
        [[[1.0, 2.0], [4.0, 5.0]], [[2.0, 3.0], [5.0, 6.0]]]
    """
    img = validate_image(image)
    height, width = len(img), len(img[0])
    patch_h, patch_w = _as_pair(patch_size, name="patch_size")
    positions = patch_positions(
        (height, width), (patch_h, patch_w), stride, padding=padding
    )

    patches: list[Patch] = []
    for row, col in positions:
        data: Image = []
        for r in range(row, row + patch_h):
            line: list[float] = []
            for c in range(col, col + patch_w):
                if 0 <= r < height and 0 <= c < width:
                    line.append(img[r][c])
                else:
                    line.append(float(pad_value))
            data.append(line)
        patches.append(Patch(data=data, row=row, col=col))
    return patches


def reconstruct_from_patches(
    patches: Sequence[Patch],
    image_shape: tuple[int, int],
    *,
    fill_value: float = 0.0,
) -> Image:
    """Rebuild an image from patches, averaging overlapping regions.

    Pixels not covered by any patch get ``fill_value``. Patch areas falling
    outside ``image_shape`` are clipped.
    """
    height, width = image_shape
    if height <= 0 or width <= 0:
        raise ValueError(f"image_shape entries must be positive, got {image_shape}")

    sums = [[0.0] * width for _ in range(height)]
    counts = [[0] * width for _ in range(height)]
    for patch in patches:
        for dr, line in enumerate(patch.data):
            r = patch.row + dr
            if not 0 <= r < height:
                continue
            for dc, value in enumerate(line):
                c = patch.col + dc
                if 0 <= c < width:
                    sums[r][c] += value
                    counts[r][c] += 1
    return [
        [
            sums[r][c] / counts[r][c] if counts[r][c] else float(fill_value)
            for c in range(width)
        ]
        for r in range(height)
    ]
