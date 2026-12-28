"""Synthetic demo: ``python -m medimage_toolkit``.

Builds a small synthetic phantom (a bright disk on a gradient background —
no real image data of any kind), runs it through the preprocessing chain,
thresholds it into a mask, and scores that mask against the known synthetic
ground truth. Everything printed here is derived from that toy array.
"""

from __future__ import annotations

import math

from . import (
    all_metrics,
    apply_window,
    extract_patches,
    histogram_equalization,
    min_max_normalize,
    percentile_normalize,
    reconstruct_from_patches,
    z_score_normalize,
)

SIZE = 16
CENTER = 7.5
RADIUS = 4.0


def synthetic_phantom() -> tuple[list[list[float]], list[list[int]]]:
    """Return a synthetic image (gradient + bright disk) and its true mask."""
    image: list[list[float]] = []
    mask: list[list[int]] = []
    for r in range(SIZE):
        image_row: list[float] = []
        mask_row: list[int] = []
        for c in range(SIZE):
            background = 20.0 + 2.0 * c + 1.0 * r  # gentle gradient
            # Deterministic pseudo-noise so the toy threshold is imperfect,
            # like any real pipeline stage would be.
            noise = ((r * 7 + c * 13) % 11 - 5) * 4.0
            inside = math.hypot(r - CENTER, c - CENTER) <= RADIUS
            image_row.append(background + noise + (90.0 if inside else 0.0))
            mask_row.append(1 if inside else 0)
        image.append(image_row)
        mask.append(mask_row)
    return image, mask


def _stats(name: str, image: list[list[float]]) -> str:
    values = [v for row in image for v in row]
    mean = sum(values) / len(values)
    return f"{name:<28} min={min(values):7.3f}  max={max(values):7.3f}  mean={mean:7.3f}"


def main() -> None:
    """Run the synthetic end-to-end demo and print a short report."""
    image, truth = synthetic_phantom()
    print("medimage-toolkit — synthetic demo (no real image data)")
    print(f"phantom: {SIZE}x{SIZE} gradient + bright disk, "
          f"foreground pixels={sum(sum(row) for row in truth)}")
    print()
    print(_stats("raw", image))
    print(_stats("min_max_normalize", min_max_normalize(image)))
    print(_stats("z_score_normalize", z_score_normalize(image)))
    print(_stats("percentile_normalize(2,98)", percentile_normalize(image, lower=2, upper=98)))
    print(_stats("apply_window(WL=90,WW=120)", apply_window(image, level=90, width=120)))
    print(_stats("histogram_equalization", histogram_equalization(image)))
    print()

    normalized = min_max_normalize(image)
    predicted = [[1 if v >= 0.5 else 0 for v in row] for row in normalized]
    metrics = all_metrics(predicted, truth)
    print("threshold mask @0.5 vs synthetic ground truth:")
    for key in ("dice", "iou", "sensitivity", "specificity", "precision"):
        print(f"  {key:<12} {metrics[key]:.4f}")
    print()

    patches = extract_patches(normalized, patch_size=8, stride=4, padding="constant")
    rebuilt = reconstruct_from_patches(patches, (SIZE, SIZE))
    max_error = max(
        abs(rebuilt[r][c] - normalized[r][c])
        for r in range(SIZE)
        for c in range(SIZE)
    )
    print(f"patches: {len(patches)} patches of 8x8 (stride 4, constant padding)")
    print(f"reconstruction max abs error: {max_error:.2e}")


if __name__ == "__main__":
    main()
