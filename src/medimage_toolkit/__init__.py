"""medimage-toolkit — generic medical-image preprocessing & evaluation utilities.

Pure-Python (standard library only), nested-list in / nested-list out:

- intensity normalization (min-max, z-score, percentile clipping)
- window level / width mapping
- histogram equalization
- binary mask metrics (Dice, IoU, sensitivity, specificity, precision)
- 2-D patch extraction and overlap-averaged reconstruction

Research and education only. This is not a medical device and must not be
used for diagnosis or any clinical purpose.
"""

from .histogram import compute_histogram, histogram_equalization
from .metrics import (
    ConfusionCounts,
    all_metrics,
    confusion_counts,
    dice_coefficient,
    iou,
    precision,
    sensitivity,
    specificity,
)
from .normalization import (
    min_max_normalize,
    percentile,
    percentile_clip,
    percentile_normalize,
    z_score_normalize,
)
from .patches import Patch, extract_patches, patch_positions, reconstruct_from_patches
from .windowing import apply_window, window_bounds

__version__ = "0.1.0"

__all__ = [
    "ConfusionCounts",
    "Patch",
    "__version__",
    "all_metrics",
    "apply_window",
    "compute_histogram",
    "confusion_counts",
    "dice_coefficient",
    "extract_patches",
    "histogram_equalization",
    "iou",
    "min_max_normalize",
    "patch_positions",
    "percentile",
    "percentile_clip",
    "percentile_normalize",
    "precision",
    "reconstruct_from_patches",
    "sensitivity",
    "specificity",
    "window_bounds",
    "z_score_normalize",
]
