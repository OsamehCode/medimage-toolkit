<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:000000,100:1a1a1a&height=180&section=header&text=medimage-toolkit&fontSize=42&fontColor=ffffff&animation=fadeIn" width="100%" alt="medimage-toolkit" />

<a href="https://git.io/typing-svg"><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=19&duration=2600&pause=900&color=C0C0C0&center=true&vCenter=true&width=780&lines=Generic+medical-image+preprocessing+utilities;Normalization+%C2%B7+Windowing+%C2%B7+Histogram+equalization;Dice+%C2%B7+IoU+%C2%B7+Sensitivity+%C2%B7+Specificity+%C2%B7+Precision;Pure+Python+%E2%80%94+zero+runtime+dependencies" alt="Typing SVG" /></a>

<br/>

<img src="https://img.shields.io/badge/Python-3.11%2B-000000?style=for-the-badge&logo=python&logoColor=ffffff&labelColor=1a1a1a" alt="Python 3.11+" />
<img src="https://img.shields.io/badge/License-MIT-333333?style=for-the-badge&labelColor=000000" alt="MIT License" />
<img src="https://img.shields.io/badge/Status-Alpha-555555?style=for-the-badge&labelColor=1a1a1a" alt="Status: Alpha" />
<img src="https://img.shields.io/badge/Dependencies-None-000000?style=for-the-badge&labelColor=333333" alt="No dependencies" />
<img src="https://img.shields.io/badge/Tests-pytest-1a1a1a?style=for-the-badge&logo=pytest&logoColor=ffffff&labelColor=000000" alt="Tests: pytest" />

</div>

> [!WARNING]
> **Disclaimer — research and education only.**
> `medimage-toolkit` is a generic image-processing utility library. It is
> **not a medical device**, is **not for diagnosis or any clinical use**, and
> makes no clinical claims of any kind. It ships with no patient data and no
> disease-specific logic — every example and test uses small synthetic arrays.
> Do not use it to make decisions about any person's health.

---

## Overview

Small, dependency-free building blocks that show up again and again in
medical-image research pipelines — intensity normalization, display windowing,
contrast equalization, segmentation-mask scoring, and patch extraction —
implemented in **pure Python** on plain nested lists.

Why nested lists and zero dependencies? The formulas stay readable, auditable,
and runnable anywhere Python 3.11+ runs: no install friction, no version
conflicts, and nothing hidden inside a compiled library. If you already work
with NumPy, array-like inputs are accepted (values are read through `float()`);
NumPy itself is never imported.

**Honest scope:** this is an early alpha (`0.1.0`). It handles **2-D** images
only, reads no file formats (no DICOM/NIfTI I/O), and pure-Python loops will be
slower than a vectorized library on large images. It is a clear, tested
reference implementation of generic utilities — not a clinical or production
imaging platform.

## Features

| Area | Functions |
|---|---|
| **Normalization** | `min_max_normalize`, `z_score_normalize`, `percentile_clip`, `percentile_normalize`, `percentile` |
| **Windowing** | `apply_window` (window level / width), `window_bounds` |
| **Histogram** | `histogram_equalization`, `compute_histogram` |
| **Mask metrics** | `dice_coefficient`, `iou`, `sensitivity`, `specificity`, `precision`, `all_metrics`, `confusion_counts` |
| **Patches** | `extract_patches` (stride + `valid`/`constant` padding), `patch_positions`, `reconstruct_from_patches` (overlap-averaged) |

Design rules across the whole API:

- **Nested list in, nested list out** — inputs are never mutated.
- **Type hints and docstrings everywhere**, with doctest-verified examples.
- **Explicit edge-case conventions** — constant images, empty masks, and
  oversized patches behave in documented ways instead of dividing by zero.
- **Strict validation** — ragged, empty, or non-finite inputs raise
  `ValueError` with a message that says exactly what was wrong.

## Quickstart

```bash
git clone https://github.com/OsamehCode/medimage-toolkit.git
cd medimage-toolkit

# Install (editable) — zero runtime dependencies
python -m pip install -e .

# Run the synthetic demo (no real image data involved)
python -m medimage_toolkit

# Run the test suite
python -m pip install -e ".[dev]"
python -m pytest
```

No install step handy? The source layout also works directly:

```bash
PYTHONPATH=src python -m medimage_toolkit
PYTHONPATH=src python examples/demo.py
```

## Usage

```python
from medimage_toolkit import (
    all_metrics,
    apply_window,
    extract_patches,
    histogram_equalization,
    min_max_normalize,
    percentile_normalize,
    z_score_normalize,
)

image = [[0, 40, 80],
         [20, 60, 100],
         [10, 50, 90]]

min_max_normalize(image)
# [[0.0, 0.4, 0.8],
#  [0.2, 0.6, 1.0],
#  [0.1, 0.5, 0.9]]

apply_window(image, level=40, width=80)   # WL=40, WW=80 -> range [0, 80]
# [[0.0, 0.5, 1.0],
#  [0.25, 0.75, 1.0],
#  [0.125, 0.625, 1.0]]

z_score_normalize(image)                  # zero mean, unit variance
percentile_normalize(image, lower=2, upper=98)  # clip outliers, then scale
histogram_equalization(image, bins=256)   # CDF-based contrast equalization

# Binary mask metrics (any non-zero value counts as foreground)
prediction   = [[1, 0], [0, 1]]
ground_truth = [[1, 1], [0, 0]]
all_metrics(prediction, ground_truth)
# {'dice': 0.5, 'iou': 0.3333333333333333, 'sensitivity': 0.5,
#  'specificity': 0.5, 'precision': 0.5}

# Patch extraction with stride and edge-covering padding
patches = extract_patches(image, patch_size=2, stride=1, padding="constant")
len(patches)                 # 4
patches[0].data              # [[0.0, 40.0], [20.0, 60.0]]
(patches[0].row, patches[0].col)  # (0, 0) — origin in image coordinates
```

### Demo output

`python -m medimage_toolkit` builds a synthetic 16×16 phantom (gradient +
bright disk + deterministic noise), runs the preprocessing chain, thresholds
it into a mask, scores it against the known synthetic ground truth, and
verifies a patch round-trip:

```text
medimage-toolkit — synthetic demo (no real image data)
phantom: 16x16 gradient + bright disk, foreground pixels=52

raw                          min=  0.000  max=158.000  mean= 60.703
min_max_normalize            min=  0.000  max= 1.000  mean=  0.384
z_score_normalize            min= -1.535  max= 2.461  mean=  0.000
percentile_normalize(2,98)   min=  0.000  max= 1.000  mean= 0.364
apply_window(WL=90,WW=120)   min=  0.000  max= 1.000  mean=  0.271
histogram_equalization       min=  0.000  max= 1.000  mean= 0.505

threshold mask @0.5 vs synthetic ground truth:
  dice         0.9905
  iou          0.9811
  sensitivity  1.0000
  specificity  0.9951
  precision    0.9811

patches: 9 patches of 8x8 (stride 4, constant padding)
reconstruction max abs error: 0.00e+00
```

These numbers describe only that toy synthetic array and a fixed 0.5
threshold — they are a smoke test of the formulas, not a performance claim
about any model or dataset.

## Project structure

```text
medimage-toolkit/
├── src/
│   └── medimage_toolkit/
│       ├── __init__.py        # public API re-exports
│       ├── __main__.py        # synthetic demo: python -m medimage_toolkit
│       ├── _validation.py     # shared 2-D image/mask validation
│       ├── normalization.py   # min-max, z-score, percentile clip/normalize
│       ├── windowing.py       # window level / width mapping
│       ├── histogram.py       # histogram + equalization
│       ├── metrics.py         # Dice, IoU, sensitivity, specificity, precision
│       └── patches.py         # patch extraction + reconstruction
├── tests/                     # pytest suite (synthetic arrays only)
├── examples/
│   └── demo.py                # runnable synthetic example
├── .github/workflows/ci.yml   # pytest on Python 3.11 / 3.12
├── pyproject.toml             # src layout, zero runtime dependencies
├── LICENSE                    # MIT
└── README.md
```

## Roadmap

Planned, not yet implemented — listed so the current scope stays honest:

- [ ] 3-D volume variants of normalization and patch extraction
- [ ] Optional NumPy adapter (still zero required dependencies)
- [ ] CLAHE (contrast-limited adaptive histogram equalization)
- [ ] Boundary metrics (e.g. Hausdorff distance) for binary masks
- [ ] Per-channel handling for multi-channel 2-D images

## Author

**Osameh Zabihizadeh** — Software Engineer at Vision Vanguard, Qeshm, Iran

- LinkedIn: [linkedin.com/in/osameh-zabihizadeh](https://www.linkedin.com/in/osameh-zabihizadeh)
- GitHub: [github.com/OsamehCode](https://github.com/OsamehCode)

## License

Released under the [MIT License](LICENSE).

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1a1a1a,100:000000&height=110&section=footer&animation=fadeIn" width="100%" alt="" />

</div>
