"""Runnable synthetic example for medimage-toolkit.

Usage (from the repository root, after ``pip install -e .``)::

    python examples/demo.py

Without installing, point PYTHONPATH at the source tree instead::

    PYTHONPATH=src python examples/demo.py

The demo uses a fully synthetic phantom — no real image data — and prints
preprocessing statistics, mask metrics against the known synthetic ground
truth, and a patch extraction / reconstruction check.
"""

from medimage_toolkit.__main__ import main

if __name__ == "__main__":
    main()
