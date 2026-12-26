"""Pytest configuration for the flux-hdc repository.

The Python modules of this project live at the repository root. Adding the
root to ``sys.path`` keeps ``import flux_hdc`` and ``import flux_sram_bake``
working no matter how pytest is invoked (``pytest``, ``python -m pytest``, or
from a sub-directory).
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)