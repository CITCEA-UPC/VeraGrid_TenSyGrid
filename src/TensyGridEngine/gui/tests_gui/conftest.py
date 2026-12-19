"""Shared path configuration for TenSyGrid GUI test suite."""

from __future__ import annotations

import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
GUI_DIR = TESTS_DIR.parent
TENSYGRID_DIR = GUI_DIR.parent
SRC_DIR = TENSYGRID_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

for p in (str(SRC_DIR), str(TENSYGRID_DIR), str(GUI_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
