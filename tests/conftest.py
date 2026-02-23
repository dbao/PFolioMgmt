"""Pytest bootstrap for stable local imports and data file paths."""

import os
import sys
from pathlib import Path


TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent

# Ensure local package imports work even when pytest is executed from tests/.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Keep the historical tests' cwd-dependent fixture paths working.
os.chdir(TESTS_DIR)
