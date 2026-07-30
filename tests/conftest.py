"""Shared pytest configuration.

Makes the project root importable as `backend.*` regardless of where
`pytest` is invoked from, without requiring the project to be `pip
install -e .`'d first.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
