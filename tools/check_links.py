#!/usr/bin/env python3
"""HEAD-check all non-yanked off-git download_url entries."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hc_registry.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["check-links", *sys.argv[1:]]))
