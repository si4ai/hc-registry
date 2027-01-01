#!/usr/bin/env python3
"""Build static GitHub Pages catalog (site/index.json, site/index.html, site/llms.txt)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hc_registry.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["build-catalog", *sys.argv[1:]]))
