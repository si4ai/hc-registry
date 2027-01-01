#!/usr/bin/env python3
"""Verify SHA-256, Ed25519 signature, allowlist, runtime version, and ONNX inference."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hc_registry.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["smoke-test", *sys.argv[1:]]))
