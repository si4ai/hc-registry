#!/usr/bin/env python3
"""HEAD-check all non-yanked off-git download_url entries.

Broken links are recorded as status "unavailable" in the JSON report.
--summary-file appends a markdown summary (for $GITHUB_STEP_SUMMARY);
--status-out writes link-status.json for tools/build_catalog.py.
Python 3.10+ compatible; all logic lives here, not in workflow YAML.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hc_registry.links import check_registry_links, link_status_document, render_summary_markdown  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="check_links", description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=".", help="Registry repository root")
    parser.add_argument("--include-yanked", action="store_true")
    parser.add_argument("--timeout", type=int, default=15)
    parser.add_argument("--format", choices=["md", "json"], default="md")
    parser.add_argument("--summary-file", default=None, help="append markdown summary to this file")
    parser.add_argument("--status-out", default=None, help="write link-status.json availability map to this path")
    args = parser.parse_args(argv)

    report = check_registry_links(Path(args.root), include_yanked=args.include_yanked, timeout=args.timeout)
    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(render_summary_markdown(report))
    if args.summary_file:
        with open(args.summary_file, "a", encoding="utf-8") as fh:
            fh.write(render_summary_markdown(report) + "\n")
    if args.status_out:
        Path(args.status_out).write_text(json.dumps(link_status_document(report), indent=2) + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
