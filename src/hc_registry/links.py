"""Weekly link-rot HEAD checker for non-yanked off-git download_url entries."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass
class LinkCheckItem:
    bundle_id: str
    manifest_path: str
    url: str
    ok: bool
    status_code: int | None
    error: str | None = None
    status: str = "available"

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "manifest_path": self.manifest_path,
            "url": self.url,
            "ok": self.ok,
            "status_code": self.status_code,
            "status": self.status,
            "error": self.error,
        }


def default_head_fetcher(url: str, timeout: int = 15) -> tuple[bool, int | None, str | None]:
    headers = {"User-Agent": "hc-registry-link-check/0.1"}
    req = urllib.request.Request(url, method="HEAD", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            code = getattr(resp, "status", 200)
            return (200 <= code < 400, code, None)
    except urllib.error.HTTPError as exc:
        if exc.code == 405:
            get_req = urllib.request.Request(url, method="GET", headers={**headers, "Range": "bytes=0-0"})
            try:
                with urllib.request.urlopen(get_req, timeout=timeout) as resp:
                    code = getattr(resp, "status", 200)
                    return (200 <= code < 400, code, None)
            except urllib.error.HTTPError as exc2:
                return (False, exc2.code, f"HTTP {exc2.code}")
            except Exception as exc2:
                return (False, None, str(exc2))
        return (False, exc.code, f"HTTP {exc.code}")
    except Exception as exc:
        return (False, None, str(exc))


def check_registry_links(
    root: Path,
    *,
    include_yanked: bool = False,
    timeout: int = 15,
    fetcher: Callable[[str, int], tuple[bool, int | None, str | None]] | None = None,
) -> dict[str, Any]:
    """Check download_url health for all non-yanked bundle manifests."""
    head_fn = fetcher or default_head_fetcher
    bundles_dir = root / "bundles"
    results: list[LinkCheckItem] = []

    if bundles_dir.is_dir():
        for mpath in sorted(bundles_dir.rglob("*.json")):
            data = json.loads(mpath.read_text(encoding="utf-8"))
            if data.get("yanked") is True and not include_yanked:
                continue
            rel = mpath.relative_to(root).as_posix()
            bid = f"{data.get('org', '?')}/{data.get('name', '?')}@{data.get('version', '?')}"
            url = data.get("download_url", "")
            ok, status, err = head_fn(url, timeout)
            results.append(
                LinkCheckItem(
                    bundle_id=bid,
                    manifest_path=rel,
                    url=url,
                    ok=ok,
                    status_code=status,
                    error=err,
                    status="available" if ok else "unavailable",
                )
            )

    broken = [r for r in results if not r.ok]
    return {
        "ok": len(broken) == 0,
        "checked": len(results),
        "broken_count": len(broken),
        "unavailable_count": len(broken),
        "items": [r.to_dict() for r in results],
    }


def link_status_document(report: dict[str, Any], checked_at: str | None = None) -> dict[str, Any]:
    """Compact per-bundle availability map consumed by build_catalog (link-status.json)."""
    from datetime import datetime, timezone

    bundles = {item["bundle_id"]: item["status"] for item in report.get("items", [])}
    return {
        "schema_version": "1.0",
        "checked_at": checked_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bundles": bundles,
    }


def render_summary_markdown(report: dict[str, Any]) -> str:
    """Markdown job summary for the weekly link-rot workflow."""
    lines = [
        "### Weekly Link-Rot Report",
        "- Checked: " + str(report.get("checked", 0)),
        "- Broken: " + str(report.get("broken_count", 0)),
    ]
    for item in report.get("items", []):
        if not item.get("ok"):
            detail = item.get("error") or item.get("status_code")
            lines.append(
                "- UNAVAILABLE: " + str(item.get("bundle_id")) + " -> " + str(item.get("url")) + " (" + str(detail) + ")"
            )
    return "\n".join(lines)
