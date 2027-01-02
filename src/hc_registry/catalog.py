"""Static GitHub Pages catalog generator: site/index.json, site/index.html, site/llms.txt."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from hc_registry.validator import channel_membership, validate_registry
from typing import Any

REGISTRY_REPO_URL = "https://github.com/si4ai/hc-registry"
REGISTRY_ISSUES_URL = "https://github.com/si4ai/hc-registry/issues"
REGISTRY_SECURITY_REPORT_URL = "https://github.com/si4ai/hc-registry/security/advisories/new"
LINK_STATUS_FILE = "link-status.json"
PAGES_BASE_URL = "https://si4ai.github.io/hc-registry"


def build_catalog(
    root: Path,
    output_dir: Path | None = None,
    *,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build static searchable catalog (index.json, index.html, llms.txt) and mirror sparse index."""
    out = output_dir or (root / "site")

    # Fail closed: never publish a catalog for a registry that does not validate.
    validation = validate_registry(root)
    if not validation.ok:
        return {
            "ok": False,
            "output_dir": str(out),
            "bundle_count": 0,
            "files": [],
            "findings": [f.to_dict() for f in validation.findings],
        }
    out.mkdir(parents=True, exist_ok=True)

    link_status: dict[str, str] = {}
    status_path = root / LINK_STATUS_FILE
    if status_path.is_file():
        try:
            status_doc = json.loads(status_path.read_text(encoding="utf-8"))
            raw_status = status_doc.get("bundles", {}) if isinstance(status_doc, dict) else {}
            if isinstance(raw_status, dict):
                link_status = {str(k): str(v) for k, v in raw_status.items()}
        except ValueError:
            link_status = {}

    publishers: dict[str, dict[str, Any]] = {}
    pub_dir = root / "publishers"
    if pub_dir.is_dir():
        for pfile in sorted(pub_dir.glob("*.json")):
            pdata = json.loads(pfile.read_text(encoding="utf-8"))
            if isinstance(pdata, dict) and "org" in pdata:
                publishers[pdata["org"]] = pdata

    pointers = channel_membership(root)
    entries: list[dict[str, Any]] = []
    bundles_dir = root / "bundles"
    if bundles_dir.is_dir():
        for mpath in sorted(bundles_dir.rglob("*.json")):
            data = json.loads(mpath.read_text(encoding="utf-8"))
            rel = mpath.relative_to(root).as_posix()
            org = data["org"]
            name = data["name"]
            version = data["version"]
            pub = publishers.get(org, {})
            entries.append(
                {
                    "id": f"{org}/{name}@{version}",
                    "org": org,
                    "name": name,
                    "version": version,
                    "summary": data["summary"],
                    "task": data["task"],
                    "domain": data["domain"],
                    "license": data["license"],
                    "issues_url": data["issues_url"],
                    "bundle_format": data["bundle_format"],
                    "model_backend": data["model_backend"],
                    "operating_profile": data["operating_profile"],
                    "target_perf_range": data["target_perf_range"],
                    "min_runtime_version": data["min_runtime_version"],
                    "max_runtime_version": data.get("max_runtime_version"),
                    "feature_schema": data.get("feature_schema"),
                    # channels whose pointer names this version. empty means unpromoted:
                    # a version is never stable unless channels.stable names it.
                    "channels": [
                        ch
                        for ch in ("stable", "shadow")
                        if pointers.get((org, name), {}).get(ch) == version and not data.get("yanked", False)
                    ],
                    "opset": data.get("opset"),
                    "download_url": data["download_url"],
                    "sha256": data["sha256"],
                    "size_bytes": data["size_bytes"],
                    "key_id": data["key_id"],
                    "trusted_publisher": bool(pub.get("trusted", False)),
                    "yanked": bool(data.get("yanked", False)),
                    "link_status": link_status.get(f"{org}/{name}@{version}", "unknown"),
                    "yanked_reason": data.get("yanked_reason"),
                    "published_at": data["published_at"],
                    "manifest_path": rel,
                    "pull_command": f"curl -fsSL {PAGES_BASE_URL}/bundles/{org}/{name}/{version}.json",
                }
            )

    ts = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    index_doc = {
        "schema_version": "1.0",
        "generated_at": ts,
        "registry_repo_url": REGISTRY_REPO_URL,
        "registry_issues_url": REGISTRY_ISSUES_URL,
        "registry_security_report_url": REGISTRY_SECURITY_REPORT_URL,
        "trust_keys_url": f"{PAGES_BASE_URL}/trust-keys.json",
        "bundle_count": len(entries),
        "channels": {
            f"{org}/{name}": {"stable": ptr.get("stable"), "shadow": ptr.get("shadow")}
            for (org, name), ptr in sorted(pointers.items())
        },
        "bundles": entries,
    }

    (out / "index.json").write_text(json.dumps(index_doc, indent=2) + "\n", encoding="utf-8")
    (out / "index.html").write_text(_render_html(index_doc), encoding="utf-8")
    (out / "llms.txt").write_text(_render_llms_txt(len(entries)), encoding="utf-8")

    tk_src = root / "trust-keys.json"
    if tk_src.is_file():
        shutil.copy2(tk_src, out / "trust-keys.json")
    for subdir in ("publishers", "bundles", "schemas", "channels"):
        src_d = root / subdir
        dst_d = out / subdir
        if dst_d.exists():
            shutil.rmtree(dst_d)
        if src_d.is_dir():
            shutil.copytree(src_d, dst_d)

    return {
        "ok": True,
        "output_dir": str(out),
        "bundle_count": len(entries),
        "files": ["index.json", "index.html", "llms.txt"],
    }


def _render_llms_txt(bundle_count: int) -> str:
    return (
        "# si4ai/hc-registry\n"
        "> Public signed artifact registry index for hybrid-classifier (hc) bundles.\n\n"
        f"- Catalog JSON ({bundle_count} bundles): {PAGES_BASE_URL}/index.json\n"
        f"- Ed25519 Trust Keyring: {PAGES_BASE_URL}/trust-keys.json\n"
        f"- Sparse Bundle Manifests: {PAGES_BASE_URL}/bundles/<org>/<name>/<version>.json\n"
        f"- channel pointers: {PAGES_BASE_URL}/channels/<org>/<name>.json\n"
        f"- Publisher Ownership: {PAGES_BASE_URL}/publishers/<org>.json\n"
        f"- Agent Reference & Schemas: {REGISTRY_REPO_URL}/blob/main/README.md\n"
        f"- Security & Takedown Policy: {REGISTRY_REPO_URL}/blob/main/SECURITY.md\n"
        f"- Registry Escalation Issues: {REGISTRY_ISSUES_URL}\n"
        f"- Private Vulnerability Reporting: {REGISTRY_SECURITY_REPORT_URL}\n"
    )


def _render_html(index_doc: dict[str, Any]) -> str:
    embedded_json = json.dumps(index_doc).replace("</", "<\\/")
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>si4ai/hc-registry - Signed hybrid-classifier Bundle Catalog</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#3fb950; --bad:#f85149; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:ui-sans-serif,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--fg); line-height:1.5; }
  header { border-bottom:1px solid var(--border); padding:1.25rem 1.5rem; display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:1rem; }
  h1 { margin:0; font-size:1.35rem; }
  a { color:var(--accent); text-decoration:none; }
  a:hover { text-decoration:underline; }
  main { max-width:1100px; margin:0 auto; padding:1.25rem 1.5rem 3rem; }
  .controls { display:flex; flex-wrap:wrap; gap:0.75rem; margin-bottom:1.25rem; }
  input, select { background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:0.5rem 0.75rem; font-size:0.95rem; }
  input { flex:1 1 260px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(320px, 1fr)); gap:1rem; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:1rem; display:flex; flex-direction:column; gap:0.6rem; }
  .card.yanked { opacity:0.72; border-color:var(--bad); }
  .row { display:flex; flex-wrap:wrap; gap:0.4rem; align-items:center; }
  .badge { font-size:0.75rem; padding:0.15rem 0.5rem; border-radius:999px; border:1px solid var(--border); color:var(--muted); }
  .badge.trusted { border-color:var(--ok); color:var(--ok); }
  .badge.yanked { border-color:var(--bad); color:var(--bad); font-weight:600; }
  .badge.unavailable { border-color:var(--bad); color:var(--bad); font-weight:600; }
  .stats { display:grid; grid-template-columns:repeat(3,1fr); gap:0.4rem; background:#0d1117; border:1px solid var(--border); border-radius:6px; padding:0.5rem; font-size:0.82rem; }
  .stats div span { display:block; color:var(--muted); font-size:0.72rem; }
  pre { margin:0; background:#0d1117; border:1px solid var(--border); border-radius:6px; padding:0.5rem 0.65rem; font-size:0.82rem; overflow-x:auto; }
  .links { display:flex; justify-content:space-between; font-size:0.82rem; padding-top:0.25rem; border-top:1px solid var(--border); }
  .empty { color:var(--muted); padding:2rem 0; text-align:center; }
</style>
</head>
<body>
<header>
  <div>
    <h1>si4ai/hc-registry</h1>
    <div style="color:var(--muted);font-size:0.9rem;">Public signed artifact index for hybrid-classifier (hc) ONNX bundles</div>
  </div>
  <div class="row" style="font-size:0.88rem;">
    <a href="./index.json">index.json</a>
    <a href="./trust-keys.json">trust-keys.json</a>
    <a href="./llms.txt">llms.txt</a>
    <a href="__REGISTRY_ISSUES_URL__">Registry escalation</a>
    <a href="__REGISTRY_SECURITY_REPORT_URL__">Report a vulnerability privately</a>
  </div>
</header>
<main>
  <div class="controls">
    <input id="q" type="search" placeholder="Search bundles by org, name, task, domain, summary..." aria-label="Search bundles">
    <select id="task"><option value="">All tasks</option></select>
    <select id="domain"><option value="">All domains</option></select>
    <label class="row" style="font-size:0.88rem;color:var(--muted);"><input id="showYanked" type="checkbox"> Show yanked</label>
  </div>
  <div id="count" style="color:var(--muted);font-size:0.85rem;margin-bottom:0.75rem;"></div>
  <div id="grid" class="grid"></div>
</main>
<script>
const CATALOG = __EMBEDDED_JSON__;
const qEl = document.getElementById("q");
const taskEl = document.getElementById("task");
const domainEl = document.getElementById("domain");
const yankedEl = document.getElementById("showYanked");
const gridEl = document.getElementById("grid");
const countEl = document.getElementById("count");
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
}
const tasks = [...new Set(CATALOG.bundles.map(b => b.task))].sort();
const domains = [...new Set(CATALOG.bundles.map(b => b.domain))].sort();
tasks.forEach(t => { const o = document.createElement("option"); o.value = t; o.textContent = t; taskEl.appendChild(o); });
domains.forEach(d => { const o = document.createElement("option"); o.value = d; o.textContent = d; domainEl.appendChild(o); });
function render() {
  const q = qEl.value.trim().toLowerCase();
  const t = taskEl.value;
  const d = domainEl.value;
  const showYanked = yankedEl.checked;
  const list = CATALOG.bundles.filter(b => {
    if (b.yanked && !showYanked) return false;
    if (t && b.task !== t) return false;
    if (d && b.domain !== d) return false;
    if (q) {
      const hay = [b.id, b.summary, b.task, b.domain, b.license, b.model_backend].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
  countEl.textContent = list.length + " of " + CATALOG.bundles.length + " bundle version(s) shown";
  if (!list.length) {
    gridEl.innerHTML = '<div class="empty">No matching bundles published yet.</div>';
    return;
  }
  gridEl.innerHTML = list.map(b => {
    const tpr = b.target_perf_range || {};
    const perfText = (tpr.metric || "score") + ": " + (tpr.min ?? "?") + "-" + (tpr.max ?? "?");
    const latText = tpr.p95_latency_ms != null ? tpr.p95_latency_ms + " ms" : "n/a";
    const rtText = ">=" + b.min_runtime_version + (b.max_runtime_version ? ", <=" + b.max_runtime_version : "");
    return '<article class="card' + (b.yanked ? ' yanked' : '') + '">'
      + '<div class="row"><strong>' + esc(b.id) + '</strong>'
      + '<span class="badge">' + esc(b.license) + '</span>'
      + (b.trusted_publisher ? '<span class="badge trusted">verified</span>' : '')
      + (b.yanked ? '<span class="badge yanked">YANKED</span>' : '')
      + (b.link_status === 'unavailable' ? '<span class="badge unavailable">unavailable</span>' : '')
      + '</div>'
      + '<div style="font-size:0.9rem;color:var(--muted);">' + esc(b.summary) + '</div>'
      + '<div class="row"><span class="badge">' + esc(b.task) + '</span><span class="badge">' + esc(b.domain) + '</span><span class="badge">opset ' + esc(b.opset) + '</span></div>'
      + '<div class="stats"><div><span>Target</span>' + esc(perfText) + '</div><div><span>p95 latency</span>' + esc(latText) + '</div><div><span>hc-runtime</span>' + esc(rtText) + '</div></div>'
      + '<pre><code>' + esc(b.pull_command) + '</code></pre>'
      + '<div class="links"><a href="' + esc(b.issues_url) + '">Report an issue with this artifact</a><a href="__REGISTRY_ISSUES_URL__">Registry escalation</a></div>'
      + '</article>';
  }).join("");
}
[qEl, taskEl, domainEl, yankedEl].forEach(el => el.addEventListener("input", render));
render();
</script>
</body>
</html>
""".replace("__EMBEDDED_JSON__", embedded_json).replace("__REGISTRY_ISSUES_URL__", REGISTRY_ISSUES_URL).replace(
        "__REGISTRY_SECURITY_REPORT_URL__", REGISTRY_SECURITY_REPORT_URL
    )
