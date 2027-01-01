"""CLI entry point for hc-registry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hc_registry import __version__
from hc_registry.catalog import build_catalog
from hc_registry.links import check_registry_links
from hc_registry.smoke import DEFAULT_RUNTIME_VERSION, smoke_test_bundle
from hc_registry.validator import git_pr_file_changes, validate_registry


def _print_result(data: dict, fmt: str) -> None:
    if fmt == "json":
        print(json.dumps(data, indent=2))
        return
    ok = data.get("ok", False)
    status = "PASS" if ok else "FAIL"
    print(f"status: {status}")
    for k, v in data.items():
        if k in ("ok", "findings", "items"):
            continue
        print(f"- {k}: {v}")
    for f in data.get("findings", []):
        print(f"- [{f['code']}] {f['path']}: {f['message']}")
    for item in data.get("items", []):
        if not item.get("ok"):
            print(f"- [BROKEN] {item['bundle_id']} ({item['url']}): {item.get('error')}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hc-registry", description="hc-registry validation, smoke-test, link-rot, and catalog CLI.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate registry schemas, keyring, and namespace ownership.")
    p_val.add_argument("--root", default=".", help="Registry repository root")
    p_val.add_argument("--pr-actor", default=None, help="GitHub actor opening the PR")
    p_val.add_argument("--pr-teams", default="", help="Comma-separated GitHub org/team slugs for PR actor")
    p_val.add_argument("--changed-files", nargs="*", default=None, help="Added/modified file paths in PR")
    p_val.add_argument("--deleted-files", nargs="*", default=None, help="Deleted file paths in PR")
    p_val.add_argument("--base-ref", default=None, help="PR base commit; enables immutability and publisher-ownership diff checks")
    p_val.add_argument("--head-ref", default="HEAD", help="PR head commit used with --base-ref when --changed-files is omitted")
    p_val.add_argument("--format", choices=["md", "json"], default="md")

    p_smoke = sub.add_parser("smoke-test", help="Verify SHA-256, Ed25519 signature, allowlist, runtime version, and ONNX inference.")
    p_smoke.add_argument("manifest", help="Path to bundles/<org>/<name>/<version>.json")
    p_smoke.add_argument("--trust-keys", default="trust-keys.json", help="Path to trust-keys.json")
    p_smoke.add_argument("--local-bundle", default=None, help="Local bundle archive path (offline/test mode)")
    p_smoke.add_argument("--runtime-version", default=DEFAULT_RUNTIME_VERSION, help="Target hc-runtime version")
    p_smoke.add_argument("--format", choices=["md", "json"], default="md")

    p_links = sub.add_parser("check-links", help="HEAD-check all non-yanked download_url entries.")
    p_links.add_argument("--root", default=".", help="Registry repository root")
    p_links.add_argument("--include-yanked", action="store_true")
    p_links.add_argument("--timeout", type=int, default=15)
    p_links.add_argument("--format", choices=["md", "json"], default="md")

    p_cat = sub.add_parser("build-catalog", help="Generate static site/index.json, site/index.html, and site/llms.txt.")
    p_cat.add_argument("--root", default=".", help="Registry repository root")
    p_cat.add_argument("--output", default=None, help="Output directory (default: <root>/site)")
    p_cat.add_argument("--format", choices=["md", "json"], default="md")

    args = parser.parse_args(argv)
    if args.command == "validate":
        teams = [t.strip() for t in args.pr_teams.split(",") if t.strip()] if args.pr_teams else None
        if args.pr_actor is not None and not args.base_ref:
            print("status: FAIL\n- [MISSING_BASE_REF] .: --pr-actor requires --base-ref so immutability and ownership are checked against the base commit")
            return 1
        changed_files = args.changed_files
        deleted_files = args.deleted_files
        if args.base_ref and changed_files is None and deleted_files is None:
            try:
                changed_files, deleted_files = git_pr_file_changes(Path(args.root), args.base_ref, args.head_ref)
            except RuntimeError as exc:
                print(f"status: FAIL\n- [GIT_DIFF_FAILED] .: {exc}")
                return 1
        res = validate_registry(
            Path(args.root),
            pr_actor=args.pr_actor,
            pr_teams=teams,
            changed_files=changed_files,
            deleted_files=deleted_files,
            base_ref=args.base_ref,
        )
        _print_result(res.to_dict(), args.format)
        return 0 if res.ok else 1

    if args.command == "smoke-test":
        rep = smoke_test_bundle(
            Path(args.manifest),
            Path(args.trust_keys),
            local_bundle_path=Path(args.local_bundle) if args.local_bundle else None,
            runtime_version=args.runtime_version,
        )
        _print_result(rep.to_dict(), args.format)
        return 0 if rep.ok else 1

    if args.command == "check-links":
        res = check_registry_links(Path(args.root), include_yanked=args.include_yanked, timeout=args.timeout)
        _print_result(res, args.format)
        return 0 if res["ok"] else 1

    if args.command == "build-catalog":
        res = build_catalog(Path(args.root), Path(args.output) if args.output else None)
        _print_result(res, args.format)
        return 0 if res["ok"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
