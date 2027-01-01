"""Strict schema, license, keyring, and namespace ownership validator for hc-registry."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from packaging.version import InvalidVersion, Version

ALLOWED_LICENSES = frozenset({"Apache-2.0", "MIT"})
ALLOWED_BUNDLE_FORMATS = frozenset({"hc-onnx-v1", "hc-bundle-v1"})
ALLOWED_OUTPUT_TYPES = frozenset({"string", "number", "integer", "boolean", "array", "object"})
ORG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,38}$")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
VERSION_RE = re.compile(r"^[0-9]+.[0-9]+.[0-9]+([+-][A-Za-z0-9.-]+)?$")
KEY_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
TEAM_RE = re.compile(r"^[a-z0-9-]+/[a-z0-9-]+$")
DISALLOWED_GIT_SUFFIXES = frozenset(
    {".onnx", ".pkl", ".pickle", ".joblib", ".pt", ".pth", ".bin", ".safetensors", ".zip", ".gz", ".tgz", ".tar", ".so", ".dll", ".dylib"}
)


@dataclass
class ValidationFinding:
    code: str
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "path": self.path, "message": self.message}


@dataclass
class ValidationResult:
    ok: bool
    findings: list[ValidationFinding] = field(default_factory=list)
    bundles_checked: int = 0
    publishers_checked: int = 0
    keys_checked: int = 0
    review_tier: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "bundles_checked": self.bundles_checked,
            "publishers_checked": self.publishers_checked,
            "keys_checked": self.keys_checked,
            "review_tier": self.review_tier,
            "findings": [f.to_dict() for f in self.findings],
        }


def parse_iso8601(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(timezone.utc)


def is_https_url(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    parsed = urlparse(value)
    return parsed.scheme == "https" and bool(parsed.netloc) and "." in parsed.netloc


def _load_json(path: Path, findings: list[ValidationFinding], rel: str) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        findings.append(ValidationFinding("JSON_PARSE_ERROR", rel, f"invalid JSON: {exc}"))
        return None


def validate_trust_keys(
    trust_keys_path: Path,
    findings: list[ValidationFinding],
    now: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate trust-keys.json and return key_id -> key entry mapping."""
    rel = "trust-keys.json"
    if not trust_keys_path.is_file():
        findings.append(ValidationFinding("MISSING_TRUST_KEYS", rel, "trust-keys.json is required"))
        return {}
    data = _load_json(trust_keys_path, findings, rel)
    if not isinstance(data, dict):
        findings.append(ValidationFinding("INVALID_TRUST_KEYS", rel, "trust-keys.json must be a JSON object"))
        return {}

    if data.get("schema_version") != "1.0":
        findings.append(ValidationFinding("INVALID_SCHEMA_VERSION", rel, "schema_version must be '1.0'"))
    ttl = data.get("ttl_seconds")
    if not isinstance(ttl, int) or isinstance(ttl, bool) or not (60 <= ttl <= 86400):
        findings.append(ValidationFinding("INVALID_TTL", rel, "ttl_seconds must be an integer between 60 and 86400"))
    if parse_iso8601(data.get("updated_at")) is None:
        findings.append(ValidationFinding("INVALID_TIMESTAMP", rel, "updated_at must be an ISO-8601 timestamp with timezone"))

    keys = data.get("keys")
    if not isinstance(keys, list):
        findings.append(ValidationFinding("INVALID_KEYS_LIST", rel, "keys must be a list"))
        return {}

    index: dict[str, dict[str, Any]] = {}
    for i, entry in enumerate(keys):
        epath = f"{rel}#keys[{i}]"
        if not isinstance(entry, dict):
            findings.append(ValidationFinding("INVALID_KEY_ENTRY", epath, "key entry must be an object"))
            continue
        key_id = entry.get("key_id")
        if not isinstance(key_id, str) or not KEY_ID_RE.match(key_id):
            findings.append(ValidationFinding("INVALID_KEY_ID", epath, "key_id is missing or malformed"))
            continue
        if key_id in index:
            findings.append(ValidationFinding("DUPLICATE_KEY_ID", epath, f"duplicate key_id: {key_id}"))
            continue
        org = entry.get("org")
        if not isinstance(org, str) or not ORG_RE.match(org):
            findings.append(ValidationFinding("INVALID_KEY_ORG", epath, "org is missing or malformed"))
        if entry.get("algorithm") != "ed25519":
            findings.append(ValidationFinding("INVALID_KEY_ALGORITHM", epath, "algorithm must be 'ed25519'"))
        pub_b64 = entry.get("public_key_b64")
        if not isinstance(pub_b64, str):
            findings.append(ValidationFinding("INVALID_PUBLIC_KEY", epath, "public_key_b64 must be a base64 string"))
        else:
            try:
                raw = base64.b64decode(pub_b64.encode("ascii"), validate=True)
                if len(raw) != 32:
                    findings.append(
                        ValidationFinding("INVALID_PUBLIC_KEY_LENGTH", epath, f"ed25519 public key must decode to 32 bytes, got {len(raw)}")
                    )
            except Exception:
                findings.append(ValidationFinding("INVALID_PUBLIC_KEY", epath, "public_key_b64 is not valid base64"))

        created = parse_iso8601(entry.get("created_at"))
        not_after = parse_iso8601(entry.get("not_after"))
        if created is None:
            findings.append(ValidationFinding("INVALID_TIMESTAMP", epath, "created_at must be ISO-8601 with timezone"))
        if not_after is None:
            findings.append(ValidationFinding("INVALID_TIMESTAMP", epath, "not_after must be ISO-8601 with timezone"))
        elif created is not None and not_after <= created:
            findings.append(ValidationFinding("INVALID_KEY_WINDOW", epath, "not_after must be after created_at"))

        revoked = entry.get("revoked")
        if not isinstance(revoked, bool):
            findings.append(ValidationFinding("INVALID_REVOKED_FLAG", epath, "revoked must be a boolean"))
        elif revoked:
            if parse_iso8601(entry.get("revoked_at")) is None:
                findings.append(ValidationFinding("MISSING_REVOKED_AT", epath, "revoked key must have ISO-8601 revoked_at"))
            reason = entry.get("revocation_reason")
            if not isinstance(reason, str) or not reason.strip():
                findings.append(ValidationFinding("MISSING_REVOCATION_REASON", epath, "revoked key must have non-empty revocation_reason"))

        index[key_id] = entry

    return index


def validate_publishers(
    publishers_dir: Path,
    keys_index: dict[str, dict[str, Any]],
    findings: list[ValidationFinding],
) -> dict[str, dict[str, Any]]:
    """Validate all publishers/<org>.json files and return org -> publisher dict."""
    publishers: dict[str, dict[str, Any]] = {}
    if not publishers_dir.is_dir():
        findings.append(ValidationFinding("MISSING_PUBLISHERS_DIR", "publishers", "publishers/ directory is required"))
        return publishers

    for pfile in sorted(publishers_dir.glob("*.json")):
        rel = f"publishers/{pfile.name}"
        data = _load_json(pfile, findings, rel)
        if not isinstance(data, dict):
            findings.append(ValidationFinding("INVALID_PUBLISHER", rel, "publisher manifest must be a JSON object"))
            continue

        expected_org = pfile.stem
        if data.get("schema_version") != "1.0":
            findings.append(ValidationFinding("INVALID_SCHEMA_VERSION", rel, "schema_version must be '1.0'"))

        org = data.get("org")
        if not isinstance(org, str) or not ORG_RE.match(org):
            findings.append(ValidationFinding("INVALID_ORG", rel, "org is missing or malformed"))
            continue
        if org != expected_org:
            findings.append(ValidationFinding("ORG_FILENAME_MISMATCH", rel, f"filename org '{expected_org}' != manifest org '{org}'"))

        if not isinstance(data.get("display_name"), str) or not data["display_name"].strip():
            findings.append(ValidationFinding("INVALID_DISPLAY_NAME", rel, "display_name must be a non-empty string"))
        if not isinstance(data.get("trusted"), bool):
            findings.append(ValidationFinding("INVALID_TRUSTED_FLAG", rel, "trusted must be a boolean"))

        actors = data.get("authorized_github_actors")
        if not isinstance(actors, list) or not actors or not all(isinstance(a, str) and a.strip() for a in actors):
            findings.append(ValidationFinding("INVALID_ACTORS", rel, "authorized_github_actors must be a non-empty list of strings"))

        teams = data.get("authorized_github_teams", [])
        if not isinstance(teams, list) or not all(isinstance(t, str) and TEAM_RE.match(t) for t in teams):
            findings.append(ValidationFinding("INVALID_TEAMS", rel, "authorized_github_teams must be a list of 'org/team' strings"))

        key_ids = data.get("key_ids")
        if not isinstance(key_ids, list) or not key_ids or not all(isinstance(k, str) and KEY_ID_RE.match(k) for k in key_ids):
            findings.append(ValidationFinding("INVALID_KEY_IDS", rel, "key_ids must be a non-empty list of valid key IDs"))
        else:
            for kid in key_ids:
                kentry = keys_index.get(kid)
                if kentry is None:
                    findings.append(ValidationFinding("UNKNOWN_PUBLISHER_KEY", rel, f"key_id '{kid}' not found in trust-keys.json"))
                elif kentry.get("org") != org:
                    findings.append(
                        ValidationFinding("KEY_ORG_MISMATCH", rel, f"key_id '{kid}' belongs to org '{kentry.get('org')}', not '{org}'")
                    )

        if not is_https_url(data.get("contact_url")):
            findings.append(ValidationFinding("INVALID_CONTACT_URL", rel, "contact_url must be a valid HTTPS URL"))

        publishers[org] = data

    return publishers


def _validate_bundle_manifest(
    bundle_file: Path,
    bundles_dir: Path,
    publishers: dict[str, dict[str, Any]],
    keys_index: dict[str, dict[str, Any]],
    findings: list[ValidationFinding],
    now: datetime,
) -> dict[str, Any] | None:
    rel_parts = bundle_file.relative_to(bundles_dir).parts
    rel = "bundles/" + "/".join(rel_parts)
    if len(rel_parts) != 3 or bundle_file.suffix != ".json":
        findings.append(ValidationFinding("INVALID_BUNDLE_PATH", rel, "bundle manifest must be at bundles/<org>/<name>/<version>.json"))
        return None

    path_org, path_name, version_file = rel_parts
    path_version = version_file[:-5]

    data = _load_json(bundle_file, findings, rel)
    if not isinstance(data, dict):
        findings.append(ValidationFinding("INVALID_BUNDLE_MANIFEST", rel, "bundle manifest must be a JSON object"))
        return None

    if data.get("schema_version") != "1.0":
        findings.append(ValidationFinding("INVALID_SCHEMA_VERSION", rel, "schema_version must be '1.0'"))

    org = data.get("org")
    name = data.get("name")
    version = data.get("version")
    if org != path_org or not isinstance(org, str) or not ORG_RE.match(org):
        findings.append(ValidationFinding("ORG_MISMATCH", rel, f"manifest org '{org}' must match path org '{path_org}'"))
    if name != path_name or not isinstance(name, str) or not NAME_RE.match(name):
        findings.append(ValidationFinding("NAME_MISMATCH", rel, f"manifest name '{name}' must match path name '{path_name}'"))
    if version != path_version or not isinstance(version, str) or not VERSION_RE.match(version):
        findings.append(ValidationFinding("VERSION_MISMATCH", rel, f"manifest version '{version}' must match path version '{path_version}'"))

    for req_str in ("summary", "task", "domain", "model_backend", "cycle_id", "operating_profile", "data_license"):
        val = data.get(req_str)
        if not isinstance(val, str) or not val.strip():
            findings.append(ValidationFinding("MISSING_FIELD", rel, f"{req_str} must be a non-empty string"))

    # Gate: SPDX license allowlist (Apache-2.0 or MIT only)
    lic = data.get("license")
    if lic not in ALLOWED_LICENSES:
        findings.append(ValidationFinding("DISALLOWED_LICENSE", rel, f"license must be one of {sorted(ALLOWED_LICENSES)}, got {lic!r}"))

    # Gate: required issues_url
    if not is_https_url(data.get("issues_url")):
        findings.append(ValidationFinding("MISSING_OR_INVALID_ISSUES_URL", rel, "issues_url is required and must be a valid HTTPS URL"))

    if "homepage_url" in data and data["homepage_url"] is not None and not is_https_url(data["homepage_url"]):
        findings.append(ValidationFinding("INVALID_HOMEPAGE_URL", rel, "homepage_url must be a valid HTTPS URL"))

    # Gate: bundle_format & target_perf_range
    if data.get("bundle_format") not in ALLOWED_BUNDLE_FORMATS:
        findings.append(
            ValidationFinding("INVALID_BUNDLE_FORMAT", rel, f"bundle_format must be one of {sorted(ALLOWED_BUNDLE_FORMATS)}")
        )

    tpr = data.get("target_perf_range")
    if not isinstance(tpr, dict):
        findings.append(ValidationFinding("INVALID_TARGET_PERF_RANGE", rel, "target_perf_range must be an object"))
    else:
        if not isinstance(tpr.get("metric"), str) or not tpr["metric"].strip():
            findings.append(ValidationFinding("INVALID_TARGET_PERF_RANGE", rel, "target_perf_range.metric must be a non-empty string"))
        t_min = tpr.get("min")
        t_max = tpr.get("max")
        if not isinstance(t_min, (int, float)) or isinstance(t_min, bool) or not isinstance(t_max, (int, float)) or isinstance(t_max, bool):
            findings.append(ValidationFinding("INVALID_TARGET_PERF_RANGE", rel, "target_perf_range.min and max must be numbers"))
        elif t_min > t_max:
            findings.append(ValidationFinding("INVALID_TARGET_PERF_RANGE", rel, "target_perf_range.min must be <= max"))

    # Gate: runtime compatibility (min_runtime_version, max_runtime_version, opset)
    min_rt_raw = data.get("min_runtime_version")
    min_rt: Version | None = None
    if not isinstance(min_rt_raw, str):
        findings.append(ValidationFinding("MISSING_MIN_RUNTIME_VERSION", rel, "min_runtime_version is required"))
    else:
        try:
            min_rt = Version(min_rt_raw)
        except InvalidVersion:
            findings.append(ValidationFinding("INVALID_MIN_RUNTIME_VERSION", rel, f"invalid min_runtime_version: {min_rt_raw!r}"))

    max_rt_raw = data.get("max_runtime_version")
    if max_rt_raw is not None:
        if not isinstance(max_rt_raw, str):
            findings.append(ValidationFinding("INVALID_MAX_RUNTIME_VERSION", rel, "max_runtime_version must be a version string or null"))
        else:
            try:
                max_rt = Version(max_rt_raw)
                if min_rt is not None and max_rt < min_rt:
                    findings.append(ValidationFinding("INVALID_RUNTIME_RANGE", rel, "max_runtime_version must be >= min_runtime_version"))
            except InvalidVersion:
                findings.append(ValidationFinding("INVALID_MAX_RUNTIME_VERSION", rel, f"invalid max_runtime_version: {max_rt_raw!r}"))

    opset = data.get("opset")
    if not isinstance(opset, int) or isinstance(opset, bool) or not (7 <= opset <= 25):
        findings.append(ValidationFinding("INVALID_OPSET", rel, "opset must be an integer between 7 and 25"))

    # Gate: off-git download metadata & signature
    if not is_https_url(data.get("download_url")):
        findings.append(ValidationFinding("INVALID_DOWNLOAD_URL", rel, "download_url must be a valid HTTPS URL"))

    sha256 = data.get("sha256")
    if not isinstance(sha256, str) or not SHA256_RE.match(sha256):
        findings.append(ValidationFinding("INVALID_SHA256", rel, "sha256 must be a 64-char lowercase hex digest"))

    size_bytes = data.get("size_bytes")
    if not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes <= 0:
        findings.append(ValidationFinding("INVALID_SIZE_BYTES", rel, "size_bytes must be a positive integer"))

    sig = data.get("signature_ed25519")
    if not isinstance(sig, str):
        findings.append(ValidationFinding("INVALID_SIGNATURE", rel, "signature_ed25519 must be a base64 string"))
    else:
        try:
            sig_bytes = base64.b64decode(sig.encode("ascii"), validate=True)
            if len(sig_bytes) != 64:
                findings.append(
                    ValidationFinding("INVALID_SIGNATURE_LENGTH", rel, f"signature_ed25519 must decode to 64 bytes, got {len(sig_bytes)}")
                )
        except Exception:
            findings.append(ValidationFinding("INVALID_SIGNATURE", rel, "signature_ed25519 is not valid base64"))

    # Gate: example_input and expected_output
    example_input = data.get("example_input")
    if not isinstance(example_input, dict) or not example_input:
        findings.append(ValidationFinding("MISSING_EXAMPLE_INPUT", rel, "example_input must be a non-empty JSON object"))

    expected_output = data.get("expected_output")
    if not isinstance(expected_output, dict):
        findings.append(ValidationFinding("MISSING_EXPECTED_OUTPUT", rel, "expected_output must be a JSON object"))
    else:
        out_keys = expected_output.get("keys")
        if not isinstance(out_keys, list) or not out_keys or not all(isinstance(k, str) and k for k in out_keys):
            findings.append(ValidationFinding("INVALID_EXPECTED_OUTPUT", rel, "expected_output.keys must be a non-empty list of strings"))
        out_types = expected_output.get("types")
        if out_types is not None:
            if not isinstance(out_types, dict) or not all(v in ALLOWED_OUTPUT_TYPES for v in out_types.values()):
                findings.append(
                    ValidationFinding("INVALID_EXPECTED_OUTPUT", rel, f"expected_output.types values must be in {sorted(ALLOWED_OUTPUT_TYPES)}")
                )
        out_shapes = expected_output.get("shapes")
        if out_shapes is not None:
            if not isinstance(out_shapes, dict) or not all(
                isinstance(s, list) and all(isinstance(d, int) and not isinstance(d, bool) and d >= 1 for d in s)
                for s in out_shapes.values()
            ):
                findings.append(ValidationFinding("INVALID_EXPECTED_OUTPUT", rel, "expected_output.shapes must map keys to positive integer lists"))

    # Gate: training_data attestation
    td = data.get("training_data")
    if not isinstance(td, dict):
        findings.append(ValidationFinding("MISSING_TRAINING_DATA", rel, "training_data attestation object is required"))
    else:
        summary = td.get("summary")
        if not isinstance(summary, str) or len(summary.strip()) < 10:
            findings.append(ValidationFinding("INVALID_TRAINING_DATA", rel, "training_data.summary must be at least 10 characters"))
        if td.get("pii_free_attested") is not True:
            findings.append(ValidationFinding("MISSING_PII_ATTESTATION", rel, "training_data.pii_free_attested must be true"))
        if td.get("rights_attested") is not True:
            findings.append(ValidationFinding("MISSING_RIGHTS_ATTESTATION", rel, "training_data.rights_attested must be true"))

    if parse_iso8601(data.get("published_at")) is None:
        findings.append(ValidationFinding("INVALID_TIMESTAMP", rel, "published_at must be ISO-8601 with timezone"))

    # Gate: yank support
    yanked = data.get("yanked", False)
    if not isinstance(yanked, bool):
        findings.append(ValidationFinding("INVALID_YANKED_FLAG", rel, "yanked must be a boolean"))
        yanked = False
    if yanked:
        if parse_iso8601(data.get("yanked_at")) is None:
            findings.append(ValidationFinding("MISSING_YANKED_AT", rel, "yanked bundle must include ISO-8601 yanked_at"))
        reason = data.get("yanked_reason")
        if not isinstance(reason, str) or not reason.strip():
            findings.append(ValidationFinding("MISSING_YANKED_REASON", rel, "yanked bundle must include non-empty yanked_reason"))

    # Gate: namespace ownership & keyring status (expiry/revocation)
    pub = publishers.get(path_org)
    if pub is None:
        findings.append(ValidationFinding("UNKNOWN_PUBLISHER", rel, f"no publisher ownership record at publishers/{path_org}.json"))
    key_id = data.get("key_id")
    if not isinstance(key_id, str) or not KEY_ID_RE.match(key_id):
        findings.append(ValidationFinding("INVALID_KEY_ID", rel, "key_id is missing or malformed"))
    else:
        if pub is not None and key_id not in pub.get("key_ids", []):
            findings.append(
                ValidationFinding("UNAUTHORIZED_KEY_ID", rel, f"key_id '{key_id}' is not authorized in publishers/{path_org}.json")
            )
        kentry = keys_index.get(key_id)
        if kentry is None:
            findings.append(ValidationFinding("UNKNOWN_KEY_ID", rel, f"key_id '{key_id}' not found in trust-keys.json"))
        else:
            if kentry.get("org") != path_org:
                findings.append(
                    ValidationFinding("KEY_ORG_MISMATCH", rel, f"key_id '{key_id}' belongs to org '{kentry.get('org')}', not '{path_org}'")
                )
            if not yanked:
                if kentry.get("revoked") is True:
                    findings.append(
                        ValidationFinding("REVOKED_KEY", rel, f"key_id '{key_id}' is revoked: {kentry.get('revocation_reason')}")
                    )
                not_after = parse_iso8601(kentry.get("not_after"))
                if not_after is not None and not_after <= now:
                    findings.append(
                        ValidationFinding("EXPIRED_KEY", rel, f"key_id '{key_id}' expired at {kentry.get('not_after')}")
                    )

    return data


def validate_registry(
    root: Path,
    *,
    now: datetime | None = None,
    pr_actor: str | None = None,
    pr_teams: list[str] | None = None,
    changed_files: list[str] | None = None,
    deleted_files: list[str] | None = None,
) -> ValidationResult:
    """Validate the entire registry tree and optional PR namespace ownership."""
    check_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    findings: list[ValidationFinding] = []

    keys_index = validate_trust_keys(root / "trust-keys.json", findings, now=check_now)
    publishers = validate_publishers(root / "publishers", keys_index, findings)

    bundles_dir = root / "bundles"
    bundles_checked = 0
    if bundles_dir.is_dir():
        for entry in sorted(bundles_dir.rglob("*")):
            if entry.is_dir() or entry.name == ".gitkeep":
                continue
            rel = entry.relative_to(root).as_posix()
            if entry.suffix.lower() in DISALLOWED_GIT_SUFFIXES:
                findings.append(
                    ValidationFinding("DISALLOWED_WEIGHT_IN_GIT", rel, f"binary/weight file '{entry.name}' is forbidden in git")
                )
                continue
            bundles_checked += 1
            _validate_bundle_manifest(entry, bundles_dir, publishers, keys_index, findings, check_now)

    # Gate: immutability of historical version manifests (yank in place, never delete)
    for dpath in deleted_files or []:
        norm = dpath.replace("\\", "/").lstrip("./")
        if norm.startswith("bundles/") and norm.endswith(".json"):
            findings.append(
                ValidationFinding(
                    "HISTORICAL_BUNDLE_DELETED",
                    norm,
                    "historical version JSON files must never be deleted; set yanked=true with yanked_at and yanked_reason instead",
                )
            )

    # Gate: PR namespace ownership & tiered review classification
    review_tier = "none"
    if changed_files is not None and pr_actor is not None:
        teams_set = set(pr_teams or [])
        touched_orgs: set[str] = set()
        for cpath in changed_files:
            norm = cpath.replace("\\", "/").lstrip("./")
            if not norm.startswith("bundles/") or norm == "bundles/.gitkeep":
                continue
            parts = norm.split("/")
            if len(parts) < 2:
                continue
            org = parts[1]
            touched_orgs.add(org)
            pub = publishers.get(org)
            if pub is None:
                findings.append(
                    ValidationFinding("UNAUTHORIZED_NAMESPACE", norm, f"namespace '{org}' has no publishers/{org}.json record")
                )
                continue
            actors = set(pub.get("authorized_github_actors", []))
            allowed_teams = set(pub.get("authorized_github_teams", []))
            if pr_actor not in actors and not (teams_set & allowed_teams):
                findings.append(
                    ValidationFinding(
                        "UNAUTHORIZED_NAMESPACE_ACTOR",
                        norm,
                        f"PR actor '{pr_actor}' is not authorized for namespace '{org}' in publishers/{org}.json",
                    )
                )
        if touched_orgs:
            all_trusted = all(publishers.get(o, {}).get("trusted") is True for o in touched_orgs)
            review_tier = "verified-publisher" if all_trusted else "first-time-publisher"

    return ValidationResult(
        ok=len(findings) == 0,
        findings=findings,
        bundles_checked=bundles_checked,
        publishers_checked=len(publishers),
        keys_checked=len(keys_index),
        review_tier=review_tier,
    )
