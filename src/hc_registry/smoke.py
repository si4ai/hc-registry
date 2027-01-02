"""Bundle smoke-test runner: verifies SHA-256, Ed25519 signature, allowlist, runtime version, and ONNX inference."""

from __future__ import annotations

import base64
import hashlib
import json
import tarfile
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from packaging.version import Version

from hc_registry.validator import (
    JSON_LINEAR_BUNDLE_FORMATS,
    JSON_TREE_BUNDLE_FORMATS,
    ONNX_BUNDLE_FORMATS,
    SAFETENSORS_BUNDLE_FORMATS,
    ed25519_public_key_problem,
    is_https_url,
    parse_iso8601,
)

ALLOWED_EXACT_NAMES = frozenset({"manifest.json", "SIGNATURE", "README.md", "LICENSE"})
# Per-format archive allowlists. hc 0.3.1 bundles also carry calibration.json,
# head_linear.json and parity_fixtures.jsonl next to model.onnx.
FORMAT_EXTENSIONS: dict[str, frozenset[str]] = {
    "onnx": frozenset({".onnx", ".json", ".jsonl"}),
    "safetensors": frozenset({".safetensors", ".json"}),
    "json": frozenset({".json", ".jsonl"}),
}
BANNED_SUFFIXES = frozenset(
    {".pkl", ".pickle", ".joblib", ".pt", ".pth", ".ckpt", ".py", ".pyc", ".pyo", ".so", ".dll", ".dylib", ".exe", ".bin"}
)
HC_BUNDLE_SCHEMA = "hc.bundle.v1"
DEFAULT_RUNTIME_VERSION = "0.3.1"


class SmokeTestError(Exception):
    """Fail-closed bundle verification or smoke-test error."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass
class SmokeTestReport:
    ok: bool
    bundle_id: str
    sha256: str
    size_bytes: int
    files_verified: list[str]
    runtime_version: str
    output_keys: list[str]
    error_code: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "bundle_id": self.bundle_id,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "files_verified": self.files_verified,
            "runtime_version": self.runtime_version,
            "output_keys": self.output_keys,
            "error_code": self.error_code,
            "error_message": self.error_message,
        }


def format_family(bundle_format: Any) -> str:
    """map a registry bundle_format to its archive family: onnx, safetensors, or json."""
    if bundle_format in SAFETENSORS_BUNDLE_FORMATS:
        return "safetensors"
    if bundle_format in JSON_LINEAR_BUNDLE_FORMATS or bundle_format in JSON_TREE_BUNDLE_FORMATS:
        return "json"
    return "onnx"


def _check_allowlist_path(member_path: str, family: str = "onnx") -> str:
    norm = member_path.replace("\\", "/")
    if norm.startswith("/") or norm.startswith("~"):
        raise SmokeTestError("DISALLOWED_PATH", f"absolute path forbidden in bundle: {member_path!r}")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise SmokeTestError("PATH_TRAVERSAL", f"path traversal forbidden in bundle: {member_path!r}")
    if not parts:
        raise SmokeTestError("DISALLOWED_PATH", f"empty path in bundle: {member_path!r}")
    name = parts[-1]
    suffix = Path(name).suffix.lower()
    if suffix in BANNED_SUFFIXES:
        raise SmokeTestError("DISALLOWED_BUNDLE_FILE", f"banned pickle/code file in bundle: {member_path!r}")
    if name not in ALLOWED_EXACT_NAMES and suffix not in FORMAT_EXTENSIONS[family]:
        raise SmokeTestError(
            "DISALLOWED_BUNDLE_FILE",
            f"disallowed file in {family} bundle: {member_path!r}",
        )
    return "/".join(parts)


def verify_key_and_signature(
    manifest: dict[str, Any],
    trust_keys: dict[str, Any],
    payload: bytes,
    now: datetime | None = None,
) -> None:
    check_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    key_id = manifest.get("key_id")
    org = manifest.get("org")
    keys = {k["key_id"]: k for k in trust_keys.get("keys", []) if isinstance(k, dict) and "key_id" in k}
    kentry = keys.get(key_id)
    if kentry is None:
        raise SmokeTestError("UNKNOWN_KEY_ID", f"key_id '{key_id}' not found in trust-keys.json")
    if kentry.get("org") != org:
        raise SmokeTestError("KEY_ORG_MISMATCH", f"key_id '{key_id}' belongs to '{kentry.get('org')}', not '{org}'")
    if kentry.get("revoked") is True:
        raise SmokeTestError("REVOKED_KEY", f"key_id '{key_id}' is revoked: {kentry.get('revocation_reason')}")
    not_after = parse_iso8601(kentry.get("not_after"))
    if not_after is None or not_after <= check_now:
        raise SmokeTestError("EXPIRED_KEY", f"key_id '{key_id}' expired at {kentry.get('not_after')}")

    try:
        pub_bytes = base64.b64decode(str(kentry.get("public_key_b64", "")).encode("ascii"), validate=True)
    except Exception as exc:
        raise SmokeTestError("INVALID_PUBLIC_KEY", f"key_id '{key_id}' public_key_b64 is not valid base64") from exc
    problem = ed25519_public_key_problem(pub_bytes)
    if problem is not None:
        raise SmokeTestError("INVALID_PUBLIC_KEY", f"key_id '{key_id}': {problem}")
    sig_bytes = base64.b64decode(manifest["signature_ed25519"].encode("ascii"), validate=True)
    pub_key = Ed25519PublicKey.from_public_bytes(pub_bytes)
    try:
        pub_key.verify(sig_bytes, payload)
    except InvalidSignature as exc:
        raise SmokeTestError("INVALID_SIGNATURE", "Ed25519 signature verification failed") from exc


def verify_runtime_compat(manifest: dict[str, Any], runtime_version: str) -> None:
    current = Version(runtime_version)
    min_v = Version(manifest["min_runtime_version"])
    if current < min_v:
        raise SmokeTestError(
            "RUNTIME_VERSION_TOO_OLD",
            f"runtime version {runtime_version} < min_runtime_version {manifest['min_runtime_version']}",
        )
    max_raw = manifest.get("max_runtime_version")
    if max_raw:
        max_v = Version(max_raw)
        if current > max_v:
            raise SmokeTestError(
                "RUNTIME_VERSION_TOO_NEW",
                f"runtime version {runtime_version} > max_runtime_version {max_raw}",
            )


def extract_and_verify_archive(archive_path: Path, dest_dir: Path, family: str = "onnx") -> list[str]:
    """Extract zip or tar.gz archive after enforcing strict file allowlist and no symlinks/traversal."""
    verified: list[str] = []
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                # Reject symlinks in zip (Unix mode 0o120000)
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise SmokeTestError("DISALLOWED_SYMLINK", f"symlink forbidden in bundle: {info.filename!r}")
                clean_rel = _check_allowlist_path(info.filename, family)
                target = dest_dir / clean_rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(info))
                verified.append(clean_rel)
        return sorted(verified)

    if tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                if member.isdir():
                    continue
                if member.issym() or member.islnk() or not member.isfile():
                    raise SmokeTestError("DISALLOWED_ARCHIVE_MEMBER", f"non-regular file forbidden in bundle: {member.name!r}")
                clean_rel = _check_allowlist_path(member.name, family)
                src = tf.extractfile(member)
                if src is None:
                    raise SmokeTestError("ARCHIVE_READ_ERROR", f"failed to read {member.name!r}")
                target = dest_dir / clean_rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(src.read())
                verified.append(clean_rel)
        return sorted(verified)

    raise SmokeTestError("UNSUPPORTED_ARCHIVE", "bundle artifact must be a .zip or .tar.gz archive")


def _json_type_name(val: Any) -> str:
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, int):
        return "integer"
    if isinstance(val, float):
        return "number"
    if isinstance(val, str):
        return "string"
    if isinstance(val, list):
        return "array"
    if isinstance(val, dict):
        return "object"
    return type(val).__name__


def _infer_shape(val: Any) -> list[int]:
    shape: list[int] = []
    cur = val
    while isinstance(cur, list):
        shape.append(len(cur))
        if not cur:
            break
        cur = cur[0]
    return shape


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(buf) or shift > 63:
            raise SmokeTestError("INVALID_ONNX_MODEL", "malformed protobuf varint in ONNX model")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def _iter_protobuf_fields(buf: bytes):
    pos = 0
    while pos < len(buf):
        key, pos = _read_varint(buf, pos)
        field_num, wire = key >> 3, key & 0x07
        if wire == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, val
        elif wire == 2:
            length, pos = _read_varint(buf, pos)
            if pos + length > len(buf):
                raise SmokeTestError("INVALID_ONNX_MODEL", "truncated length-delimited field in ONNX model")
            yield field_num, buf[pos : pos + length]
            pos += length
        elif wire == 1:
            pos += 8
        elif wire == 5:
            pos += 4
        else:
            raise SmokeTestError("INVALID_ONNX_MODEL", f"unsupported protobuf wire type {wire} in ONNX model")


def onnx_default_opset(model_bytes: bytes) -> int | None:
    """return the ai.onnx opset version declared in ModelProto.opset_import (field 8), or None."""
    found: int | None = None
    for field_num, value in _iter_protobuf_fields(model_bytes):
        if field_num != 8 or not isinstance(value, bytes):
            continue
        domain = ""
        version: int | None = None
        for sub_num, sub_val in _iter_protobuf_fields(value):
            if sub_num == 1 and isinstance(sub_val, bytes):
                domain = sub_val.decode("utf-8", errors="replace")
            elif sub_num == 2 and isinstance(sub_val, int):
                version = sub_val
        if domain in ("", "ai.onnx") and version is not None:
            found = version if found is None else max(found, version)
    return found


def verify_onnx_opset(onnx_files: list[Path], manifest: dict[str, Any]) -> None:
    declared = manifest.get("opset")
    for model in onnx_files:
        actual = onnx_default_opset(model.read_bytes())
        if actual is None:
            raise SmokeTestError("OPSET_MISSING", f"ONNX model '{model.name}' declares no ai.onnx opset_import")
        if actual != declared:
            raise SmokeTestError(
                "OPSET_MISMATCH",
                f"ONNX model '{model.name}' opset_import {actual} != manifest opset {declared}",
            )


def _run_onnx_smoke(onnx_files: list[Path], example_input: dict[str, Any]) -> dict[str, Any]:
    if not onnx_files:
        raise SmokeTestError("MISSING_ONNX_MODEL", "bundle contains no .onnx file")

    # Prefer hc_runtime if installed and exposes load()
    try:
        import hc_runtime  # type: ignore[import-not-found]

        if hasattr(hc_runtime, "infer_onnx"):
            res = hc_runtime.infer_onnx(str(onnx_files[0]), example_input)
            if isinstance(res, dict):
                return res
    except ImportError:
        pass

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SmokeTestError("MISSING_ONNXRUNTIME", "onnxruntime is required to execute ONNX smoke tests") from exc

    sess = ort.InferenceSession(str(onnx_files[0]), providers=["CPUExecutionProvider"])
    input_meta = {inp.name: inp for inp in sess.get_inputs()}
    feeds: dict[str, Any] = {}
    for k, v in example_input.items():
        if k not in input_meta:
            continue
        try:
            import numpy as np

            t_str = input_meta[k].type
            if "float" in t_str:
                feeds[k] = np.asarray(v, dtype=np.float32)
            elif "int64" in t_str:
                feeds[k] = np.asarray(v, dtype=np.int64)
            elif "int32" in t_str:
                feeds[k] = np.asarray(v, dtype=np.int32)
            elif "string" in t_str:
                feeds[k] = np.asarray(v, dtype=object)
            else:
                feeds[k] = np.asarray(v)
        except ImportError:
            feeds[k] = v

    if not feeds:
        raise SmokeTestError(
            "EXAMPLE_INPUT_MISMATCH",
            f"example_input keys {sorted(example_input.keys())} did not match ONNX inputs {sorted(input_meta.keys())}",
        )

    out_names = [o.name for o in sess.get_outputs()]
    raw_outputs = sess.run(out_names, feeds)
    result: dict[str, Any] = {}
    for name, arr in zip(out_names, raw_outputs):
        result[name] = arr.tolist() if hasattr(arr, "tolist") else arr
    return result


def verify_expected_output(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    req_keys = expected.get("keys", [])
    for key in req_keys:
        if key not in actual:
            raise SmokeTestError("MISSING_OUTPUT_KEY", f"expected output key '{key}' missing; got {sorted(actual.keys())}")
    req_types = expected.get("types") or {}
    for key, exp_type in req_types.items():
        if key not in actual:
            raise SmokeTestError("MISSING_OUTPUT_KEY", f"expected output key '{key}' missing for type check")
        got_type = _json_type_name(actual[key])
        if exp_type == "number" and got_type in ("integer", "number"):
            continue
        if got_type != exp_type:
            raise SmokeTestError("OUTPUT_TYPE_MISMATCH", f"output '{key}' expected type '{exp_type}', got '{got_type}'")
    req_shapes = expected.get("shapes") or {}
    for key, exp_shape in req_shapes.items():
        if key not in actual:
            raise SmokeTestError("MISSING_OUTPUT_KEY", f"expected output key '{key}' missing for shape check")
        got_shape = _infer_shape(actual[key])
        if got_shape != exp_shape:
            raise SmokeTestError("OUTPUT_SHAPE_MISMATCH", f"output '{key}' expected shape {exp_shape}, got {got_shape}")


def smoke_test_bundle(
    manifest_path: Path,
    trust_keys_path: Path,
    *,
    local_bundle_path: Path | None = None,
    runtime_version: str = DEFAULT_RUNTIME_VERSION,
    now: datetime | None = None,
    timeout_seconds: int = 60,
) -> SmokeTestReport:
    """Verify and smoke-test a single bundle manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    trust_keys = json.loads(trust_keys_path.read_text(encoding="utf-8"))
    bundle_id = f"{manifest.get('org', '?')}/{manifest.get('name', '?')}@{manifest.get('version', '?')}"

    try:
        verify_runtime_compat(manifest, runtime_version)

        with tempfile.TemporaryDirectory(prefix="hc-reg-smoke-") as tmp:
            tmp_dir = Path(tmp)
            if local_bundle_path is not None:
                archive_path = local_bundle_path
                payload = archive_path.read_bytes()
            else:
                url = manifest.get("download_url", "")
                if not is_https_url(url):
                    raise SmokeTestError("INVALID_DOWNLOAD_URL", f"download_url must be HTTPS: {url!r}")
                archive_path = tmp_dir / "bundle.bin"
                req = urllib.request.Request(url, headers={"User-Agent": "hc-registry-smoke/0.1"})
                with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                    payload = resp.read()
                archive_path.write_bytes(payload)

            if len(payload) != manifest.get("size_bytes"):
                raise SmokeTestError(
                    "SIZE_MISMATCH",
                    f"downloaded size {len(payload)} != manifest size_bytes {manifest.get('size_bytes')}",
                )

            digest = hashlib.sha256(payload).hexdigest()
            if digest != manifest.get("sha256"):
                raise SmokeTestError("SHA256_MISMATCH", f"sha256 {digest} != manifest {manifest.get('sha256')}")

            verify_key_and_signature(manifest, trust_keys, payload, now=now)

            extract_dir = tmp_dir / "extracted"
            extract_dir.mkdir()
            family = format_family(manifest.get("bundle_format"))
            files_verified = extract_and_verify_archive(archive_path, extract_dir, family)
            bundle_root = _bundle_root(extract_dir)

            if _is_hc_bundle(bundle_root):
                # hc 0.3.1 signed bundle: verify + smoke-score through hc-runtime.
                actual_output = _run_hc_runtime(bundle_root, manifest, trust_keys, tmp_dir)
                if family == "onnx":
                    onnx_files = sorted(bundle_root.rglob("*.onnx"))
                    if onnx_files and manifest.get("opset") is not None:
                        verify_onnx_opset(onnx_files, manifest)
            elif family == "onnx":
                onnx_files = sorted(bundle_root.rglob("*.onnx"))
                if not onnx_files:
                    raise SmokeTestError("MISSING_ONNX_MODEL", "bundle contains no .onnx file")
                verify_onnx_opset(onnx_files, manifest)
                actual_output = _run_onnx_smoke(onnx_files, manifest["example_input"])
            else:
                actual_output = _run_safe_format_smoke(bundle_root, manifest, family)
            verify_expected_output(actual_output, manifest["expected_output"])
            if manifest.get("canary_cases") is not None and _is_hc_bundle(bundle_root):
                # independent canary rows, scored against the bundle already verified above.
                run_canary_cases(bundle_root, manifest, trust_keys, tmp_dir)

            return SmokeTestReport(
                ok=True,
                bundle_id=bundle_id,
                sha256=digest,
                size_bytes=len(payload),
                files_verified=files_verified,
                runtime_version=runtime_version,
                output_keys=sorted(actual_output.keys()),
            )
    except SmokeTestError as exc:
        return SmokeTestReport(
            ok=False,
            bundle_id=bundle_id,
            sha256=manifest.get("sha256", ""),
            size_bytes=int(manifest.get("size_bytes", 0) or 0),
            files_verified=[],
            runtime_version=runtime_version,
            output_keys=[],
            error_code=exc.code,
            error_message=exc.message,
        )


def _bundle_root(extract_dir: Path) -> Path:
    """return the directory holding manifest.json, descending into a single wrapper directory."""
    if (extract_dir / "manifest.json").is_file():
        return extract_dir
    children = [c for c in extract_dir.iterdir()]
    if len(children) == 1 and children[0].is_dir() and (children[0] / "manifest.json").is_file():
        return children[0]
    return extract_dir


def _is_hc_bundle(root: Path) -> bool:
    mpath = root / "manifest.json"
    if not mpath.is_file():
        return False
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        return False
    return isinstance(data, dict) and data.get("schema_version") == HC_BUNDLE_SCHEMA


def _hc_runtime_command() -> list[str] | None:
    import shutil
    import sys

    exe = shutil.which("hc-runtime")
    if exe:
        return [exe]
    try:
        import hc_runtime  # noqa: F401
    except ImportError:
        return None
    return [sys.executable, "-m", "hc_runtime.cli"]


def _run_hc_runtime(
    bundle_dir: Path,
    manifest: dict[str, Any],
    trust_keys: dict[str, Any],
    tmp_dir: Path,
    *,
    example_input: dict[str, Any] | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Verify and smoke-score an hc 0.3.1 bundle (onnx_classifier or linear_classifier) with hc-runtime.

    example_input overrides manifest example_input (used for canary rows); verify=False skips the
    hc-runtime verify step when the same extracted bundle was already verified in this run.
    """
    import subprocess

    cmd = _hc_runtime_command()
    if cmd is None:
        raise SmokeTestError("HC_RUNTIME_MISSING", "hc-runtime (hybrid-classifier 0.3.1 runtime_pkg) is required to smoke hc bundles")

    inner = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    artifact_type = inner.get("artifact_type")
    declared = manifest.get("bundle_format")
    if artifact_type == "onnx_classifier" and declared not in ONNX_BUNDLE_FORMATS:
        raise SmokeTestError("BUNDLE_FORMAT_MISMATCH", f"inner artifact_type onnx_classifier but registry bundle_format {declared!r}")
    if artifact_type == "linear_classifier" and declared not in JSON_LINEAR_BUNDLE_FORMATS:
        raise SmokeTestError("BUNDLE_FORMAT_MISMATCH", f"inner artifact_type linear_classifier but registry bundle_format {declared!r}")
    if artifact_type not in ("onnx_classifier", "linear_classifier"):
        raise SmokeTestError("UNSUPPORTED_ARTIFACT_TYPE", f"hc bundle artifact_type {artifact_type!r} is not a safe hc 0.3.1 type")

    # Registry trust-keys.json -> hc-runtime keyring (pubkey_b64 / alg).
    anchors = []
    for k in trust_keys.get("keys", []):
        if not isinstance(k, dict):
            continue
        anchors.append(
            {
                "key_id": k.get("key_id"),
                "alg": k.get("algorithm", "ed25519"),
                "pubkey_b64": k.get("public_key_b64"),
                "status": "revoked" if k.get("revoked") is True else "active",
                **({"not_after": k["not_after"]} if isinstance(k.get("not_after"), str) else {}),
            }
        )
    keyring_path = tmp_dir / "hc-runtime-keyring.json"
    keyring_path.write_text(json.dumps({"keys": anchors}), encoding="utf-8")

    signed = bool(inner.get("signatures"))
    base = [*cmd]
    key_args = ["--keyring", str(keyring_path)] if signed else ["--allow-unsigned"]
    if verify:
        verified = subprocess.run(
            [*base, "verify", str(bundle_dir), *key_args],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if verified.returncode != 0:
            raise SmokeTestError("HC_RUNTIME_VERIFY_FAILED", (verified.stdout + verified.stderr).strip()[:500])

    example = manifest["example_input"] if example_input is None else example_input
    features = example.get("features") if isinstance(example, dict) else None
    if not isinstance(features, list):
        label = "example_input" if example_input is None else "canary input"
        raise SmokeTestError("EXAMPLE_INPUT_MISMATCH", f'hc bundle {label} must be {{"features": [numbers]}}')
    score_cmd = [*base, "score", str(bundle_dir), *key_args, "--features", json.dumps(features), "--format", "json"]
    if artifact_type == "onnx_classifier" and (bundle_dir / "model.onnx").is_file():
        score_cmd += ["--runtime", "onnxruntime-cpu"]
    score = subprocess.run(score_cmd, capture_output=True, text=True, timeout=120, check=False)
    if score.returncode not in (0, 1, 2):
        raise SmokeTestError("HC_RUNTIME_SCORE_FAILED", (score.stdout + score.stderr).strip()[:500])
    try:
        decision = json.loads(score.stdout)
    except ValueError as exc:
        raise SmokeTestError("HC_RUNTIME_SCORE_FAILED", f"hc-runtime score output is not JSON: {score.stdout[:200]!r}") from exc
    if not isinstance(decision, dict):
        raise SmokeTestError("HC_RUNTIME_SCORE_FAILED", "hc-runtime score output is not an object")
    if artifact_type == "onnx_classifier" and decision.get("runtime_used") != "onnxruntime-cpu":
        raise SmokeTestError(
            "HC_RUNTIME_SCORE_FAILED",
            f"onnx_classifier scored by {decision.get('runtime_used')!r}, expected onnxruntime-cpu",
        )
    return decision


CANARY_DECISIONS = frozenset({"accept", "reject", "gray"})


def run_canary_cases(
    bundle_root: Path,
    manifest: dict[str, Any],
    trust_keys: dict[str, Any],
    tmp_dir: Path,
) -> list[str]:
    """score independent canary rows on a verified hc.bundle.v1 bundle; fail closed on regression.

    Fails when every row yields the same decision while the rows expect both accept and reject
    (degenerate all-accept / all-reject / inverted exports), or when any row's decision differs
    from its expected_decision. gray is only required for rows that expect gray.
    """
    from hc_registry.validator import canary_cases_problem

    cases = manifest.get("canary_cases")
    problem = canary_cases_problem(cases)
    if problem is not None:
        raise SmokeTestError("INVALID_CANARY_CASES", problem)
    actual: list[str] = []
    for i, case in enumerate(cases):
        out = _run_hc_runtime(bundle_root, manifest, trust_keys, tmp_dir, example_input=case["input"], verify=False)
        decision = out.get("decision")
        if decision not in CANARY_DECISIONS:
            raise SmokeTestError("CANARY_DECISION_MISSING", f"canary_cases[{i}] produced no accept/reject/gray decision: {decision!r}")
        actual.append(decision)
    expected = [case["expected_decision"] for case in cases]
    if "accept" in expected and "reject" in expected and len(set(actual)) == 1:
        raise SmokeTestError(
            "CANARY_DEGENERATE",
            f"every canary row produced decision {actual[0]!r} although canary_cases expect both accept and reject",
        )
    mismatches = [
        f"canary_cases[{i}] expected {exp!r} but got {got!r}"
        for i, (exp, got) in enumerate(zip(expected, actual))
        if got != exp
    ]
    if mismatches:
        raise SmokeTestError("CANARY_DECISION_MISMATCH", "; ".join(mismatches))
    return actual


def _load_json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        raise SmokeTestError("INVALID_JSON_MODEL", f"{path.name} is not valid JSON: {exc}") from exc


def _features_from_example(example: Any) -> list[float]:
    feats = example.get("features") if isinstance(example, dict) else None
    if not isinstance(feats, list) or not feats:
        raise SmokeTestError("EXAMPLE_INPUT_MISMATCH", "example_input must be {\"features\": [numbers]}")
    out: list[float] = []
    for v in feats:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise SmokeTestError("EXAMPLE_INPUT_MISMATCH", "features must be finite numbers")
        out.append(float(v))
    return out


def _score_linear_head(head: dict[str, Any], x: list[float]) -> dict[str, Any]:
    import math

    if not isinstance(head, dict):
        raise SmokeTestError("INVALID_JSON_MODEL", "linear head must be a JSON object")
    kind = head.get("type")
    dims = int(head.get("dims", len(x)))
    if len(x) != dims:
        raise SmokeTestError("EXAMPLE_INPUT_MISMATCH", f"expected feature dim {dims}, got {len(x)}")
    labels = list(head.get("labels", ()))
    logits: dict[str, float] = {}
    if kind == "linear_logistic":
        for label in labels:
            w = [float(v) for v in head["weights"][label]]
            b = float(head["biases"][label])
            logits[label] = b + sum(wi * xi for wi, xi in zip(w, x))
    elif kind == "prototype":
        norm = math.sqrt(sum(v * v for v in x)) or 1.0
        xn = [v / norm for v in x]
        scale = float(head.get("scale", 1.0))
        for label in labels:
            pos = [float(v) for v in head["positive"][label]]
            neg = [float(v) for v in head["negative"][label]]
            sim_pos = sum(a * b for a, b in zip(xn, pos))
            sim_neg = sum(a * b for a, b in zip(xn, neg))
            logits[label] = max(-60.0, min(60.0, scale * (sim_pos - sim_neg)))
    else:
        raise SmokeTestError("INVALID_JSON_MODEL", f"unsupported linear head type {kind!r}")
    return {"logits": logits, "labels": labels}


def _score_tree(model: dict[str, Any], x: list[float]) -> dict[str, Any]:
    nodes = model.get("nodes") if isinstance(model, dict) else None
    if not isinstance(nodes, list) or not nodes:
        raise SmokeTestError("INVALID_JSON_MODEL", "json_tree model must contain a non-empty nodes array")
    idx = 0
    seen = 0
    while True:
        seen += 1
        if seen > len(nodes) + 1 or not isinstance(idx, int) or idx < 0 or idx >= len(nodes):
            raise SmokeTestError("INVALID_JSON_MODEL", "json_tree traversal left the node array")
        node = nodes[idx]
        if not isinstance(node, dict):
            raise SmokeTestError("INVALID_JSON_MODEL", "json_tree node must be an object")
        if "leaf" in node:
            leaf = node["leaf"]
            if isinstance(leaf, dict):
                return {"scores": leaf, "label": max(leaf, key=leaf.get) if leaf else None}
            return {"label": leaf}
        feat = node.get("feature")
        thr = node.get("threshold")
        if not isinstance(feat, int) or isinstance(feat, bool) or feat < 0 or feat >= len(x):
            raise SmokeTestError("INVALID_JSON_MODEL", f"json_tree node feature {feat!r} out of range")
        if isinstance(thr, bool) or not isinstance(thr, (int, float)):
            raise SmokeTestError("INVALID_JSON_MODEL", "json_tree node threshold must be a number")
        idx = node.get("left") if x[feat] <= float(thr) else node.get("right")


def _read_safetensors(path: Path) -> dict[str, list[float]]:
    """parse a safetensors file (8-byte little-endian header length, JSON header, raw tensor bytes)."""
    import struct

    raw = path.read_bytes()
    if len(raw) < 8:
        raise SmokeTestError("INVALID_SAFETENSORS", f"{path.name} is too short")
    (hlen,) = struct.unpack("<Q", raw[:8])
    if hlen > len(raw) - 8 or hlen > 100_000_000:
        raise SmokeTestError("INVALID_SAFETENSORS", f"{path.name} header length is invalid")
    try:
        header = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise SmokeTestError("INVALID_SAFETENSORS", f"{path.name} header is not JSON") from exc
    if not isinstance(header, dict):
        raise SmokeTestError("INVALID_SAFETENSORS", f"{path.name} header must be an object")
    body = raw[8 + hlen :]
    tensors: dict[str, list[float]] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict) or meta.get("dtype") not in ("F32", "F64"):
            raise SmokeTestError("INVALID_SAFETENSORS", f"tensor {name!r} must use dtype F32 or F64")
        offsets = meta.get("data_offsets")
        if not (isinstance(offsets, list) and len(offsets) == 2 and all(isinstance(o, int) for o in offsets)):
            raise SmokeTestError("INVALID_SAFETENSORS", f"tensor {name!r} has invalid data_offsets")
        start, end = offsets
        if start < 0 or end < start or end > len(body):
            raise SmokeTestError("INVALID_SAFETENSORS", f"tensor {name!r} offsets out of range")
        chunk = body[start:end]
        width = 4 if meta["dtype"] == "F32" else 8
        if len(chunk) % width:
            raise SmokeTestError("INVALID_SAFETENSORS", f"tensor {name!r} byte length is not aligned")
        fmt = "<" + ("f" if width == 4 else "d") * (len(chunk) // width)
        tensors[name] = list(struct.unpack(fmt, chunk))
    return tensors


def _run_safe_format_smoke(root: Path, manifest: dict[str, Any], family: str) -> dict[str, Any]:
    fmt = manifest.get("bundle_format")
    x = _features_from_example(manifest["example_input"])
    if family == "safetensors":
        st_files = sorted(root.rglob("*.safetensors"))
        if not st_files:
            raise SmokeTestError("MISSING_SAFETENSORS_MODEL", "safetensors_json bundle contains no .safetensors file")
        meta_path = root / "model.json"
        if not meta_path.is_file():
            raise SmokeTestError("MISSING_MODEL_JSON", "safetensors_json bundle must contain model.json")
        meta = _load_json_file(meta_path)
        tensors = _read_safetensors(st_files[0])
        if not isinstance(meta, dict):
            raise SmokeTestError("INVALID_JSON_MODEL", "model.json must be an object")
        labels = list(meta.get("labels", ()))
        weights = tensors.get(str(meta.get("weights_tensor", "weights")))
        biases = tensors.get(str(meta.get("biases_tensor", "biases")))
        if weights is None or biases is None:
            raise SmokeTestError("INVALID_SAFETENSORS", "safetensors file must contain weights and biases tensors")
        dims = int(meta.get("dims", len(x)))
        head = {
            "type": "linear_logistic",
            "dims": dims,
            "labels": labels,
            "weights": {lab: weights[i * dims : (i + 1) * dims] for i, lab in enumerate(labels)},
            "biases": {lab: biases[i] for i, lab in enumerate(labels) if i < len(biases)},
        }
        return _score_linear_head(head, x)
    if fmt in JSON_TREE_BUNDLE_FORMATS:
        model_path = root / "model.json"
        if not model_path.is_file():
            model_path = root / "tree.json"
        if not model_path.is_file():
            raise SmokeTestError("MISSING_MODEL_JSON", "json_tree bundle must contain model.json or tree.json")
        return _score_tree(_load_json_file(model_path), x)
    head_path = root / "head_linear.json"
    if not head_path.is_file():
        head_path = root / "model.json"
    if not head_path.is_file():
        raise SmokeTestError("MISSING_MODEL_JSON", "pure-JSON linear bundle must contain head_linear.json or model.json")
    return _score_linear_head(_load_json_file(head_path), x)
