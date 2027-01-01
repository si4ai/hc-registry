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

from hc_registry.validator import ed25519_public_key_problem, is_https_url, parse_iso8601

ALLOWED_EXACT_NAMES = frozenset({"manifest.json", "SIGNATURE", "README.md", "LICENSE"})
ALLOWED_EXTENSIONS = frozenset({".onnx"})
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


def _check_allowlist_path(member_path: str) -> str:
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
    if name not in ALLOWED_EXACT_NAMES and suffix not in ALLOWED_EXTENSIONS:
        raise SmokeTestError("DISALLOWED_BUNDLE_FILE", f"disallowed file in bundle: {member_path!r}")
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


def extract_and_verify_archive(archive_path: Path, dest_dir: Path) -> list[str]:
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
                clean_rel = _check_allowlist_path(info.filename)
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
                clean_rel = _check_allowlist_path(member.name)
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
            files_verified = extract_and_verify_archive(archive_path, extract_dir)
            onnx_files = sorted(extract_dir.rglob("*.onnx"))
            if not onnx_files:
                raise SmokeTestError("MISSING_ONNX_MODEL", "bundle contains no .onnx file")
            verify_onnx_opset(onnx_files, manifest)

            actual_output = _run_onnx_smoke(onnx_files, manifest["example_input"])
            verify_expected_output(actual_output, manifest["expected_output"])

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
