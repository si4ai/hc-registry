"""Registry v0.2: three safe zero-pickle formats, banned formats, trusted publisher rejection, hc-runtime smoke."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import shutil
import struct
import subprocess
import zipfile
from pathlib import Path

import pytest

from hc_registry.smoke import smoke_test_bundle
from hc_registry.validator import validate_registry
from test_registry import NOW, _make_signed_fixture

HC_ROOT = Path(__file__).resolve().parent / "fixtures" / "hc031"


def _resign(reg: Path, manifest_path: Path, archive: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = archive.read_bytes()
    manifest["sha256"] = hashlib.sha256(payload).hexdigest()
    manifest["size_bytes"] = len(payload)
    # Recover the fixture private key is impossible; sign with a fresh key and update trust key.
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    priv = Ed25519PrivateKey.generate()
    manifest["signature_ed25519"] = base64.b64encode(priv.sign(payload)).decode("ascii")
    keys_path = reg / "trust-keys.json"
    keys = json.loads(keys_path.read_text(encoding="utf-8"))
    keys["keys"][0]["public_key_b64"] = base64.b64encode(
        priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    ).decode("ascii")
    keys_path.write_text(json.dumps(keys, indent=2), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _zip_files(path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)


def _safetensors_linear(labels: list[str], weights: list[list[float]], biases: list[float]) -> bytes:
    flat_w = [v for row in weights for v in row]
    dims = len(weights[0])
    w_bytes = struct.pack("<" + "f" * len(flat_w), *flat_w)
    b_bytes = struct.pack("<" + "f" * len(biases), *biases)
    header = {
        "weights": {"dtype": "F32", "shape": [len(labels), dims], "data_offsets": [0, len(w_bytes)]},
        "biases": {"dtype": "F32", "shape": [len(labels)], "data_offsets": [len(w_bytes), len(w_bytes) + len(b_bytes)]},
    }
    hjson = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hjson)) + hjson + w_bytes + b_bytes


def _fixture_with_archive(tmp_path: Path, files: dict[str, bytes], overrides: dict) -> tuple[Path, Path, Path]:
    reg, mpath, zpath = _make_signed_fixture(tmp_path, manifest_overrides=overrides)
    _zip_files(zpath, files)
    _resign(reg, mpath, zpath)
    return reg, mpath, zpath


LINEAR_HEAD = {
    "type": "linear_logistic",
    "dims": 2,
    "labels": ["neg", "pos"],
    "weights": {"neg": [-1.0, -1.0], "pos": [1.0, 1.0]},
    "biases": {"neg": 0.0, "pos": 0.5},
}


def test_json_linear_bundle_validates_and_smokes(tmp_path: Path) -> None:
    reg, mpath, zpath = _fixture_with_archive(
        tmp_path,
        {"head_linear.json": json.dumps(LINEAR_HEAD).encode(), "manifest.json": b"{}"},
        {
            "bundle_format": "json_linear",
            "opset": None,
            "example_input": {"features": [1.0, 2.0]},
            "expected_output": {"keys": ["logits"], "types": {"logits": "object"}},
        },
    )
    manifest = json.loads(mpath.read_text())
    manifest.pop("opset", None)
    mpath.write_text(json.dumps(manifest))
    val = validate_registry(reg, now=NOW)
    assert val.ok, val.findings
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert rep.ok, rep.to_dict()
    assert "logits" in rep.output_keys


def test_linear_classifier_format_identifier_accepted(tmp_path: Path) -> None:
    reg, mpath, zpath = _fixture_with_archive(
        tmp_path,
        {"head_linear.json": json.dumps(LINEAR_HEAD).encode()},
        {
            "bundle_format": "linear_classifier",
            "example_input": {"features": [0.0, 0.0]},
            "expected_output": {"keys": ["logits"]},
        },
    )
    manifest = json.loads(mpath.read_text())
    manifest.pop("opset", None)
    mpath.write_text(json.dumps(manifest))
    assert validate_registry(reg, now=NOW).ok
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert rep.ok, rep.to_dict()


def test_json_tree_bundle_smokes(tmp_path: Path) -> None:
    tree = {
        "nodes": [
            {"feature": 0, "threshold": 0.5, "left": 1, "right": 2},
            {"leaf": {"neg": 0.9, "pos": 0.1}},
            {"leaf": {"neg": 0.1, "pos": 0.9}},
        ]
    }
    reg, mpath, zpath = _fixture_with_archive(
        tmp_path,
        {"model.json": json.dumps(tree).encode()},
        {
            "bundle_format": "json_tree",
            "example_input": {"features": [0.8]},
            "expected_output": {"keys": ["scores", "label"]},
        },
    )
    manifest = json.loads(mpath.read_text())
    manifest.pop("opset", None)
    mpath.write_text(json.dumps(manifest))
    assert validate_registry(reg, now=NOW).ok, validate_registry(reg, now=NOW).findings
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert rep.ok, rep.to_dict()


def test_safetensors_json_bundle_smokes(tmp_path: Path) -> None:
    st = _safetensors_linear(["neg", "pos"], [[-1.0, -1.0], [1.0, 1.0]], [0.0, 0.5])
    meta = {"labels": ["neg", "pos"], "dims": 2}
    reg, mpath, zpath = _fixture_with_archive(
        tmp_path,
        {"model.safetensors": st, "model.json": json.dumps(meta).encode()},
        {
            "bundle_format": "safetensors_json",
            "example_input": {"features": [1.0, 1.0]},
            "expected_output": {"keys": ["logits"]},
        },
    )
    manifest = json.loads(mpath.read_text())
    manifest.pop("opset", None)
    mpath.write_text(json.dumps(manifest))
    assert validate_registry(reg, now=NOW).ok, validate_registry(reg, now=NOW).findings
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert rep.ok, rep.to_dict()


@pytest.mark.parametrize("bad", ["evil.pkl", "model.joblib", "weights.pt", "weights.pth", "hook.py", "native.so", "native.dll", "native.dylib"])
def test_banned_files_rejected_in_json_bundle(tmp_path: Path, bad: str) -> None:
    reg, mpath, zpath = _fixture_with_archive(
        tmp_path,
        {"head_linear.json": json.dumps(LINEAR_HEAD).encode(), bad: b"bad"},
        {"bundle_format": "json_linear", "example_input": {"features": [1.0, 1.0]}, "expected_output": {"keys": ["logits"]}},
    )
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert not rep.ok
    assert rep.error_code == "DISALLOWED_BUNDLE_FILE"


@pytest.mark.parametrize("fmt", ["pickle", "joblib", "pytorch"])
def test_banned_bundle_format_rejected(tmp_path: Path, fmt: str) -> None:
    reg, mpath, _ = _make_signed_fixture(tmp_path, manifest_overrides={"bundle_format": fmt})
    val = validate_registry(reg, now=NOW)
    assert not val.ok
    assert any(f.code == "INVALID_BUNDLE_FORMAT" for f in val.findings)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _init_repo(reg: Path) -> str:
    _git(reg, "init", "-q")
    _git(reg, "config", "user.email", "registry")
    _git(reg, "config", "user.name", "registry")
    _git(reg, "add", "-A")
    _git(reg, "commit", "-q", "-m", "base")
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=reg, check=True, capture_output=True, text=True).stdout.strip()


def _add_maintainer_record(reg: Path) -> None:
    (reg / "publishers" / "si4ai.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "org": "si4ai",
                "display_name": "si4ai",
                "trusted": True,
                "authorized_github_actors": ["si4ai-builder[bot]"],
                "authorized_github_teams": ["si4ai/maintainers"],
                "key_ids": [],
                "contact_url": "https://github.com/si4ai/hc-registry/issues",
            }
        ),
        encoding="utf-8",
    )


def _new_publisher(reg: Path, trusted: bool) -> str:
    rel = "publishers/neworg.json"
    (reg / rel).write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "org": "neworg",
                "display_name": "neworg",
                "trusted": trusted,
                "authorized_github_actors": ["neworg-bot"],
                "key_ids": [],
                "contact_url": "https://example.com/issues",
            }
        ),
        encoding="utf-8",
    )
    return rel


def test_new_publisher_trusted_true_rejected_for_non_maintainer(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    _add_maintainer_record(reg)
    base = _init_repo(reg)
    rel = _new_publisher(reg, True)
    res = validate_registry(reg, pr_actor="outsider", changed_files=[rel], deleted_files=[], base_ref=base, now=NOW)
    assert not res.ok
    assert any(f.code == "UNAUTHORIZED_TRUSTED_PUBLISHER" for f in res.findings)


def test_new_publisher_trusted_false_allowed_for_non_maintainer(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    _add_maintainer_record(reg)
    base = _init_repo(reg)
    rel = _new_publisher(reg, False)
    res = validate_registry(reg, pr_actor="outsider", changed_files=[rel], deleted_files=[], base_ref=base, now=NOW)
    assert not any(f.code == "UNAUTHORIZED_TRUSTED_PUBLISHER" for f in res.findings)


def test_new_publisher_trusted_true_allowed_for_maintainer(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    _add_maintainer_record(reg)
    base = _init_repo(reg)
    rel = _new_publisher(reg, True)
    res = validate_registry(reg, pr_actor="si4ai-builder[bot]", changed_files=[rel], deleted_files=[], base_ref=base, now=NOW)
    assert not any(f.code == "UNAUTHORIZED_TRUSTED_PUBLISHER" for f in res.findings)


def _zip_dir(src: Path, dest: Path) -> None:
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(src).as_posix())


@pytest.mark.skipif(shutil.which("hc-runtime") is None, reason="hc-runtime not installed")
@pytest.mark.parametrize(
    "dirname,bundle_format,runtime",
    [("linear", "linear_classifier", "blas_linear"), ("onnx", "onnx_classifier", "onnxruntime-cpu")],
)
def test_hc_031_bundle_smoke_via_hc_runtime(tmp_path: Path, dirname: str, bundle_format: str, runtime: str) -> None:
    src = HC_ROOT / "linear"
    assert src.is_dir(), f"missing committed hc 0.3.1 fixture {src}"
    if dirname == "onnx":
        # derive the ONNX fixture here from the committed linear bundle so no
        # binary model file is committed to git.
        from hybrid_classifier.bundles.onnx_builder import build_head_onnx_bytes

        built = tmp_path / "onnx-fixture"
        shutil.copytree(src, built)
        head = json.loads((built / "head_linear.json").read_text(encoding="utf-8"))
        (built / "model.onnx").write_bytes(build_head_onnx_bytes(head))
        inner = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
        model = (built / "model.onnx").read_bytes()
        inner["artifact_type"] = "onnx_classifier"
        inner["runtime_hint"] = "onnxruntime-cpu"
        inner["files"] = [e for e in inner["files"] if e["path"] != "model.onnx"] + [
            {"path": "model.onnx", "sha256": hashlib.sha256(model).hexdigest(), "size_bytes": len(model)}
        ]
        (built / "manifest.json").write_text(json.dumps(inner, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        src = built
    overrides = {
        "bundle_format": bundle_format,
        "example_input": {"features": [0.0] * 64},
        "expected_output": {"keys": ["logits", "decision"], "types": {"logits": "object", "decision": "string"}},
    }
    if bundle_format == "linear_classifier":
        overrides["opset"] = None
    reg, mpath, zpath = _make_signed_fixture(tmp_path, manifest_overrides=overrides)
    _zip_dir(src, zpath)
    _resign(reg, mpath, zpath)
    if bundle_format == "linear_classifier":
        manifest = json.loads(mpath.read_text())
        manifest.pop("opset", None)
        mpath.write_text(json.dumps(manifest))
    val = validate_registry(reg, now=NOW)
    assert val.ok, val.findings
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert rep.ok, rep.to_dict()
    assert "logits" in rep.output_keys
