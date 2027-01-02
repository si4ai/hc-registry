"""Comprehensive unit and negative-probe tests for all 7 hc-registry v1 completeness gates."""

from __future__ import annotations

import base64
import hashlib
import os
import subprocess
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from hc_registry.catalog import build_catalog
from hc_registry.links import link_status_document, render_summary_markdown
from hc_registry.cli import main as cli_main
from hc_registry.links import check_registry_links
from hc_registry.smoke import onnx_default_opset, smoke_test_bundle
from hc_registry.validator import validate_registry

NOW = datetime(2027, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _field_varint(field_num: int, val: int) -> bytes:
    return _varint((field_num << 3) | 0) + _varint(val)


def _field_bytes(field_num: int, data: bytes) -> bytes:
    return _varint((field_num << 3) | 2) + _varint(len(data)) + data


def _build_identity_onnx(opset: int = 13) -> bytes:
    """Build a minimal valid ONNX protobuf: Identity(x: float[1,2]) -> y: float[1,2]."""
    def _dim(v: int) -> bytes:
        return _field_varint(1, v)

    shape = _field_bytes(1, _dim(1)) + _field_bytes(1, _dim(2))
    tensor_type = _field_varint(1, 1) + _field_bytes(2, shape)  # elem_type=FLOAT(1)
    type_proto = _field_bytes(1, tensor_type)

    inp_vi = _field_bytes(1, b"x") + _field_bytes(2, type_proto)
    out_vi = _field_bytes(1, b"y") + _field_bytes(2, type_proto)
    node = _field_bytes(1, b"x") + _field_bytes(2, b"y") + _field_bytes(4, b"Identity")
    graph = (
        _field_bytes(1, node)
        + _field_bytes(2, b"smoke_graph")
        + _field_bytes(11, inp_vi)
        + _field_bytes(12, out_vi)
    )
    opset_import = _field_varint(2, opset)
    return (
        _field_varint(1, 7)  # ir_version = 7
        + _field_bytes(7, graph)
        + _field_bytes(8, opset_import)
    )


def _make_signed_fixture(
    tmp_path: Path,
    *,
    org: str = "acme",
    name: str = "text-guard",
    version: str = "1.0.0",
    trusted: bool = True,
    extra_zip_files: dict[str, bytes] | None = None,
    manifest_overrides: dict | None = None,
    key_overrides: dict | None = None,
) -> tuple[Path, Path, Path]:
    """Create a complete valid registry tree + signed ONNX zip bundle in tmp_path."""
    reg = tmp_path / "reg"
    (reg / "publishers").mkdir(parents=True)
    (reg / "bundles" / org / name).mkdir(parents=True)

    priv = Ed25519PrivateKey.generate()
    pub_raw = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    pub_b64 = base64.b64encode(pub_raw).decode("ascii")
    key_id = f"{org}-key-2027"

    bundle_zip = tmp_path / f"{org}-{name}-{version}.zip"
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("model.onnx", _build_identity_onnx(opset=13))
        zf.writestr("manifest.json", json.dumps({"name": name, "version": version}))
        zf.writestr("LICENSE", "Apache-2.0\n")
        zf.writestr("README.md", "# test bundle\n")
        if extra_zip_files:
            for fname, fbytes in extra_zip_files.items():
                zf.writestr(fname, fbytes)

    payload = bundle_zip.read_bytes()
    sha256 = hashlib.sha256(payload).hexdigest()
    sig_b64 = base64.b64encode(priv.sign(payload)).decode("ascii")

    key_entry = {
        "key_id": key_id,
        "org": org,
        "algorithm": "ed25519",
        "public_key_b64": pub_b64,
        "created_at": "2027-01-01T00:00:00Z",
        "not_after": "2028-01-01T00:00:00Z",
        "revoked": False,
        "revoked_at": None,
        "revocation_reason": None,
    }
    if key_overrides:
        key_entry.update(key_overrides)

    trust_keys = {
        "schema_version": "1.0",
        "ttl_seconds": 3600,
        "updated_at": "2027-01-01T00:00:00Z",
        "keys": [key_entry],
    }
    (reg / "trust-keys.json").write_text(json.dumps(trust_keys, indent=2), encoding="utf-8")

    publisher = {
        "schema_version": "1.0",
        "org": org,
        "display_name": org.upper(),
        "trusted": trusted,
        "authorized_github_actors": ["acme-release[bot]"],
        "authorized_github_teams": ["acme/maintainers"],
        "key_ids": [key_id],
        "contact_url": "https://github.com/example-org/text-guard/issues",
    }
    (reg / "publishers" / f"{org}.json").write_text(json.dumps(publisher, indent=2), encoding="utf-8")

    manifest = {
        "schema_version": "1.0",
        "org": org,
        "name": name,
        "version": version,
        "summary": "Compact ONNX identity smoke classifier for registry tests.",
        "task": "classification",
        "domain": "security",
        "license": "Apache-2.0",
        "issues_url": "https://github.com/example-org/text-guard/issues",
        "bundle_format": "hc-onnx-v1",
        "model_backend": "onnxruntime",
        "cycle_id": "cycle-001",
        "operating_profile": "balanced",
        "target_perf_range": {"metric": "f1", "min": 0.90, "max": 0.96, "p95_latency_ms": 4.2},
        "min_runtime_version": "0.3.0",
        "max_runtime_version": "0.9.0",
        "opset": 13,
        "download_url": "https://example.com/releases/acme-text-guard-1.0.0.zip",
        "sha256": sha256,
        "size_bytes": len(payload),
        "signature_ed25519": sig_b64,
        "key_id": key_id,
        "example_input": {"x": [[1.0, 2.0]]},
        "expected_output": {
            "keys": ["y"],
            "types": {"y": "array"},
            "shapes": {"y": [1, 2]},
        },
        "training_data": {
            "summary": "Synthetic unit-test data with zero personal information.",
            "sources": ["synthetic-v1"],
            "pii_free_attested": True,
            "rights_attested": True,
        },
        "data_license": "CC0-1.0",
        "published_at": "2027-01-01T00:00:00Z",
    }
    if manifest_overrides:
        manifest.update(manifest_overrides)

    manifest_path = reg / "bundles" / org / name / f"{version}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return reg, manifest_path, bundle_zip


def test_repo_root_validates_cleanly() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    res = validate_registry(repo_root, now=NOW)
    assert res.ok, res.findings
    assert res.publishers_checked >= 1
    assert res.keys_checked == 1


def test_valid_bundle_and_real_onnx_smoke_pass(tmp_path: Path) -> None:
    reg, manifest_path, bundle_zip = _make_signed_fixture(tmp_path)
    val = validate_registry(
        reg,
        now=NOW,
        pr_actor="acme-release[bot]",
        changed_files=["bundles/acme/text-guard/1.0.0.json"],
    )
    assert val.ok, val.findings
    assert val.review_tier == "verified-publisher"

    rep = smoke_test_bundle(
        manifest_path,
        reg / "trust-keys.json",
        local_bundle_path=bundle_zip,
        runtime_version="0.3.1",
        now=NOW,
    )
    assert rep.ok, rep.to_dict()
    assert "model.onnx" in rep.files_verified
    assert rep.output_keys == ["y"]


def test_gate1_disallowed_license_rejected(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path, manifest_overrides={"license": "GPL-3.0"})
    res = validate_registry(reg, now=NOW)
    assert not res.ok
    assert any(f.code == "DISALLOWED_LICENSE" for f in res.findings)


def test_gate1_missing_issues_url_rejected(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path, manifest_overrides={"issues_url": ""})
    res = validate_registry(reg, now=NOW)
    assert not res.ok
    assert any(f.code == "MISSING_OR_INVALID_ISSUES_URL" for f in res.findings)


def test_gate2_unauthorized_namespace_pr_rejected(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    res = validate_registry(
        reg,
        now=NOW,
        pr_actor="random-attacker",
        changed_files=["bundles/acme/text-guard/1.0.0.json"],
    )
    assert not res.ok
    assert any(f.code == "UNAUTHORIZED_NAMESPACE_ACTOR" for f in res.findings)


def test_gate2_first_time_publisher_review_tier(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path, trusted=False)
    res = validate_registry(
        reg,
        now=NOW,
        pr_actor="acme-release[bot]",
        changed_files=["bundles/acme/text-guard/1.0.0.json"],
    )
    assert res.ok, res.findings
    assert res.review_tier == "first-time-publisher"


def test_gate3_revoked_and_expired_keys_rejected(tmp_path: Path) -> None:
    reg_rev, m_rev, z_rev = _make_signed_fixture(
        tmp_path / "rev",
        key_overrides={
            "revoked": True,
            "revoked_at": "2027-02-01T00:00:00Z",
            "revocation_reason": "key leaked",
        },
    )
    val_rev = validate_registry(reg_rev, now=NOW)
    assert not val_rev.ok
    assert any(f.code == "REVOKED_KEY" for f in val_rev.findings)
    smoke_rev = smoke_test_bundle(m_rev, reg_rev / "trust-keys.json", local_bundle_path=z_rev, now=NOW)
    assert not smoke_rev.ok
    assert smoke_rev.error_code == "REVOKED_KEY"

    reg_exp, m_exp, z_exp = _make_signed_fixture(
        tmp_path / "exp",
        key_overrides={"not_after": "2027-03-01T00:00:00Z"},
    )
    val_exp = validate_registry(reg_exp, now=NOW)
    assert not val_exp.ok
    assert any(f.code == "EXPIRED_KEY" for f in val_exp.findings)
    smoke_exp = smoke_test_bundle(m_exp, reg_exp / "trust-keys.json", local_bundle_path=z_exp, now=NOW)
    assert not smoke_exp.ok
    assert smoke_exp.error_code == "EXPIRED_KEY"


def test_gate4_runtime_version_mismatch_rejected(tmp_path: Path) -> None:
    reg, mpath, zpath = _make_signed_fixture(tmp_path)
    too_old = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, runtime_version="0.2.9", now=NOW)
    assert not too_old.ok
    assert too_old.error_code == "RUNTIME_VERSION_TOO_OLD"

    too_new = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, runtime_version="1.0.0", now=NOW)
    assert not too_new.ok
    assert too_new.error_code == "RUNTIME_VERSION_TOO_NEW"


@pytest.mark.parametrize(
    "bad_name,expected_code",
    [
        ("evil.pkl", "DISALLOWED_BUNDLE_FILE"),
        ("hook.py", "DISALLOWED_BUNDLE_FILE"),
        ("../escape.onnx", "PATH_TRAVERSAL"),
    ],
)
def test_gate5_disallowed_bundle_files_rejected(tmp_path: Path, bad_name: str, expected_code: str) -> None:
    reg, mpath, zpath = _make_signed_fixture(tmp_path, extra_zip_files={bad_name: b"bad"})
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert not rep.ok
    assert rep.error_code == expected_code


def test_gate5_smoke_output_shape_mismatch_rejected(tmp_path: Path) -> None:
    reg, mpath, zpath = _make_signed_fixture(
        tmp_path,
        manifest_overrides={"expected_output": {"keys": ["y"], "types": {"y": "array"}, "shapes": {"y": [1, 99]}}},
    )
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert not rep.ok
    assert rep.error_code == "OUTPUT_SHAPE_MISMATCH"


def test_gate6_yank_and_no_delete_and_training_data_attestation(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    del_res = validate_registry(reg, now=NOW, deleted_files=["bundles/acme/text-guard/1.0.0.json"])
    assert not del_res.ok
    assert any(f.code == "HISTORICAL_BUNDLE_DELETED" for f in del_res.findings)

    reg_yank, _, _ = _make_signed_fixture(
        tmp_path / "yank",
        manifest_overrides={"yanked": True, "yanked_at": "2027-05-01T00:00:00Z", "yanked_reason": "superseded"},
    )
    assert validate_registry(reg_yank, now=NOW).ok

    reg_no_att, _, _ = _make_signed_fixture(
        tmp_path / "noatt",
        manifest_overrides={
            "training_data": {"summary": "Missing attestation flags.", "pii_free_attested": False, "rights_attested": True}
        },
    )
    att_res = validate_registry(reg_no_att, now=NOW)
    assert not att_res.ok
    assert any(f.code == "MISSING_PII_ATTESTATION" for f in att_res.findings)


def test_gate7_link_rot_checker_pass_and_404(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    ok_res = check_registry_links(reg, fetcher=lambda url, t: (True, 200, None))
    assert ok_res["ok"] is True
    assert ok_res["checked"] == 1
    assert ok_res["broken_count"] == 0

    bad_res = check_registry_links(reg, fetcher=lambda url, t: (False, 404, "HTTP 404"))
    assert bad_res["ok"] is False
    assert bad_res["broken_count"] == 1
    assert bad_res["items"][0]["status_code"] == 404


def test_catalog_build_outputs_index_html_and_llms_txt(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    out_dir = tmp_path / "site"
    res = build_catalog(reg, out_dir, generated_at="2027-06-01T00:00:00Z")
    assert res["ok"] is True
    assert res["bundle_count"] == 1

    idx = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
    assert idx["bundle_count"] == 1
    b = idx["bundles"][0]
    assert b["issues_url"] == "https://github.com/example-org/text-guard/issues"
    expected_pull = "curl -fsSL https://si4ai.github.io/hc-registry/bundles/acme/text-guard/1.0.0.json"
    assert b["pull_command"] == expected_pull
    assert (out_dir / "bundles" / "acme" / "text-guard" / "1.0.0.json").is_file()

    html = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "Report an issue with this artifact" in html
    assert expected_pull in html
    assert "hc pull" not in html
    assert "https://github.com/example-org/text-guard/issues" in html
    assert "Registry escalation" in html

    llms = (out_dir / "llms.txt").read_text(encoding="utf-8")
    assert "index.json" in llms
    assert "trust-keys.json" in llms
    assert "README.md" in llms


def test_cli_validate_and_build_catalog(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    assert cli_main(["validate", "--root", str(reg), "--format", "json"]) == 0
    assert cli_main(["build-catalog", "--root", str(reg), "--output", str(tmp_path / "out"), "--format", "md"]) == 0


REPO_ROOT = Path(__file__).resolve().parent.parent


def _git(repo: Path, *args: str) -> str:
    env = dict(os.environ, GIT_AUTHOR_NAME="registry-test", GIT_AUTHOR_EMAIL="registry-test" + chr(64) + "example.invalid",
               GIT_COMMITTER_NAME="registry-test", GIT_COMMITTER_EMAIL="registry-test" + chr(64) + "example.invalid")
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, env=env)
    return proc.stdout.strip()


def _commit_all(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _git_fixture(tmp_path: Path, **kwargs) -> tuple[Path, Path, Path, str]:
    reg, manifest_path, bundle_zip = _make_signed_fixture(tmp_path, **kwargs)
    _git(reg, "init", "-q", "-b", "main")
    base = _commit_all(reg, "base")
    return reg, manifest_path, bundle_zip, base


def _pr_validate(reg: Path, base: str, actor: str):
    head = _commit_all(reg, "pr")
    return cli_main(["validate", "--root", str(reg), "--pr-actor", actor, "--base-ref", base, "--head-ref", head, "--format", "json"])


def _edit_json(path: Path, **updates) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(updates)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def test_root_keyring_has_no_placeholder_key() -> None:
    tk = json.loads((REPO_ROOT / "trust-keys.json").read_text(encoding="utf-8"))
    assert [(entry["key_id"], entry["org"]) for entry in tk["keys"]] == [("si4ai-2027-01", "si4ai")]
    pub = json.loads((REPO_ROOT / "publishers" / "si4ai.json").read_text(encoding="utf-8"))
    assert pub["key_ids"] == ["si4ai-2027-01"]
    for entry in tk["keys"]:
        assert base64.b64decode(entry["public_key_b64"]) != bytes(32)


@pytest.mark.parametrize(
    "bad_key",
    [
        base64.b64encode(bytes(32)).decode("ascii"),  # all-zero (order 4)
        base64.b64encode(b"\x01" + bytes(31)).decode("ascii"),  # identity
        base64.b64encode(bytes.fromhex("ec" + "ff" * 30 + "7f")).decode("ascii"),  # order 2
        base64.b64encode(bytes.fromhex("26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05")).decode("ascii"),
        "not base64!!",
        base64.b64encode(bytes(31)).decode("ascii"),  # wrong length
    ],
)
def test_invalid_or_low_order_public_keys_rejected(tmp_path: Path, bad_key: str) -> None:
    reg, mpath, zpath = _make_signed_fixture(tmp_path, key_overrides={"public_key_b64": bad_key})
    res = validate_registry(reg, now=NOW)
    assert not res.ok
    assert any(f.code == "INVALID_PUBLIC_KEY" for f in res.findings), res.findings
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert not rep.ok
    assert rep.error_code == "INVALID_PUBLIC_KEY"


def test_immutable_existing_version_rejects_sha_change_even_with_yank(tmp_path: Path) -> None:
    reg, mpath, _, base = _git_fixture(tmp_path)
    _edit_json(mpath, sha256="a" * 64)
    assert _pr_validate(reg, base, "acme-release[bot]") == 1

    reg2, mpath2, _, base2 = _git_fixture(tmp_path / "yank")
    _edit_json(
        mpath2,
        yanked=True,
        yanked_at="2027-05-01T00:00:00Z",
        yanked_reason="superseded",
        download_url="https://example.com/releases/replaced.zip",
    )
    assert _pr_validate(reg2, base2, "acme-release[bot]") == 1
    res = validate_registry(
        reg2,
        now=NOW,
        pr_actor="acme-release[bot]",
        changed_files=["bundles/acme/text-guard/1.0.0.json"],
        base_ref=base2,
    )
    assert any(f.code == "IMMUTABLE_BUNDLE_MODIFIED" and "download_url" in f.message for f in res.findings), res.findings


def test_immutable_existing_version_allows_yank_only(tmp_path: Path) -> None:
    reg, mpath, _, base = _git_fixture(tmp_path)
    _edit_json(mpath, yanked=True, yanked_at="2027-05-01T00:00:00Z", yanked_reason="superseded")
    assert _pr_validate(reg, base, "acme-release[bot]") == 0


def test_new_bundle_version_is_not_treated_as_modification(tmp_path: Path) -> None:
    reg, mpath, _, base = _git_fixture(tmp_path)
    new_path = mpath.with_name("1.1.0.json")
    data = json.loads(mpath.read_text(encoding="utf-8"))
    data["version"] = "1.1.0"
    new_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    assert _pr_validate(reg, base, "acme-release[bot]") == 0


def test_cli_pr_actor_without_base_ref_fails_closed(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    assert cli_main(["validate", "--root", str(reg), "--pr-actor", "acme-release[bot]", "--changed-files", "bundles/acme/text-guard/1.0.0.json"]) == 1


def test_publisher_edit_by_unauthorized_actor_rejected_and_requires_maintainer(tmp_path: Path) -> None:
    reg, _, _, base = _git_fixture(tmp_path)
    pub_path = reg / "publishers" / "acme.json"
    _edit_json(pub_path, authorized_github_actors=["acme-release[bot]", "random-attacker"])
    head = _commit_all(reg, "pr")
    changed = ["publishers/acme.json"]
    res = validate_registry(reg, now=NOW, pr_actor="random-attacker", changed_files=changed, base_ref=base)
    assert not res.ok
    assert any(f.code == "UNAUTHORIZED_PUBLISHER_EDIT" for f in res.findings), res.findings
    assert res.review_tier == "maintainer_required"
    ok = validate_registry(reg, now=NOW, pr_actor="acme-release[bot]", changed_files=changed, base_ref=base)
    assert ok.ok, ok.findings
    assert ok.review_tier == "maintainer_required"
    assert head


def test_trust_keys_change_requires_maintainer_and_registry_maintainer_actor(tmp_path: Path) -> None:
    reg, _, _, base = _git_fixture(tmp_path)
    tk_path = reg / "trust-keys.json"
    _edit_json(tk_path, ttl_seconds=7200)
    res = validate_registry(reg, now=NOW, pr_actor="acme-release[bot]", changed_files=["trust-keys.json"], base_ref=base)
    assert res.review_tier == "maintainer_required"
    # acme is not a registry maintainer and the base has no publishers/si4ai.json
    assert not res.ok
    assert any(f.code == "UNAUTHORIZED_KEYRING_ACTOR" for f in res.findings), res.findings


def test_new_publisher_registration_requires_maintainer(tmp_path: Path) -> None:
    reg, _, _, base = _git_fixture(tmp_path)
    src = json.loads((reg / "publishers" / "acme.json").read_text(encoding="utf-8"))
    src.update({"org": "neworg", "key_ids": [], "trusted": False})
    (reg / "publishers" / "neworg.json").write_text(json.dumps(src, indent=2), encoding="utf-8")
    res = validate_registry(reg, now=NOW, pr_actor="someone", changed_files=["publishers/neworg.json"], base_ref=base)
    assert res.ok, res.findings
    assert res.review_tier == "maintainer_required"


def test_rights_attested_false_rejected(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(
        tmp_path,
        manifest_overrides={
            "training_data": {
                "summary": "Synthetic unit-test data with zero personal information.",
                "pii_free_attested": True,
                "rights_attested": False,
            }
        },
    )
    res = validate_registry(reg, now=NOW)
    assert not res.ok
    assert any(f.code == "MISSING_RIGHTS_ATTESTATION" for f in res.findings)


@pytest.mark.parametrize("bad", ["proprietary", "TODO", "unlicensed", "CC-BY-NC-4.0", ""])
def test_data_license_outside_spdx_allowlist_rejected(tmp_path: Path, bad: str) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path, manifest_overrides={"data_license": bad})
    res = validate_registry(reg, now=NOW)
    assert not res.ok
    assert any(f.code == "DISALLOWED_DATA_LICENSE" for f in res.findings)


def test_smoke_rejects_declared_opset_mismatch(tmp_path: Path) -> None:
    reg, mpath, zpath = _make_signed_fixture(tmp_path, manifest_overrides={"opset": 20})
    assert onnx_default_opset(_build_identity_onnx(opset=13)) == 13
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert not rep.ok
    assert rep.error_code == "OPSET_MISMATCH"


def test_link_rot_reports_unavailable_status_and_summary(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    bad = check_registry_links(reg, fetcher=lambda url, t: (False, 404, "HTTP 404"))
    assert bad["items"][0]["status"] == "unavailable"
    assert bad["unavailable_count"] == 1
    good = check_registry_links(reg, fetcher=lambda url, t: (True, 200, None))
    assert good["items"][0]["status"] == "available"
    summary = render_summary_markdown(bad)
    assert "UNAVAILABLE: acme/text-guard@1.0.0" in summary
    assert link_status_document(bad)["bundles"] == {"acme/text-guard@1.0.0": "unavailable"}

    (reg / "link-status.json").write_text(json.dumps(link_status_document(bad)), encoding="utf-8")
    out = tmp_path / "site"
    assert build_catalog(reg, out)["ok"] is True
    idx = json.loads((out / "index.json").read_text(encoding="utf-8"))
    assert idx["bundles"][0]["link_status"] == "unavailable"
    assert "unavailable" in (out / "index.html").read_text(encoding="utf-8")


def test_check_links_tool_runs_on_python310_syntax(tmp_path: Path) -> None:
    proc = subprocess.run(
        [os.sys.executable, str(REPO_ROOT / "tools" / "check_links.py"), "--root", str(REPO_ROOT), "--format", "json"],
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src")),
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["ok"] is True


def test_catalog_includes_private_vulnerability_reporting_link(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    out = tmp_path / "site"
    build_catalog(reg, out)
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "https://github.com/si4ai/hc-registry/security/advisories/new" in html
    assert "https://github.com/si4ai/hc-registry/security/advisories/new" in (out / "llms.txt").read_text(encoding="utf-8")


def test_catalog_refuses_invalid_registry(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path, manifest_overrides={"license": "GPL-3.0"})
    out = tmp_path / "site"
    res = build_catalog(reg, out)
    assert res["ok"] is False
    assert not (out / "index.json").exists()
    assert cli_main(["build-catalog", "--root", str(reg), "--output", str(out)]) == 1
