"""channel pointer files, catalog channel/contract fields, and independent canary smoke checks."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import pytest

from hc_registry.catalog import build_catalog
from hc_registry.smoke import smoke_test_bundle
from hc_registry.validator import git_pr_file_changes, validate_registry
from test_registry import NOW, _commit_all, _git_fixture, _make_signed_fixture

HC_LINEAR = Path(__file__).resolve().parent / "fixtures" / "hc031" / "linear"
ZEROS = {"features": [0.0] * 64}
ONES = {"features": [1.0] * 64}


def _codes(result) -> set[str]:
    return {f.code for f in result.findings}


def _manifest(reg: Path, version: str = "1.0.0") -> Path:
    return reg / "bundles" / "acme" / "text-guard" / f"{version}.json"


def _add_version(reg: Path, version: str, **fields) -> Path:
    src = json.loads(_manifest(reg).read_text(encoding="utf-8"))
    src["version"] = version
    src.update(fields)
    path = _manifest(reg, version)
    path.write_text(json.dumps(src, indent=2), encoding="utf-8")
    return path


def _write_channels(reg: Path, doc: dict, org: str = "acme", name: str = "text-guard") -> Path:
    path = reg / "channels" / org / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


def _pointer(**channels) -> dict:
    return {
        "schema_version": "1.0",
        "org": "acme",
        "name": "text-guard",
        "updated_at": "2027-01-02T00:00:00Z",
        "channels": channels,
    }


def _index(reg: Path, tmp_path: Path) -> dict:
    out = tmp_path / "site-out"
    res = build_catalog(reg, out, generated_at="2027-01-02T00:00:00Z")
    assert res["ok"], res
    return json.loads((out / "index.json").read_text(encoding="utf-8"))


# --- channel pointer validation -------------------------------------------------


def test_valid_channel_pointer_passes(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    _add_version(reg, "1.1.0")
    _write_channels(reg, _pointer(stable="1.0.0", shadow="1.1.0"))
    res = validate_registry(reg, now=NOW)
    assert res.ok, res.findings


def test_channel_pointer_null_and_absent_channels_pass(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    _write_channels(reg, _pointer(stable=None))
    res = validate_registry(reg, now=NOW)
    assert res.ok, res.findings


def test_channel_pointing_to_missing_version_fails(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    _write_channels(reg, _pointer(stable="9.9.9"))
    res = validate_registry(reg, now=NOW)
    assert not res.ok
    assert "CHANNEL_TARGET_MISSING" in _codes(res)


def test_channel_pointing_to_yanked_version_fails(tmp_path: Path) -> None:
    reg, mpath, _ = _make_signed_fixture(tmp_path)
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m.update({"yanked": True, "yanked_at": "2027-02-01T00:00:00Z", "yanked_reason": "broken export"})
    mpath.write_text(json.dumps(m), encoding="utf-8")
    _write_channels(reg, _pointer(shadow="1.0.0"))
    res = validate_registry(reg, now=NOW)
    assert not res.ok
    assert "CHANNEL_TARGET_YANKED" in _codes(res)


def test_channel_path_mismatch_fails(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    doc = _pointer(stable="1.0.0")
    doc["name"] = "other-guard"
    _write_channels(reg, doc)
    res = validate_registry(reg, now=NOW)
    assert not res.ok
    assert "CHANNEL_PATH_MISMATCH" in _codes(res)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update({"schema_version": "2.0"}),
        lambda d: d.update({"extra": 1}),
        lambda d: d["channels"].update({"beta": "1.0.0"}),
        lambda d: d["channels"].update({"stable": 3}),
        lambda d: d.pop("updated_at"),
        lambda d: d.update({"updated_at": "yesterday"}),
    ],
)
def test_channel_schema_violations_fail(tmp_path: Path, mutate) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    doc = _pointer(stable="1.0.0")
    mutate(doc)
    _write_channels(reg, doc)
    res = validate_registry(reg, now=NOW)
    assert not res.ok, doc


def test_channel_pointer_at_wrong_depth_fails(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    path = reg / "channels" / "stray.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_pointer(stable="1.0.0")), encoding="utf-8")
    res = validate_registry(reg, now=NOW)
    assert "INVALID_CHANNEL_PATH" in _codes(res)


def test_channel_edit_requires_namespace_authorization(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    _write_channels(reg, _pointer(stable="1.0.0"))
    res = validate_registry(
        reg,
        now=NOW,
        pr_actor="outsider[bot]",
        changed_files=["channels/acme/text-guard.json"],
        deleted_files=[],
    )
    assert "UNAUTHORIZED_NAMESPACE_ACTOR" in _codes(res)
    ok = validate_registry(
        reg,
        now=NOW,
        pr_actor="acme-release[bot]",
        changed_files=["channels/acme/text-guard.json"],
        deleted_files=[],
    )
    assert ok.ok, ok.findings


@pytest.mark.parametrize("trusted", [True, False])
@pytest.mark.parametrize("via_git", [False, True])
def test_channel_deletion_requires_namespace_authorization(tmp_path: Path, trusted: bool, via_git: bool) -> None:
    reg, _, _, _ = _git_fixture(tmp_path, trusted=trusted)
    rel = "channels/acme/text-guard.json"
    path = _write_channels(reg, _pointer(stable="1.0.0"))
    base = _commit_all(reg, "add channel pointer")
    path.unlink()
    head = _commit_all(reg, "delete channel pointer")

    changed, deleted = [], [rel]
    if via_git:
        changed, deleted = git_pr_file_changes(reg, base, head)
        assert changed == []
        assert deleted == [rel]
    tier = "verified-publisher" if trusted else "first-time-publisher"
    res = validate_registry(
        reg,
        now=NOW,
        pr_actor="outsider[bot]",
        changed_files=changed,
        deleted_files=deleted,
        base_ref=base,
    )
    assert not res.ok
    assert any(f.code == "UNAUTHORIZED_NAMESPACE_ACTOR" and f.path == rel for f in res.findings), res.findings
    assert res.review_tier == tier
    ok = validate_registry(
        reg,
        now=NOW,
        pr_actor="acme-release[bot]",
        changed_files=changed,
        deleted_files=deleted,
        base_ref=base,
    )
    assert ok.ok, ok.findings
    assert ok.review_tier == tier


@pytest.mark.parametrize(
    ("rel", "code"),
    [
        ("channels/acme/nested/extra.txt", "UNAUTHORIZED_NAMESPACE_ACTOR"),
        ("channels/stray.json", "UNAUTHORIZED_NAMESPACE"),
        ("channels/unknown/text-guard.json", "UNAUTHORIZED_NAMESPACE"),
    ],
)
def test_any_deleted_channel_path_requires_authorization(tmp_path: Path, rel: str, code: str) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    res = validate_registry(reg, now=NOW, pr_actor="outsider[bot]", changed_files=[], deleted_files=[rel])
    assert not res.ok
    assert any(f.code == code and f.path == rel for f in res.findings), res.findings
    assert res.review_tier != "none"


# --- catalog index.json ---------------------------------------------------------


def test_catalog_exposes_channels_and_contract_fields(tmp_path: Path) -> None:
    reg, mpath, _ = _make_signed_fixture(tmp_path, manifest_overrides={"feature_schema": "text-guard.features.v1"})
    _add_version(reg, "1.1.0", feature_schema={"id": "text-guard.features.v1", "dims": 2})
    no_contract = _add_version(reg, "1.2.0")
    m = json.loads(no_contract.read_text(encoding="utf-8"))
    m.pop("feature_schema")
    no_contract.write_text(json.dumps(m), encoding="utf-8")
    _write_channels(reg, _pointer(stable="1.0.0", shadow="1.1.0"))
    idx = _index(reg, tmp_path)
    assert idx["channels"] == {"acme/text-guard": {"stable": "1.0.0", "shadow": "1.1.0"}}
    by_version = {b["version"]: b for b in idx["bundles"]}
    assert by_version["1.0.0"]["channels"] == ["stable"]
    assert by_version["1.1.0"]["channels"] == ["shadow"]
    assert by_version["1.2.0"]["channels"] == []
    assert by_version["1.0.0"]["feature_schema"] == "text-guard.features.v1"
    assert by_version["1.1.0"]["feature_schema"] == {"id": "text-guard.features.v1", "dims": 2}
    assert by_version["1.2.0"]["feature_schema"] is None
    for b in idx["bundles"]:
        assert b["min_runtime_version"] == "0.3.0"
        assert b["max_runtime_version"] == "0.9.0"
    assert (tmp_path / "site-out" / "channels" / "acme" / "text-guard.json").is_file()


def test_catalog_never_defaults_missing_channel_to_stable(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path)
    idx = _index(reg, tmp_path)
    assert idx["channels"] == {}
    assert idx["bundles"][0]["channels"] == []

    _write_channels(reg, _pointer(shadow="1.0.0", stable=None))
    idx = _index(reg, tmp_path)
    assert idx["channels"] == {"acme/text-guard": {"stable": None, "shadow": "1.0.0"}}
    assert idx["bundles"][0]["channels"] == ["shadow"]
    assert "stable" not in idx["bundles"][0]["channels"]


def test_invalid_feature_schema_rejected(tmp_path: Path) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path, manifest_overrides={"feature_schema": 7})
    res = validate_registry(reg, now=NOW)
    assert "INVALID_FEATURE_SCHEMA" in _codes(res)


@pytest.mark.parametrize(
    "cases",
    [
        [{"input": ZEROS, "expected_decision": "reject"}],
        [{"input": ZEROS, "expected_decision": "maybe"}, {"input": ONES, "expected_decision": "accept"}],
        [{"input": {}, "expected_decision": "reject"}, {"input": ONES, "expected_decision": "accept"}],
        [{"input": ZEROS, "expected_decision": "reject", "score": 1}, {"input": ONES, "expected_decision": "accept"}],
    ],
)
def test_invalid_canary_cases_rejected(tmp_path: Path, cases) -> None:
    reg, _, _ = _make_signed_fixture(tmp_path, manifest_overrides={"canary_cases": cases})
    res = validate_registry(reg, now=NOW)
    assert "INVALID_CANARY_CASES" in _codes(res)


# --- smoke canary checks (hc.bundle.v1 via hc-runtime) ---------------------------


def _zip_dir(src: Path, dest: Path) -> None:
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(src).as_posix())


def _hc_fixture(tmp_path: Path, canary_cases=None):
    from test_v02_formats import _resign

    overrides = {
        "bundle_format": "linear_classifier",
        "example_input": ZEROS,
        "expected_output": {"keys": ["logits", "decision"], "types": {"logits": "object", "decision": "string"}},
    }
    if canary_cases is not None:
        overrides["canary_cases"] = canary_cases
    reg, mpath, zpath = _make_signed_fixture(tmp_path, manifest_overrides=overrides)
    _zip_dir(HC_LINEAR, zpath)
    _resign(reg, mpath, zpath)
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest.pop("opset", None)
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    val = validate_registry(reg, now=NOW)
    assert val.ok, val.findings
    return reg, mpath, zpath


needs_runtime = pytest.mark.skipif(shutil.which("hc-runtime") is None, reason="hc-runtime not installed")


@needs_runtime
def test_canary_passing_accept_and_reject(tmp_path: Path) -> None:
    cases = [
        {"input": ZEROS, "expected_decision": "reject", "note": "reference reject row"},
        {"input": ONES, "expected_decision": "accept"},
    ]
    reg, mpath, zpath = _hc_fixture(tmp_path, cases)
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert rep.ok, rep.to_dict()


@needs_runtime
def test_canary_omitted_is_backward_compatible(tmp_path: Path) -> None:
    reg, mpath, zpath = _hc_fixture(tmp_path)
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert rep.ok, rep.to_dict()


@needs_runtime
def test_canary_degenerate_all_accept_fails(tmp_path: Path) -> None:
    # Both reference rows score accept on this bundle, but the labels expect accept and reject.
    cases = [
        {"input": ONES, "expected_decision": "accept"},
        {"input": {"features": [-1.0] * 64}, "expected_decision": "reject"},
    ]
    reg, mpath, zpath = _hc_fixture(tmp_path, cases)
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert not rep.ok
    assert rep.error_code == "CANARY_DEGENERATE", rep.to_dict()


@needs_runtime
def test_canary_inverted_labels_fail(tmp_path: Path) -> None:
    cases = [
        {"input": ZEROS, "expected_decision": "accept"},
        {"input": ONES, "expected_decision": "reject"},
    ]
    reg, mpath, zpath = _hc_fixture(tmp_path, cases)
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert not rep.ok
    assert rep.error_code == "CANARY_DECISION_MISMATCH", rep.to_dict()


@needs_runtime
def test_canary_no_gray_profile_passes_without_gray_rows(tmp_path: Path) -> None:
    # Profile without a gray band: canary rows only expect accept/reject, so gray is never required.
    cases = [
        {"input": ZEROS, "expected_decision": "reject"},
        {"input": ONES, "expected_decision": "accept"},
        {"input": {"features": [1.0, -1.0] * 32}, "expected_decision": "accept"},
    ]
    reg, mpath, zpath = _hc_fixture(tmp_path, cases)
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert rep.ok, rep.to_dict()


@needs_runtime
def test_canary_expected_gray_is_enforced_when_present(tmp_path: Path) -> None:
    cases = [
        {"input": ZEROS, "expected_decision": "gray"},
        {"input": ONES, "expected_decision": "accept"},
    ]
    reg, mpath, zpath = _hc_fixture(tmp_path, cases)
    rep = smoke_test_bundle(mpath, reg / "trust-keys.json", local_bundle_path=zpath, now=NOW)
    assert not rep.ok
    assert rep.error_code == "CANARY_DECISION_MISMATCH", rep.to_dict()
