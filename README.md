# si4ai/hc-registry

`si4ai/hc-registry` is the public, signed artifact index for `hybrid-classifier` (`hc`) bundles in the three safe zero-pickle formats: fused ONNX, SafeTensors plus JSON, and pure JSON. It stores only small per-version JSON manifests, publisher namespace ownership records, and Ed25519 trust keys in git while model weights live off-git and are verified fail-closed on download.

Bugs and requests: https://github.com/si4ai/hc-registry/issues

## Install hc-runtime

Python >=3.10. `hc-runtime` runs exported bundles without the training stack or PyTorch.

| Command | Dependencies | Use |
|---|---|---|
| `pip install hc-runtime` | none | stdlib linear scoring; verification of unsigned bundles |
| `pip install "hc-runtime[signing]"` | `cryptography>=42.0` | Signed linear bundles; Ed25519 signature verification |
| `pip install "hc-runtime[onnx]"` | `onnxruntime>=1.17`, `tokenizers>=0.15`, `numpy>=1.24` | ONNX scoring; excludes signature verification |
| `pip install "hc-runtime[all]"` | `cryptography`, `onnxruntime`, `tokenizers`, `numpy` | Signed linear and ONNX bundles |

## Quick Start

Install everything needed to run any supported signed bundle:

```bash
pip install "hc-runtime[all]"
```

Discover bundles and choose an `id` (skip yanked versions):

```bash
curl -fsSL https://si4ai.github.io/hc-registry/index.json
```

Set `artifact` to that `id`, then run this code to fetch, verify, extract, and score the bundle:

```python
artifact = "ORG/NAME@VERSION"  # copy an id from the catalog

import base64, hashlib, json, shutil, subprocess, sys, urllib.request
from datetime import datetime, timezone
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from hc_runtime._bundles.archive import safe_extract_archive

registry = "https://si4ai.github.io/hc-registry"
name, version = artifact.rsplit("@", 1)
org, model = name.split("/")

def require(ok, message):
    if not ok:
        raise SystemExit(message)

def fetch(url, limit=-1):
    require(url.startswith("https://"), "HTTPS required")
    req = urllib.request.Request(url, headers={"User-Agent": "hc-registry-client"})
    with urllib.request.urlopen(req, timeout=60) as response:
        require(response.geturl().startswith("https://"), "HTTPS required")
        return response.read(limit)

def get(path):
    return json.loads(fetch(f"{registry}/{path}"))

def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))

m = get(f"bundles/{org}/{model}/{version}.json")
require((m["org"], m["name"], m["version"]) == (org, model, version), "manifest identity mismatch")
require(not m.get("yanked", False), f"yanked: {m.get('yanked_reason')}")
publisher = get(f"publishers/{org}.json")
keys = [k for k in get("trust-keys.json")["keys"] if k["key_id"] == m["key_id"]]
require(len(keys) == 1, "unknown or duplicate key")
k = keys[0]
require(k["org"] == org and m["key_id"] in publisher["key_ids"], "key not authorized for publisher")
now = datetime.now(timezone.utc)
require(k["algorithm"] == "ed25519" and k["revoked"] is False, "unsupported or revoked key")
require(now < utc(k["not_after"]), "key expired")

data = fetch(m["download_url"], m["size_bytes"] + 1)
require(len(data) == m["size_bytes"], "size mismatch")
require(hashlib.sha256(data).hexdigest() == m["sha256"], "SHA-256 mismatch")
Ed25519PublicKey.from_public_bytes(base64.b64decode(k["public_key_b64"], validate=True)).verify(
    base64.b64decode(m["signature_ed25519"], validate=True), data)

work = Path("hc-artifact")
require(not work.exists(), "remove or rename the existing hc-artifact directory first")
work.mkdir()
try:
    archive = work / "bundle.archive"
    archive.write_bytes(data)
    safe_extract_archive(archive, work / "extracted")
    bundle = work / "extracted"
    if not (bundle / "manifest.json").is_file():
        children = list(bundle.iterdir())
        if len(children) == 1 and children[0].is_dir():
            bundle = children[0]
    keyring = work / "keyring.json"
    keyring.write_text(json.dumps({"keys": [{
        "key_id": k["key_id"], "alg": k["algorithm"], "pubkey_b64": k["public_key_b64"],
        "status": "active", "not_after": k["not_after"]}]}))
    inner_path = bundle / "manifest.json"
    inner = {}
    if inner_path.exists():
        inner = json.loads(inner_path.read_text())
    if inner.get("schema_version") == "hc.bundle.v1":
        trust = ["--keyring", str(keyring)]
        if not inner.get("signatures"):
            trust.append("--allow-unsigned")
        cli = [sys.executable, "-m", "hc_runtime.cli"]
        verified = subprocess.run([*cli, "verify", str(bundle), *trust])
        if verified.returncode != 0:
            raise SystemExit("bundle verification failed")
        scored = subprocess.run([*cli, "score", str(bundle), *trust,
                                 "--features", json.dumps(m["example_input"]), "--format", "json"])
        if scored.returncode not in (0, 1, 2):
            raise SystemExit("bundle scoring failed")
    else:
        print(f"archive verified; extracted {m['bundle_format']} to {bundle} for the matching format reader")
    print(f"bundle: {bundle}; keyring: {keyring}")
except BaseException:
    shutil.rmtree(work, ignore_errors=True)
    raise
```

Check the registry manifest's `min_runtime_version` and optional `max_runtime_version` against `hc_runtime.__version__`. `hc-runtime` scores `hc.bundle.v1` bundles of type `linear_classifier` and `onnx_classifier`. Other registry formats, including signed archives with no inner `manifest.json`, are verified as signed archives and extracted, and the script prints the extracted path; see [safe bundle formats](#safe-bundle-formats). If the inner bundle has no signature of its own, the script passes `--allow-unsigned` only after verifying the publisher's signature over the whole archive.

The registry `trust-keys.json` uses `algorithm` and `public_key_b64`; `hc-runtime --keyring` requires `alg` and `pubkey_b64`. The script writes the converted keyring to `hc-artifact/keyring.json`.

## Agent Quick Reference

### HTTP / Sparse Index Endpoints

| Path / Endpoint | Purpose |
|---|---|
| `https://si4ai.github.io/hc-registry/index.json` | Full searchable catalog JSON (`bundles[]`); each entry's `pull_command` fetches that version's manifest |
| `https://si4ai.github.io/hc-registry/trust-keys.json` | Ed25519 trust keyring (`ttl_seconds`, `not_after`, `revoked`) |
| `https://si4ai.github.io/hc-registry/bundles/<org>/<name>/<version>.json` | Sparse per-version bundle manifest |
| `https://si4ai.github.io/hc-registry/channels/<org>/<name>.json` | channel pointer (`stable`, `shadow` -> version or `null`); promotion and rollback edit only this file |
| `https://si4ai.github.io/hc-registry/publishers/<org>.json` | Namespace ownership (`authorized_github_actors`, `key_ids`, `trusted`) |
| `https://si4ai.github.io/hc-registry/llms.txt` | Machine-readable discovery pointer |

### CLI & Runtime Usage

For an extracted signed bundle (use the printed bundle path if the archive has a wrapper directory):

```bash
hc-runtime verify hc-artifact/extracted --keyring hc-artifact/keyring.json
hc-runtime parity hc-artifact/extracted --keyring hc-artifact/keyring.json
hc-runtime score hc-artifact/extracted --keyring hc-artifact/keyring.json --features '{"features": [0.1, 0.2]}'
hc-runtime score hc-artifact/extracted --keyring hc-artifact/keyring.json --input rows.jsonl --format md
hc-runtime gate --bundle hc-artifact/extracted --keyring hc-artifact/keyring.json --input rows.jsonl
hc-runtime serve hc-artifact/extracted --keyring hc-artifact/keyring.json --host 127.0.0.1 --port 8765
```

Replace the sample features with the vector length and values expected by the bundle (see the registry manifest's `example_input`). `--input` takes JSONL (one object per line) or `-` for stdin. `score` and `gate` support `--format json` (default), `md`, or `jsonl`, plus `--profile` (default `balanced`) and `--label`. Select `--runtime blas_linear`, `onnxruntime-cpu`, or `onnxruntime-gpu`; by default ONNX bundles require ONNX Runtime. `--runtime onnxruntime-gpu` also requires `--require-provider gpu`.

Exit codes:

| Command | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| `verify`, `parity` | verified / within tolerance | verification / parity failed, including missing bundle path | unreadable keyring or usage error | | |
| `score`, `gate` | accept | reject | gray | verification or trust error | runtime, input, or usage error |

Python runtime:

```python
from hc_runtime._bundles.signing import TrustKeyring
from hc_runtime._bundles.transposition import BundleScorer

keyring = TrustKeyring.from_file("hc-artifact/keyring.json")
scorer = BundleScorer.open("hc-artifact/extracted", keyring)
decision = scorer.score({"features": [0.1, 0.2]}, operating_profile="balanced")
print(decision.to_dict())
```

More: [hc-runtime documentation](https://github.com/si4ai/hybrid-classifier/blob/main/runtime_pkg/README.md), [hc-runtime on PyPI](https://pypi.org/project/hc-runtime/), [hybrid-classifier](https://github.com/si4ai/hybrid-classifier), [bundle schema](schemas/bundle.schema.json), [channel schema](schemas/channel.schema.json), [publisher schema](schemas/publisher.schema.json), [trust-keys schema](schemas/trust-keys.schema.json), [Security policy](SECURITY.md).

Registry repo tooling (local or CI):

```bash
python3 tools/validate_registry.py --root . --format md|json
python3 tools/smoke_test_bundle.py bundles/<org>/<name>/<version>.json --trust-keys trust-keys.json --format json
python3 tools/check_links.py --root . --format json
python3 tools/build_catalog.py --root . --output site --format md
```

### Channels (`channels/<org>/<name>.json`)

Published version manifests stay immutable (only `yanked`, `yanked_at`, `yanked_reason` may change). Promotion and rollback move channel pointers instead:

```json
{
  "schema_version": "1.0",
  "org": "si4ai",
  "name": "example-classifier",
  "updated_at": "2027-01-02T00:00:00Z",
  "channels": {"stable": "1.0.0", "shadow": "1.1.0"}
}
```

- `channels.stable` / `channels.shadow`: version string or `null`; each key is optional. A non-null value must name an existing, non-yanked `bundles/<org>/<name>/<version>.json`.
- `org` and `name` must match the path. Unknown keys are rejected (`schemas/channel.schema.json`).
- Channel pointer edits follow the namespace rules of `bundles/<org>/`: the PR actor must be authorized in `publishers/<org>.json`.
- Validator errors: `INVALID_CHANNEL_PATH`, `INVALID_CHANNEL_POINTER`, `CHANNEL_PATH_MISMATCH`, `CHANNEL_TARGET_MISSING`, `CHANNEL_TARGET_YANKED`.

`index.json` resolution fields (one HTTP request):

- Top-level `channels`: `{"<org>/<name>": {"stable": <version|null>, "shadow": <version|null>}}` for each pointer file.
- Per bundle: `channels` (list of channels pointing to this version: `["stable"]`, `["shadow"]`, both, or `[]`), `feature_schema` (`null` when absent), `min_runtime_version`, `max_runtime_version` (`null` when absent), `yanked`.

Consumer resolution rules:

1. A version is `stable` only when the pointer's `channels.stable` names it. A missing pointer file, a missing key, or `null` never defaults to `stable`; such versions are unpromoted (treat as `shadow` at most).
2. `stable` consumers pull only the non-yanked version named by `channels.stable`. They never pull a `shadow` or unpromoted version.
3. `shadow` consumers pull the non-yanked version named by `channels.shadow`; if `shadow` is unset, they may fall back to `channels.stable`.
4. Within the chosen channel, also require a matching major version and `feature_schema`, and `min_runtime_version <= hc-runtime version <= max_runtime_version` (when set). Verify SHA-256 and the Ed25519 signature fail-closed before use.
5. Exact pins (`<org>/<name>@<version>`) are an optional override for reproducible CI and evals. Rollback: point the channel at the previous good version, or yank the bad version and move the pointer.

### Canary checks

`canary_cases` holds independent labeled reference rows (not rows generated by the candidate model, unlike `parity_fixtures.jsonl`). For `hc.bundle.v1` bundles scored with `hc-runtime`, `tools/smoke_test_bundle.py` scores every canary input on the verified bundle and fails when:

- every row yields the same decision while the rows expect both `accept` and `reject` (`CANARY_DEGENERATE`: all-accept, all-reject, or inverted exports), or
- any row's decision differs from its `expected_decision` (`CANARY_DECISION_MISMATCH`). `gray` is checked only for rows that expect `gray`, so profiles without a gray band pass with `accept`/`reject` rows only.

Manifests without `canary_cases` smoke-test as before. Full quality gates (held-out evals, recall floors) stay with the publisher before publishing.

### Required Bundle Manifest Schema (`bundles/<org>/<name>/<version>.json`)

| Field | Requirement |
|---|---|
| `schema_version` | `"1.0"` |
| `org`, `name`, `version` | Must match file path `bundles/<org>/<name>/<version>.json` |
| `license` | Strictly `"Apache-2.0"` or `"MIT"` |
| `issues_url` | Required HTTPS URL to publisher's own issue tracker |
| `bundle_format` | ONNX: `"onnx_classifier"` (`hc.bundle.v1` `manifest.json` `artifact_type`), `"onnx_fused"`, legacy `"hc-onnx-v1"` / `"hc-bundle-v1"`. SafeTensors + JSON: `"safetensors_json"`. Pure JSON: `"linear_classifier"` (`hc.bundle.v1` `artifact_type`), `"json_linear"`, `"json_tree"`. Pickle/joblib/PyTorch rejected (`INVALID_BUNDLE_FORMAT`). |
| `model_backend`, `cycle_id`, `operating_profile` | Non-empty strings |
| `target_perf_range` | `{"metric": str, "min": num, "max": num, "p95_latency_ms"?: num}` |
| `min_runtime_version`, `max_runtime_version?`, `opset` | SemVer/PEP 440 range; integer ONNX opset (`7..25`) required for ONNX formats, omitted for SafeTensors and pure-JSON formats |
| `download_url`, `sha256`, `size_bytes` | HTTPS off-git archive URL, 64-char hex SHA-256, exact byte length |
| `signature_ed25519`, `key_id` | Base64 64-byte Ed25519 signature over archive bytes + registered key ID |
| `feature_schema?` | Optional consumer feature contract: non-empty string or object. Exposed in `index.json`; a feature-contract change bumps the bundle major version |
| `canary_cases?` | Optional array of >=2 independent labeled reference rows: `{"input": <object shaped like example_input>, "expected_decision": "accept"\|"reject"\|"gray", "note"?: str}`. See [canary checks](#canary-checks) |
| `example_input`, `expected_output` | Runnable ONNX smoke-test input dict + `{"keys": [...], "types"?: {...}, "shapes"?: {...}}` |
| `training_data`, `data_license` | `{"summary": str(>=10), "pii_free_attested": true, "rights_attested": true}` + SPDX data license (`CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `ODC-By-1.0`, `ODbL-1.0`, `PDDL-1.0`, `CDLA-Permissive-1.0`, `CDLA-Permissive-2.0`, `Apache-2.0`, `MIT`, `BSD-3-Clause`) |
| `yanked`, `yanked_at`, `yanked_reason` | Optional yank-in-place fields; the only fields a PR may change on an already-published version (historical files must never be deleted) |


### safe bundle formats

| registry `bundle_format` | `hc.bundle.v1` source | archive contents | smoke runner |
|---|---|---|---|
| `onnx_classifier`, `onnx_fused`, `hc-onnx-v1`, `hc-bundle-v1` | `artifact_type: onnx_classifier` (`hc export --format onnx`) | `model.onnx` (+ `head_linear.json`, `calibration.json`, `parity_fixtures.jsonl`, `manifest.json`) | `hc-runtime verify` + `hc-runtime score --runtime onnxruntime-cpu` for `hc.bundle.v1`; ONNX Runtime for legacy registry archives |
| `safetensors_json` | SafeTensors weights + JSON metadata | `model.safetensors` (F32/F64 tensors `weights`, `biases`) + `model.json` (`labels`, `dims`) | safe SafeTensors reader (no pickle) |
| `linear_classifier`, `json_linear` | `artifact_type: linear_classifier` (`hc export --format linear`) | `head_linear.json` (`linear_logistic` or `prototype`) | `hc-runtime` for `hc.bundle.v1`; stdlib linear scorer otherwise |
| `json_tree` | pure-JSON tree | `model.json` or `tree.json` with `nodes[]` (`feature`, `threshold`, `left`, `right`, or `leaf`) | stdlib tree walker |

`hc.bundle.v1` smoke input: `example_input` is `{"features": [..floats..]}`; output keys include `logits`, `calibrated_scores`, `decision`, `runtime_used`.

### Fail-Closed Exit & Error Conditions

Every verifier (`validate_registry.py`, `smoke_test_bundle.py`, `check_links.py`) exits `0` on pass and `1` on failure (usage error `2`). Rejects immediately on:

- `DISALLOWED_LICENSE` (anything other than `Apache-2.0` or `MIT`)
- `MISSING_OR_INVALID_ISSUES_URL`
- `UNAUTHORIZED_NAMESPACE` / `UNAUTHORIZED_NAMESPACE_ACTOR` / `UNAUTHORIZED_KEY_ID`
- `REVOKED_KEY` / `EXPIRED_KEY` / `INVALID_SIGNATURE`
- `SHA256_MISMATCH` / `SIZE_MISMATCH`
- `RUNTIME_VERSION_TOO_OLD` / `RUNTIME_VERSION_TOO_NEW`
- `DISALLOWED_BUNDLE_FILE` / `PATH_TRAVERSAL` / `DISALLOWED_SYMLINK` (archive allowlist by format: ONNX `.onnx` plus `hc.bundle.v1` sidecars `.json`/`.jsonl`; SafeTensors `.safetensors` + `.json`; pure JSON `.json`/`.jsonl`; always `manifest.json`, `SIGNATURE`, `README.md`, `LICENSE`. hard-banned: `.pkl`, `.pickle`, `.joblib`, `.pt`, `.pth`, `.py`, `.so`, `.dll`, `.dylib`, and `..`)
- `MISSING_OUTPUT_KEY` / `OUTPUT_TYPE_MISMATCH` / `OUTPUT_SHAPE_MISMATCH`
- `HISTORICAL_BUNDLE_DELETED` / `IMMUTABLE_BUNDLE_MODIFIED` / `DISALLOWED_WEIGHT_IN_GIT`
- `INVALID_PUBLIC_KEY` (unparseable, non-canonical, identity, all-zero, or small-order Ed25519 key)
- `UNAUTHORIZED_PUBLISHER_EDIT` / `UNAUTHORIZED_KEYRING_ACTOR` (publisher or keyring edits; review tier `maintainer_required`)
- `DISALLOWED_DATA_LICENSE`
- `OPSET_MISMATCH` (smoke: model `opset_import` differs from manifest `opset`)
- `CHANNEL_TARGET_MISSING` / `CHANNEL_TARGET_YANKED` / `CHANNEL_PATH_MISMATCH` / `INVALID_CHANNEL_POINTER` / `INVALID_CHANNEL_PATH`
- `INVALID_FEATURE_SCHEMA` / `INVALID_CANARY_CASES`
- `CANARY_DEGENERATE` / `CANARY_DECISION_MISMATCH` / `CANARY_DECISION_MISSING` (smoke)

### PR Workflows

1. **Onboard a new publisher namespace:** open a PR adding `publishers/<org>.json` (with `trusted: false`; `trusted: true` on a new publisher from a non-maintainer is rejected as `UNAUTHORIZED_TRUSTED_PUBLISHER`, `authorized_github_actors`, `key_ids`, `contact_url`) and the corresponding Ed25519 public key entry in `trust-keys.json`. Maintainers verify ownership and merge.
2. **Submit or release a new bundle version:**
   - Upload signed archive (`.zip` or `.tar.gz`) to off-git HTTPS release storage (GitHub Releases, S3, etc.).
   - Add `bundles/<org>/<name>/<version>.json` with all required fields and complete `.github/PULL_REQUEST_TEMPLATE.md`.
   - Run locally: `python3 tools/validate_registry.py --root .` and `python3 tools/smoke_test_bundle.py bundles/<org>/<name>/<version>.json --local-bundle <archive>`.
   - Open PR. `registry-gate.yml` verifies schema, namespace ownership, `rco suspects --diff BASE HEAD --strict` / shared `check_hidden_code.py --strict`, and smoke-tests the bundle: bundles with `schema_version` `hc.bundle.v1` are verified and scored with `hc-runtime`; SafeTensors and pure-JSON bundles are scored by the registry safe readers. Verified publishers (`trusted: true`) fast-track; first-time publishers require maintainer review.
3. **Promote or roll back a channel:** open a PR editing `channels/<org>/<name>.json` (`stable` / `shadow` -> version or `null`). Do not edit published version manifests to promote.
4. **Yank a broken version:** open a PR editing `bundles/<org>/<name>/<version>.json` in place to set `"yanked": true`, `"yanked_at"`, and `"yanked_reason"`. Never delete historical version files.
5. **File issues:**
   - Artifact accuracy/schema/retraining bugs -> bundle's `issues_url`.
   - Registry escalation, poisoning, impersonation, or DMCA/PII takedown -> `https://github.com/si4ai/hc-registry/issues` or `SECURITY.md`.
