# si4ai/hc-registry

`si4ai/hc-registry` is the public, signed artifact index for `hybrid-classifier` (`hc`) ONNX bundles. It stores only small per-version JSON manifests, publisher namespace ownership records, and Ed25519 trust keys in git while model weights live off-git and are verified fail-closed on download.

Bugs and requests: https://github.com/si4ai/hc-registry/issues

---

## Agent Quick Reference

### HTTP / Sparse Index Endpoints

| Path / Endpoint | Purpose |
|---|---|
| `https://si4ai.github.io/hc-registry/index.json` | Full searchable catalog JSON (`hc registry search`) |
| `https://si4ai.github.io/hc-registry/trust-keys.json` | Ed25519 trust keyring (`ttl_seconds`, `not_after`, `revoked`) |
| `https://si4ai.github.io/hc-registry/bundles/<org>/<name>/<version>.json` | Sparse per-version bundle manifest |
| `https://si4ai.github.io/hc-registry/publishers/<org>.json` | Namespace ownership (`authorized_github_actors`, `key_ids`, `trusted`) |
| `https://si4ai.github.io/hc-registry/llms.txt` | Machine-readable discovery pointer |

### CLI & Runtime Usage

```bash
# Discover bundles (Markdown for agents, JSON for scripts)
hc registry search --format md
hc registry search --format json

# Pull, verify (SHA-256 + Ed25519 + keyring TTL + runtime compat + file allowlist), and run
hc pull <org>/<name>@<version>
hc bundle verify <bundle-path>
hc infer <org>/<name>@<version> --input '{"text": "example"}'
```

Python runtime one-liner:

```python
import hc_runtime
clf = hc_runtime.load("<org>/<name>@<version>")
```

Registry repo tooling (local or CI):

```bash
python3 tools/validate_registry.py --root . --format md|json
python3 tools/smoke_test_bundle.py bundles/<org>/<name>/<version>.json --trust-keys trust-keys.json --format json
python3 tools/check_links.py --root . --format json
python3 tools/build_catalog.py --root . --output site --format md
```

### Required Bundle Manifest Schema (`bundles/<org>/<name>/<version>.json`)

| Field | Requirement |
|---|---|
| `schema_version` | `"1.0"` |
| `org`, `name`, `version` | Must match file path `bundles/<org>/<name>/<version>.json` |
| `license` | Strictly `"Apache-2.0"` or `"MIT"` |
| `issues_url` | Required HTTPS URL to publisher's own issue tracker |
| `bundle_format` | `"hc-onnx-v1"` or `"hc-bundle-v1"` |
| `model_backend`, `cycle_id`, `operating_profile` | Non-empty strings |
| `target_perf_range` | `{"metric": str, "min": num, "max": num, "p95_latency_ms"?: num}` |
| `min_runtime_version`, `max_runtime_version?`, `opset` | SemVer/PEP 440 range + integer ONNX opset (`7..25`) |
| `download_url`, `sha256`, `size_bytes` | HTTPS off-git archive URL, 64-char hex SHA-256, exact byte length |
| `signature_ed25519`, `key_id` | Base64 64-byte Ed25519 signature over archive bytes + registered key ID |
| `example_input`, `expected_output` | Runnable ONNX smoke-test input dict + `{"keys": [...], "types"?: {...}, "shapes"?: {...}}` |
| `training_data`, `data_license` | `{"summary": str(>=10), "pii_free_attested": true, "rights_attested": true}` + SPDX data license (`CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `ODC-By-1.0`, `ODbL-1.0`, `PDDL-1.0`, `CDLA-Permissive-1.0`, `CDLA-Permissive-2.0`, `Apache-2.0`, `MIT`, `BSD-3-Clause`) |
| `yanked`, `yanked_at`, `yanked_reason` | Optional yank-in-place fields; the only fields a PR may change on an already-published version (historical files must never be deleted) |

### Fail-Closed Exit & Error Conditions

Every verifier (`validate_registry.py`, `smoke_test_bundle.py`, `check_links.py`) exits `0` on pass and `1` on failure (usage error `2`). Rejects immediately on:

- `DISALLOWED_LICENSE` (anything other than `Apache-2.0` or `MIT`)
- `MISSING_OR_INVALID_ISSUES_URL`
- `UNAUTHORIZED_NAMESPACE` / `UNAUTHORIZED_NAMESPACE_ACTOR` / `UNAUTHORIZED_KEY_ID`
- `REVOKED_KEY` / `EXPIRED_KEY` / `INVALID_SIGNATURE`
- `SHA256_MISMATCH` / `SIZE_MISMATCH`
- `RUNTIME_VERSION_TOO_OLD` / `RUNTIME_VERSION_TOO_NEW`
- `DISALLOWED_BUNDLE_FILE` / `PATH_TRAVERSAL` / `DISALLOWED_SYMLINK` (archive allowlist: `.onnx`, `manifest.json`, `SIGNATURE`, `README.md`, `LICENSE` only; zero `.py`, `.pkl`, `.joblib`, `.so`, or `..`)
- `MISSING_OUTPUT_KEY` / `OUTPUT_TYPE_MISMATCH` / `OUTPUT_SHAPE_MISMATCH`
- `HISTORICAL_BUNDLE_DELETED` / `IMMUTABLE_BUNDLE_MODIFIED` / `DISALLOWED_WEIGHT_IN_GIT`
- `INVALID_PUBLIC_KEY` (unparseable, non-canonical, identity, all-zero, or small-order Ed25519 key)
- `UNAUTHORIZED_PUBLISHER_EDIT` / `UNAUTHORIZED_KEYRING_ACTOR` (publisher or keyring edits; review tier `maintainer_required`)
- `DISALLOWED_DATA_LICENSE`
- `OPSET_MISMATCH` (smoke: model `opset_import` differs from manifest `opset`)

### PR Workflows

1. **Onboard a new publisher namespace:** open a PR adding `publishers/<org>.json` (with `trusted: false`, `authorized_github_actors`, `key_ids`, `contact_url`) and the corresponding Ed25519 public key entry in `trust-keys.json`. Maintainers verify ownership and merge.
2. **Submit or release a new bundle version:**
   - Upload signed archive (`.zip` or `.tar.gz`) to off-git HTTPS release storage (GitHub Releases, S3, etc.).
   - Add `bundles/<org>/<name>/<version>.json` with all required fields and complete `.github/PULL_REQUEST_TEMPLATE.md`.
   - Run locally: `python3 tools/validate_registry.py --root .` and `python3 tools/smoke_test_bundle.py bundles/<org>/<name>/<version>.json --local-bundle <archive>`.
   - Open PR. `registry-gate.yml` verifies schema, namespace ownership, `rco suspects --diff BASE HEAD --strict` / shared `check_hidden_code.py --strict`, and executes live ONNX smoke test. Verified publishers (`trusted: true`) fast-track; first-time publishers require maintainer review.
3. **Yank a broken version:** open a PR editing `bundles/<org>/<name>/<version>.json` in place to set `"yanked": true`, `"yanked_at"`, and `"yanked_reason"`. Never delete historical version files.
4. **File issues:**
   - Artifact accuracy/schema/retraining bugs -> bundle's `issues_url`.
   - Registry escalation, poisoning, impersonation, or DMCA/PII takedown -> `https://github.com/si4ai/hc-registry/issues` or `SECURITY.md`.
