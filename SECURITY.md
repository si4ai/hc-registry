# Security, Integrity, and Takedown Policy

## Reporting Channels

1. **Artifact bugs (accuracy, false positives/negatives, schema, retraining):**
   File on the publisher's own `issues_url` listed in the bundle manifest and catalog card.
2. **Registry security, poisoned/misleading bundles, or impersonation:**
   - **Confidential / vulnerability reports:** use GitHub Private Vulnerability Reporting on `https://github.com/si4ai/hc-registry/security/advisories/new`.
   - **Public registry escalation:** open an issue at `https://github.com/si4ai/hc-registry/issues`.
3. **DMCA, copyright, license violation, or PII-tainted training data takedown:**
   Open an issue at `https://github.com/si4ai/hc-registry/issues` labeled `takedown` (or submit via Private Vulnerability Reporting if sensitive) including:
   - Bundle ID (`<org>/<name>@<version>`) and manifest path (`bundles/<org>/<name>/<version>.json`)
   - Specific claim (copyright/DMCA, license mismatch, PII/secret leakage, or malicious payload)
   - Supporting evidence and contact information

## Response and Yank / Revocation SLA

| Severity / Lane | Triage Target | Action |
|---|---|---|
| Compromised Ed25519 signing key | Within 24 hours | Mark key `revoked: true` in `trust-keys.json` with `revoked_at` and `revocation_reason`; clients refresh keyring within `ttl_seconds` (default 3600s). |
| Poisoned / malicious bundle | Within 24 hours | Set `yanked: true` in `bundles/<org>/<name>/<version>.json` with `yanked_at` and `yanked_reason`; revoke publisher key if systemic. |
| DMCA / copyright / PII training-data takedown | Within 48 hours | Yank affected version(s) in place and remove off-git release references if controlled by `si4ai`. |
| Unresponsive publisher / dead link | Within 7 days | Flag via weekly `link-rot` workflow and yank unrecoverable entries. |

## Fail-Closed Guarantees

- No model weight binaries live in git.
- Bundles are verified fail-closed on SHA-256, Ed25519 signature, key expiry (`not_after`) and revocation (`revoked`), strict archive file allowlist (`.onnx`, `manifest.json`, `SIGNATURE`, `README.md`, `LICENSE`), and `min_runtime_version` compatibility.
- Historical manifests are never deleted; yanked entries remain auditable with `yanked: true`.
