## Bundle Submission / Update Checklist

- [ ] Artifact license is strictly `Apache-2.0` or `MIT` (SPDX).
- [ ] `issues_url` points to the publisher's own HTTPS issue tracker.
- [ ] `example_input` and `expected_output` are minimal, runnable, and verified with `tools/smoke_test_bundle.py`.
- [ ] `min_runtime_version` (optional `max_runtime_version`) and integer ONNX `opset` are declared.
- [ ] Weights are hosted off-git over HTTPS with immutable `sha256`, `size_bytes`, and valid Ed25519 `signature_ed25519` matching `key_id`.
- [ ] Zero model weight binaries (`.onnx`, `.pkl`, `.joblib`, `.zip`, etc.) are committed to git.
- [ ] No historical version JSON files were deleted (use `yanked: true`, `yanked_at`, `yanked_reason` instead).

## Training Data & Open-License Attestation (Mandatory)

- [ ] **Rights attestation (`training_data.rights_attested: true`):** I confirm the training data and derived weights may be redistributed under the declared open-source license without infringing third-party copyright or license terms.
- [ ] **PII-free attestation (`training_data.pii_free_attested: true`):** I confirm the training data summary is accurate and contains no personal data, credentials, or secrets.
- [ ] **Data license (`data_license`):** Declared accurately in the bundle manifest.
