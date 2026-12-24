# Changelog

## Unreleased — verified handoff update

- Verified latest branch baseline `feed2d3057fea970c978d2a469b3d919fc747739`: Python 3.11/3.12 tests and API smoke (`50997699521`), CPU ML/model and dataset validation (`50997699656`), and base/offline network-disabled Docker checks (`50997699512`) all passed.
- Training checkpoints and reports now use atomic replacement; regression tests cover failed writes, preservation of previous files, and temporary-file cleanup.
- Audit JSON records now use atomic replacement; regression tests cover failure preservation and temporary-file cleanup. Corrected audit JSON newline serialization.
- Updated release acceptance and development handoff evidence to the exact verified commit. Real-asset model quality, 16 GB target-GPU profiling, and deployment authentication remain separate acceptance gates.

## Unreleased — reliability and validation hardening

- Verified latest code baseline `a50e082abeff079a503934e744be8fb06770cc5c`: Python 3.11/3.12 tests/API smoke (`50994034769`), CPU ML/model and dataset validation (`50994034570`), and base/offline network-disabled Docker checks (`50994034525`) all passed.
- Hardened checkpoint loading with schema, model-config and tensor state-dictionary validation; aligned training/inference channel bounds to 8–256 in multiples of 8.

- Confirmed commit `bd10a82a980713babce44c9e9097bb3601cccfea`: Python 3.11/3.12 tests/API smoke (`50992123433`), CPU ML/model and dataset validation (`50992123381`), and base/offline network-disabled Docker checks (`50992123425`) all passed.
- Confirmed the preceding code commit `ac3365e9201d98064a4adaf033d758cce1bdf6e7` also passed all three workflows (`50992048765`, `50992048775`, `50992048728`).

- Added failure cleanup for preview artifact persistence: failed audit creation no longer leaves an unpaired preview image; API regression test covers the failure path.
- Tightened training argument validation for finite positive learning rate, valid validation fraction and supported base-channel width.
- Tightened NPZ dataset loading to require exactly the three declared arrays, rejecting unexpected payload entries.
- Verified `f9764f561c4be536fcdaa2cf71d1d2af26f654c6`: Python 3.11/3.12 tests/API smoke (`50990424004`), CPU ML plus manifest validation (`50990424294`), and base/offline network-disabled Docker build and health (`50990424051`) all passed.

## Previous batch — data validation and offline deployment verification

- Hardened paired-data CSV path handling: reject absolute paths, missing files, traversal and resolved symlink escapes outside the CSV directory.
- Hardened dataset manifests: require JSON objects with explicit authorization and non-empty source IDs; reject malformed JSONL, absolute/traversal/symlink-escaping paths and invalid NPZ tensor arrays.
- Added the manifest test suite explicitly to the optional CPU PyTorch CI workflow, fixing a test-discovery coverage gap.
- Verified commit `2485977db8efb8336556d14cfa0da0772c1077ba`: Python 3.11/3.12 tests/API smoke (`50987004650`), CPU ML plus dataset manifest tests (`50987004719`), and base plus network-disabled offline Docker build/health (`50987004802`) all passed.

## Previous engineering handoff batch

- Added `AGENTS.md` and `docs/DEVELOPMENT_HANDOFF.md` for repeatable agent onboarding and project handoff.
- Added a dry-run-first output retention utility. It only targets aged preview PNGs with a companion audit JSON and never deletes audit records.
- Added regression coverage for upload size/type validation, preview/audit pairing and cleanup of API test artifacts.
- Added a documented API smoke command and run it in the Python CI matrix.
- Verified the `3962460` engineering-candidate baseline: Python 3.11/3.12 tests and API smoke, CPU PyTorch smoke, base Docker health, and network-disabled offline CPU PyTorch container checks all passed (runs `50985362612`, `50985362613`, `50985362563`).
- Updated the agent handoff with the current commit, exact CI evidence, completed engineering gates and remaining deployment-time work.
- Model quality claims remain unchanged: representative authorized data and target-GPU acceptance are outstanding.
