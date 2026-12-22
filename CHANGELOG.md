# Changelog

## Unreleased — engineering handoff and operational hardening

- Added `AGENTS.md` and `docs/DEVELOPMENT_HANDOFF.md` for repeatable agent onboarding and project handoff.
- Added a dry-run-first output retention utility. It only targets aged preview PNGs with a companion audit JSON and never deletes audit records.
- Added regression coverage for upload size/type validation, preview/audit pairing and cleanup of API test artifacts.
- Added a documented API smoke command and run it in the Python CI matrix.
- Verified the `3962460` engineering-candidate baseline: Python 3.11/3.12 tests and API smoke, CPU PyTorch smoke, base Docker health, and network-disabled offline CPU PyTorch container checks all passed (runs `50985362612`, `50985362613`, `50985362563`).
- Updated the agent handoff with the current commit, exact CI evidence, completed engineering gates and remaining deployment-time work.
- Model quality claims remain unchanged: representative authorized data and target-GPU acceptance are outstanding.
