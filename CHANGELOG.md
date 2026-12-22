# Changelog

## Unreleased — engineering handoff and operational hardening

- Added `AGENTS.md` and `docs/DEVELOPMENT_HANDOFF.md` for repeatable agent onboarding and project handoff.
- Added a dry-run-first output retention utility. It only targets aged preview PNGs with a companion audit JSON and never deletes audit records.
- Added regression coverage for retention eligibility and safety behavior.
- Model quality claims remain unchanged: representative authorized data and target-GPU acceptance are outstanding.
