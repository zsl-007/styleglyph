# Agent instructions

Before changing code, read:

1. `README.md` — user-facing capabilities, deployment and safety limits.
2. `docs/DEVELOPMENT_HANDOFF.md` — architecture, verified baseline, workflow and prioritized backlog.
3. `docs/RELEASE_ACCEPTANCE.md` — release gates and deployment acceptance.
4. `ml/README.md` before touching the model/data pipeline.

## Non-negotiable project constraints

- The project is for authorized design assets and clearly marked, non-official design previews.
- Preserve the visible SAMPLE PREVIEW mark and its audit JSON. Do not add a path to suppress, remove, bypass or conceal them.
- Do not build or optimize workflows for covertly altering invoices, identity documents, contracts, financial records, official records, or misleading product claims.
- Do not describe the current model as trained, production-ready, perceptually validated, or capable of seamless in-place reconstruction.
- Never commit user source images, paired datasets, permission records, checkpoints, credentials, or wheelhouses.
- The authorization field in a manifest is an operator declaration, not legal verification. SHA-256 audit metadata is integrity bookkeeping, not proof of authorship or authenticity.
- The web app has no built-in authentication. Do not recommend exposing it directly to the public internet.

## Working rules

- Start by reading the current branch HEAD and the exact files to be changed. Do not assume previous summaries are current.
- Work on `feature/conditional-generation` unless the project owner explicitly changes the target.
- Keep commits small and descriptive. Never rewrite shared history. Use expected-head checks when updating refs.
- Add or update tests with behavior changes. Run the focused tests, then the full suite when practical.
- Preserve Python 3.11/3.12 compatibility and the CPU-only development path. PyTorch remains optional for the base app.
- Keep docs in sync with actual behavior, commands, environment variables, and test evidence. Distinguish verified facts from pending acceptance.
- Do not claim a CI run passed until its completed conclusion is checked for the exact commit.
- Avoid asking the owner to manually validate every intermediate iteration. Batch independent engineering tasks and provide one concise evidence-based handoff.
- If work requires unavailable authorized data or target GPU hardware, complete all independent engineering work first, then state the precise external acceptance still needed.
