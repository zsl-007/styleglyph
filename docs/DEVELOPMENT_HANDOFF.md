# Development handoff

Last fully verified code baseline: `feed2d3057fea970c978d2a469b3d919fc747739` on `feature/conditional-generation` (2026-12-22). All three workflows for this exact commit completed successfully.
This file is a handoff snapshot. Update the verified commit, CI evidence, and backlog after each meaningful batch; do not treat old run IDs as evidence for newer commits.

## 1. Product scope and current truth

StyleGlyph is an experimental tool for analyzing authorized design assets and creating clearly marked design previews. It has a traditional image-analysis/preview path and an optional reference-conditioned neural experiment.

The repository does **not** contain pretrained weights or a checkpoint trained and accepted on representative real design assets. Synthetic CPU smoke tests prove that the software pipeline executes; they do not prove style-transfer quality. The output is a standalone marked sample crop, not an in-place, pixel-perfect reconstruction.

Keep the visible SAMPLE PREVIEW mark and corresponding JSON audit record. This project must not be extended to covertly alter official records, invoices, identity documents, contracts, financial documents, or misleading product claims. The mark detector is heuristic, and audit hashes are not cryptographic authorship or authenticity proofs.

## 2. Verified baseline

At commit `feed2d3057fea970c978d2a469b3d919fc747739`:

- GitHub Actions `tests` run `50997699521`: completed, success (Python 3.11 and 3.12; module compilation, full unittest suite and documented API smoke command).
- `optional-ml-smoke` run `50997699656`: completed, success (CPU PyTorch conditional model/training pipeline smoke and explicit dataset manifest validation suite).
- `container-smoke` run `50997699512`: completed, success (base Docker build/health and network-disabled offline CPU PyTorch image build/health; both jobs succeeded).
- Training checkpoints and JSON reports are written through same-directory temporary files and atomically replaced; failure-path tests verify previous artifacts remain intact and temporary files are cleaned.
- Audit JSON records are atomically replaced; failure-path regression coverage verifies the previous record remains intact and temporary files are cleaned.
- Audit JSON newline serialization was corrected and the complete workflow set above passed on this exact commit.
- Checkpoint loading validates the `styleglyph.checkpoint.v1` schema, model configuration and tensor-only state dictionary; training and inference both enforce `base_channels` 8–256 in multiples of 8.
- API validation covers upload type/size, generation parameter validation, missing checkpoint behavior, marked output/audit pairing and cleanup of its own test artifacts.
- Preview image and audit creation now use a shared failure-cleanup helper: if audit creation fails, the just-written preview and partial audit are removed. Regression coverage is in `tests/test_api.py`.
- `ml/prepare_pairs.py` restricts CSV image paths to existing files beneath the CSV directory, rejecting absolute paths, traversal and resolved symlink escapes.
- `ml/dataset.py` validates JSONL object/schema, explicit authorization, non-empty `source_id`, relative in-root sample paths and NPZ tensor keys/shapes/ranges; symlink escapes and malformed records are rejected.
- The dataset manifest tests were previously not part of either default test execution (without torch) or the optional ML workflow. Commit `2485977` added an explicit unittest invocation to `.github/workflows/ml-smoke.yml`, closing that CI coverage gap.
- Output retention is dry-run by default, only removes aged preview PNGs with a companion audit JSON, and never deletes audit JSON.

The preceding code commits `756df9704dd6cc8301097726bf25bf62ee72c1cb` and `ac3365e9201d98064a4adaf033d758cce1bdf6e7` also passed their respective checks; the current baseline above is the authoritative evidence for this handoff.

These results satisfy the repository's **engineering-candidate** software/CI gate. They are not target GPU or real-design quality acceptance.

## 3. Repository map

- `app.py`: FastAPI app, web UI and HTTP endpoints.
- `core/provenance.py`: visible sample marking and JSON audit record creation/validation.
- `processing/style_features.py`: handcrafted color/edge/stroke proxy features.
- `processing/glyph_structure.py`: connected components, contours and geometry summaries.
- `processing/layout_adapter.py`: local-font text-fit measurement.
- `processing/evaluation.py`: heuristic image diagnostics; not perceptual model scoring.
- `ml/model.py`: experimental style-reference + glyph-mask conditional network.
- `ml/synthetic_data.py`: local-font synthetic paired sample generation.
- `ml/prepare_pairs.py`: conversion of operator-authorized aligned image pairs into training format; CSV paths are relative, existing and confined to the CSV root.
- `ml/dataset.py`: strict JSONL authorization/provenance/path validation and NPZ tensor loading.
- `ml/train.py`: source-group train/validation split and checkpoint training.
- `ml/inference.py`: local checkpoint inference.
- `ml/evaluate.py`: independent held-out evaluation with provenance/leakage checks.
- `ml/benchmark.py`: latency/throughput and CUDA peak allocated-memory benchmark.
- `scripts/cleanup_outputs.py`: dry-run-first retention cleanup; audit JSON is retained.
- `scripts/smoke_api.py`: reproducible API integration smoke entry point.
- `tests/`: API, provenance, processing, data and model regression tests.
- `.github/workflows/tests.yml`: Python test matrix.
- `.github/workflows/ml-smoke.yml`: optional CPU PyTorch smoke workflow.
- `.github/workflows/container-smoke.yml`: base and offline container checks.

## 4. Local development and verification

Base environment (Python 3.11 recommended; CI also checks 3.12):

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m scripts.smoke_api
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Optional ML environment:

```bash
python -m pip install -r ml-requirements.txt
python -m unittest tests.test_ml_model tests.test_ml_pipeline tests.test_dataset tests.test_prepare_pairs tests.test_synthetic_data -v
```

Output retention is operator-run and defaults to dry-run:

```bash
python -m scripts.cleanup_outputs --output-dir static/outputs --retention-days 30
python -m scripts.cleanup_outputs --output-dir static/outputs --retention-days 30 --apply
```

Do not commit generated `data/`, `checkpoints/`, `wheelhouse/`, uploads, or output artifacts.

## 5. Runtime configuration and deployment facts

- `FONT_PATH`: optional local font path used by the Pillow preview path.
- `STYLEGLYPH_CHECKPOINT`: optional local neural checkpoint path. Neural generation is unavailable until a valid checkpoint and PyTorch runtime are installed.
- `/api/health`: reports service/runtime and checkpoint readiness; health does not certify visual quality.
- The base Docker image does not bundle PyTorch, CUDA, model weights, user datasets or arbitrary local fonts.
- `Dockerfile.offline` requires a wheelhouse compatible with the target Linux/Python and CPU-or-CUDA variant, plus the base `python:3.11-slim` image already present in the local Docker cache.
- Keep checkpoints and source datasets outside the source tree. The web app has no built-in authentication; use only on a trusted local network or behind an authenticated TLS reverse proxy.

See `README.md`, `ml/README.md`, `docs/API_SMOKE.md`, `docs/OUTPUT_RETENTION.md`, and `docs/RELEASE_ACCEPTANCE.md` for full commands and deployment details.

## 6. Prioritized backlog

### P0 — engineering candidate status and remaining deployment work

Completed and CI-verified at the baseline above:
1. Python 3.11/3.12 full test matrix and documented API smoke command.
2. Upload type/size checks, API parameter validation, marked output/audit pairing and test-artifact cleanup.
3. CPU PyTorch model/training/inference smoke path.
4. Base Docker build/health plus network-disabled offline CPU PyTorch image build/health.
5. Dry-run-first preview retention utility and current operator/agent/release documentation.
6. Dataset manifest tests are explicitly run in CPU ML CI; dataset and paired-CSV paths are confined to their declared roots.
7. API artifact persistence cleans up preview files if audit creation fails. Checkpoint loading validates payload schema, model configuration (8–256 channels, divisible by 8), and tensor-only state dictionaries before model construction.

Still required at deployment time:
1. Run the API smoke suite on the actual operator workstation with the intended licensed font and environment.
2. Choose, schedule and monitor the output retention policy; the utility is intentionally not scheduled automatically.
3. Configure authentication/authorization at the deployment boundary before any network access beyond a trusted local machine.
4. Verify backup, disk capacity and permissions for outputs/audit records and externally mounted model checkpoints.

### P1 — needs owner-provided authorized assets

1. Prepare representative aligned style-reference, glyph-mask and target-image triples with documented rights/permission.
2. Ensure crops from the same source design share one `source_id`.
3. Hold out entire original designs before training/model selection; preserve manifests and hashes.
4. Train and evaluate using `ml/train.py` and `ml/evaluate.py`; inspect actual output grids for glyph integrity, texture, color, background contamination and failure cases.
5. Treat MAE/PSNR as pixel diagnostics only. Add a separately justified perceptual/structure evaluation protocol before making quality claims.

### P2 — needs target 16 GB NVIDIA hardware

1. Install the matching NVIDIA driver/runtime and PyTorch wheel.
2. Run the documented 128/256px benchmark at batch sizes 1/2/4/8 and record latency, throughput and peak allocated VRAM.
3. Test the actual offline image transfer/startup and GPU container runtime.
4. Evaluate concurrency and leave headroom for CUDA context and service overhead.
5. Complete the release acceptance record in `docs/RELEASE_ACCEPTANCE.md`.

## 7. Definition of done

### Engineering candidate

- Unit/API tests pass.
- Optional CPU ML smoke passes.
- Base and offline container checks pass.
- Install/run instructions are reproducible and docs match behavior.
- Visible sample marking and audit record are retained.
- Security, limitations and known gaps are explicit.

### Internal preview acceptance

All engineering-candidate criteria, plus:
- Representative authorized real design dataset and independent held-out source designs.
- Trained checkpoint, provenance records and reproducible evaluation report.
- Human visual review of representative successes and failures.
- No unresolved critical data-loss, path traversal, upload or audit-pairing defects.

### Production acceptance

All internal-preview criteria, plus:
- Actual target 16 GB GPU benchmark and deployment smoke test.
- Operational authentication/authorization, retention, backup and access controls appropriate to deployment.
- Documented quality/performance thresholds met on held-out real assets.
- Completed and approved release acceptance record.

Never label the repository production-ready solely because CI is green.

## 8. Handoff report template

For each development batch, report:

- Base commit and resulting commit:
- Files/modules changed:
- Behavior added/fixed:
- Tests run and exact results:
- CI run IDs and conclusions:
- Docs updated:
- Remaining blockers (separate code blockers from owner data/hardware requirements):
