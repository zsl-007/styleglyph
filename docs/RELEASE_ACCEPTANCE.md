# Release and deployment acceptance

## Release status

**Status: engineering candidate; not a production-validated neural generator.**

The repository contains a working analysis/preview API, an experimental conditional model architecture, authorized-pair preparation, group-held-out training, checkpoint inference, audit records, and offline container packaging. It does not contain pretrained weights or a checkpoint trained and accepted on representative real design assets.

The current automated checks cover Python 3.11/3.12 unit tests, CPU model/training smoke tests, the base container, and a network-disabled offline CPU container build. These checks establish software-path integrity; they do not establish perceptual quality or target-GPU performance.

## Latest verified engineering baseline

Commit `feed2d3057fea970c978d2a469b3d919fc747739` on `feature/conditional-generation` passed all required workflows on 2026-12-22:

- Tests: [run 50997699521](https://github.com/zsl-007/styleglyph/actions/runs/50997699521) — Python 3.11 and 3.12 unit tests, module compilation, and documented API smoke command succeeded.
- Optional ML: [run 50997699656](https://github.com/zsl-007/styleglyph/actions/runs/50997699656) — CPU conditional-model/training pipeline smoke and dataset manifest validation succeeded.
- Containers: [run 50997699512](https://github.com/zsl-007/styleglyph/actions/runs/50997699512) — base Docker build/health and network-disabled offline CPU PyTorch image build/health succeeded.

The verified changes since the earlier baseline include atomic checkpoint and training-report replacement, atomic audit JSON replacement with failure-path regression coverage, and a correction to audit JSON newline serialization. This is engineering-candidate evidence only; it does not replace real-asset model-quality review or target-GPU acceptance.

## Automated checks

The GitHub Actions workflows are the reproducible source of truth:

- `tests`: unit and API integration tests on supported Python versions.
- `optional-ml-smoke`: CPU PyTorch model, training, checkpoint, inference, evaluation, and API smoke path.
- `container-smoke`: base image plus a CPU wheelhouse build with Docker networking disabled, followed by container health and non-root checks.

A green workflow is necessary but not sufficient for release acceptance. Record the exact commit SHA and workflow run URLs in the release record.

## Offline deployment preparation

Prepare artifacts on a connected staging machine matching the target Linux architecture and Python 3.11 environment. Include all application wheels and the exact CPU or CUDA PyTorch wheel set. Never mix Windows wheels with Linux wheels or CPU wheels with CUDA wheels.

Example CPU wheelhouse:

```bash
mkdir -p wheelhouse
python -m pip download --only-binary=:all: -r requirements.txt -r ml-requirements.txt --dest wheelhouse
docker pull python:3.11-slim
docker build -f Dockerfile.offline -t styleglyph:offline .
```

For CUDA, select the PyTorch wheel index that matches the target NVIDIA driver/runtime using the official PyTorch installation selector, then download that wheel set into the wheelhouse. The offline Docker build needs the `python:3.11-slim` base image already present in the local Docker cache; `--network=none` prevents package-index access during the build.

Transfer the image with `docker save` / `docker load`. Transfer the trained checkpoint, licensed fonts, and authorized data separately through the approved offline process. Keep checkpoints and source datasets outside the application source tree.

## GPU deployment smoke test

On the target 16 GB NVIDIA host:

1. Install NVIDIA Container Toolkit and verify the host driver.
2. Run the image with GPU access and mount the checkpoint read-only:

```bash
docker run --rm --gpus all -p 8000:8000 \
  -e STYLEGLYPH_CHECKPOINT=/models/styleglyph.pt \
  -v ./checkpoints:/models:ro \
  -v ./static/outputs:/app/static/outputs \
  styleglyph:offline
```

3. Confirm `GET /api/health` reports `torch_available=true`, `runtime=cuda`, `checkpoint_available=true`, and `model_ready=true`.
4. Run `python -m ml.benchmark --checkpoint checkpoints/styleglyph.pt --device cuda --sizes 128 256 --batches 1 2 4 8 --iterations 5` on the actual target GPU.
5. Keep headroom for CUDA context, the application, and other processes. The benchmark reports peak allocated tensor memory, not all driver/context overhead.
6. Run a small authorized end-to-end sample and retain both the marked PNG and its JSON audit record.

A health check only establishes process/dependency readiness. It is not a quality or performance acceptance result.

## Model-quality acceptance gates

Do not mark the neural generator production-ready until all of these are complete:

- Prepare a representative paired dataset from assets for which the project operator has documented rights and permission. The manifest's `authorization=true` field is only an operator declaration, not legal verification.
- Use `source_id` consistently for crops from the same original design so source-group splitting prevents train/validation leakage.
- Maintain a separate held-out set of original designs that was not used for training or model selection.
- Train a checkpoint and preserve its training report, source manifest, and checkpoint SHA-256.
- Run `ml.evaluate` on the held-out manifest. MAE/PSNR are pixel diagnostics, not perceptual style-similarity scores.
- Visually review representative outputs for glyph structure, stroke integrity, texture, color, background contamination, and failure cases.
- Profile 128px and 256px inference on the actual 16 GB GPU, including the intended batch size and concurrent service load.
- Reject the model if visual quality or memory/latency targets are not met; do not infer quality from synthetic smoke-test loss.

## Security and intended-use constraints

- This application is a local design-preview tool, not a document-editing or authenticity system.
- Outputs must retain the visible SAMPLE PREVIEW mark and the associated audit JSON. The mark detector is heuristic and can be altered; it is not tamper-proof or a cryptographic signature.
- Do not use the tool to alter official records, financial documents, identity documents, contracts, or to create misleading representations of product claims.
- The current web app does not implement user authentication or authorization. Do not expose it directly to the public internet. Restrict it to a trusted local network or put it behind an authenticated, TLS-terminating reverse proxy.
- Generated files in the static output directory are served by the application. Protect and back up that directory according to the sensitivity of the source assets and audit records.
- Keep source images, paired datasets, model checkpoints, permission records, and wheelhouses out of public Git history.

## Acceptance record

Copy this section into the release ticket and complete it for the target environment:

- Commit SHA:
- GitHub Actions run URLs:
- Target OS / Python / Docker version:
- GPU model / driver / CUDA wheel variant:
- Checkpoint SHA-256:
- Training manifest and held-out manifest identifiers:
- Held-out evaluation report:
- Visual review result and known failure cases:
- Benchmark report (128px / 256px, batch sizes, latency, throughput, peak allocated VRAM):
- Offline image transfer and startup result:
- Security boundary / reverse-proxy configuration:
- Final decision: **not accepted / accepted for internal preview / accepted for production**
