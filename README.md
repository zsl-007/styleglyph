# StyleGlyph

StyleGlyph is an experimental tool for analyzing authorized design assets and creating clearly marked design previews.

## Current capabilities

- `POST /api/analyze`: foreground/background estimation, grayscale histogram, edge-transition proxy and stroke-width statistics.
- `POST /api/structure`: connected components, contour summary, bounding box, aspect ratios and projections.
- `POST /api/layout`: measures text fit using a configured local font.
- `POST /api/edit`: creates a design preview with a visible SAMPLE PREVIEW mark and SHA-256 audit JSON record. Diagnostics are pixel-level heuristics, not perceptual scores.
- Optional `ml/` package: experimental reference-conditioned neural generator, synthetic paired-data generator, authorized manifest loader, training CLI and offline checkpoint inference loader. No pretrained weights are included. The web UI exposes a separate experimental generation control; when a region is selected it sends that crop as the style reference to `POST /api/generate`, otherwise it uses the full image. The endpoint always stamps/audits the standalone sample output.

## Run locally

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload

Open http://127.0.0.1:8000. Set `FONT_PATH` to a local font file if needed. CPU operation is supported.

## Experimental model

See [ml/README.md](ml/README.md). Generate synthetic training data from local licensed fonts with `python -m ml.synthetic_data --font <font-file> --count 512`, or prepare aligned authorized real pairs with `python -m ml.prepare_pairs --csv <pairs.csv> --output data/paired`. Install PyTorch using `ml-requirements.txt`, then train and load local checkpoints offline.

This is an experimental architecture and training pipeline, not a trained product model. Generate data, train a checkpoint, set `STYLEGLYPH_CHECKPOINT` to its local path, and call `POST /api/generate` with an image, target_text and size (128 or 256); optionally provide x/y/w/h for a selected style-reference region. The route returns only a visibly marked and audited sample. A representative authorized dataset, held-out visual evaluation and GPU inference profiling are still required before model-based generation can be considered production-ready. The `/api/edit` endpoint remains the marked Pillow preview path.

## Limitations and intended use

Handcrafted descriptors are pixel statistics, not learned style embeddings. The project does not yet include OCR, semantic character recognition, robust character segmentation, font identification, or a production-validated style-transfer model. Pillow-rendered local fonts cannot reproduce arbitrary lettering, calligraphy, texture, or exact stroke weight. Stroke-width and anti-aliasing values remain heuristic.

The visible-mark detector is heuristic, not proof of authenticity. SHA-256 records file integrity against a digest, not authorship or document authenticity. Outputs are marked design samples for authorized design assets and non-official previews, not official records, financial documents, identity documents, or misleading representations of product claims.

## Test coverage

Synthetic regression tests cover feature extraction, glyph structure, visible marking, audit rejection, preview diagnostics and synthetic dataset generation. They do not replace acceptance testing on representative authorized design assets.

For the focused API integration smoke suite, run `python -m scripts.smoke_api`. It checks upload validation, API behavior, marked output/audit pairing and cleanup of its own test artifacts. See [docs/API_SMOKE.md](docs/API_SMOKE.md).

## Deployment notes

The included `Dockerfile` builds the base web application and its non-PyTorch dependencies. It does not bundle PyTorch, CUDA, a trained checkpoint, fonts, or user datasets. For neural generation, install a PyTorch wheel that matches the target host/driver using the official PyTorch installation selector, then set `STYLEGLYPH_CHECKPOINT` to a locally trained checkpoint. The application is offline at inference time; package installation and model/data preparation must be staged beforehand. `/api/health` reports runtime, PyTorch availability, checkpoint availability, and whether the neural path is ready. A successful health response alone does not mean model quality has been accepted.

For an offline host, on a connected machine with the same OS, Python version, and CPU/CUDA target, download the base dependencies and the selected PyTorch wheel into a wheelhouse, transfer that directory through your approved process, then install with `python -m pip install --no-index --find-links wheelhouse -r requirements.txt` and the matching local PyTorch wheel. Do not mix CPU and CUDA wheels. Keep checkpoints and authorized data outside the source repository.

### Offline Docker deployment

The standard `Dockerfile` is the lightweight web/API image. For a fully offline neural image, prepare a Linux x86_64 wheelhouse on a connected machine that matches the target Python 3.11 environment. Include all base requirements and a PyTorch wheel set matching the target CPU or CUDA runtime. Use the official PyTorch installation selector to choose the correct CPU/CUDA index; do not copy Windows wheels into a Linux image.

Example for a CUDA wheel set (replace the index with the one compatible with the target NVIDIA driver):

    mkdir wheelhouse
    python -m pip download -r requirements.txt --dest wheelhouse
    python -m pip download --index-url https://download.pytorch.org/whl/<cuda-index> torch --dest wheelhouse
    docker build -f Dockerfile.offline -t styleglyph:offline .

Transfer the built image with `docker save` / `docker load` and transfer the locally trained checkpoint separately. The offline Docker build also requires the `python:3.11-slim` base image to be present in the local Docker cache. Run on a GPU host with NVIDIA Container Toolkit:

    docker run --rm --gpus all -p 8000:8000 -e STYLEGLYPH_CHECKPOINT=/models/styleglyph.pt -v ./checkpoints:/models:ro -v ./static/outputs:/app/static/outputs styleglyph:offline

For a CPU-only host, prepare CPU PyTorch wheels and omit `--gpus all`. Keep the model checkpoint and licensed fonts mounted read-only where possible; preserve the output directory so marked previews and audit records remain available. A successful container health check verifies service liveness only, not model quality or GPU performance.

## Output retention

See [docs/OUTPUT_RETENTION.md](docs/OUTPUT_RETENTION.md) for the dry-run-first retention command. Audit JSON records are never deleted by that helper.

## Agent handoff and release acceptance

Start with [AGENTS.md](AGENTS.md) and [docs/DEVELOPMENT_HANDOFF.md](docs/DEVELOPMENT_HANDOFF.md) when continuing development. See [docs/RELEASE_ACCEPTANCE.md](docs/RELEASE_ACCEPTANCE.md) for the automated-check matrix, offline deployment steps, target-GPU smoke test, model-quality gates, security constraints, and release acceptance record template.

**Security:** the current web app does not implement user authentication. Keep it on a trusted local network or behind an authenticated TLS reverse proxy; do not expose it directly to the public internet. Preserve the visible SAMPLE mark and audit JSON.
