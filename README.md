# StyleGlyph

StyleGlyph is an experimental tool for analyzing authorized design assets and creating clearly marked design previews.

## Current capabilities

- `POST /api/analyze`: robust foreground/background estimation, grayscale histogram, edge-transition proxy and stroke-width statistics.
- `POST /api/structure`: connected components, contour summary, bounding box, aspect ratios and horizontal/vertical projections.
- `POST /api/layout`: measures text fit using a configured local font.
- `POST /api/edit`: creates a design preview with a corner-positioned visible SAMPLE PREVIEW mark and a SHA-256 audit JSON record. The response includes pixel-level diagnostics, not a perceptual score.
- `GET /api/health`: reports service status.
- Optional `ml/` package: experimental reference-conditioned neural generator, authorized paired-dataset loader, training CLI and offline checkpoint inference loader. No pretrained weights are included, and this model is not yet integrated into the web preview route.

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Open http://127.0.0.1:8000. Set `FONT_PATH` to a local font file if the bundled font is unavailable. CPU operation is supported.

## Experimental model

See [ml/README.md](ml/README.md) for the paired NPZ dataset contract, optional PyTorch installation, training and offline inference. Install a PyTorch wheel appropriate for the host with `ml-requirements.txt`. A 16 GB GPU is a reasonable starting target for 256x256 crops and batch sizes 4-8, subject to measurement.

The model is an architecture and training pipeline, not a trained product model. A real authorized dataset, training run, held-out visual evaluation, checkpoint validation and GPU inference profiling are still required before model-based generation can be considered deliverable. The existing web endpoint remains the marked Pillow preview path.

## Limitations

Current handcrafted descriptors are pixel statistics and geometric measurements, not learned style embeddings. The project does not yet include OCR, semantic character recognition, robust character segmentation, font identification, or a production-validated style-transfer model. A Pillow-rendered local font cannot reproduce arbitrary lettering, calligraphy, texture, or exact stroke weight. Stroke-width and anti-aliasing values remain heuristic.

The visible-mark detector is a heuristic check, not proof of authenticity. SHA-256 records file integrity against the recorded digest, not authorship or document authenticity. Outputs are marked design samples and are not suitable for official records, financial documents, identity documents, or representations of product claims.

## Test coverage

Synthetic regression tests cover high-contrast black/white regions, colored backgrounds with dark foregrounds, invalid input, visible-mark placement, audit rejection of unmarked images, and preview diagnostic metrics. These tests do not replace acceptance testing on representative authorized design assets.
