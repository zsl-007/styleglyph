# StyleGlyph

StyleGlyph is an experimental tool for analyzing authorized design assets and creating clearly marked design previews. It is not a font reconstruction or diffusion-generation system.

## Current capabilities

- `POST /api/analyze`: robust foreground/background estimation, grayscale histogram, edge-transition proxy and stroke-width statistics.
- `POST /api/structure`: connected components, contour summary, bounding box, aspect ratios and horizontal/vertical projections.
- `POST /api/layout`: measures text fit using a configured local font.
- `POST /api/edit`: creates a design preview with a corner-positioned visible SAMPLE PREVIEW mark and a SHA-256 audit JSON record. The mark is placed to minimize overlap with the selected region. The response includes transparent pixel-level deltas for reference vs. rendered preview; these are diagnostics, not a perceptual score.
- `GET /api/health`: reports service status.

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Open http://127.0.0.1:8000. Set `FONT_PATH` to a local font file if the bundled font is unavailable. CPU operation is supported.

## Limitations

Current descriptors are pixel statistics and geometric measurements, not learned style embeddings. The project does not yet include OCR, semantic character recognition, robust character segmentation, font identification, a learned style encoder, or a trained conditional image-generation model. A Pillow-rendered local font cannot reproduce arbitrary lettering, calligraphy, texture, or exact stroke weight. Stroke-width and anti-aliasing values remain heuristic and require validation across diverse image types.

The visible-mark detector is a heuristic check, not proof of authenticity. SHA-256 records file integrity against the recorded digest, not authorship or document authenticity. Outputs are marked design samples and are not suitable for official records, financial documents, identity documents, or representations of product claims.

## Test coverage

Synthetic regression tests cover high-contrast black/white regions, colored backgrounds with dark foregrounds, invalid input, visible-mark placement, audit rejection of unmarked images, and transparent reference-to-preview diagnostic metrics. These tests do not replace user acceptance testing on representative authorized design assets.
