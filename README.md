# StyleGlyph

StyleGlyph is an experimental tool for analyzing authorized design assets and creating clearly marked design previews. It is not a font reconstruction or diffusion-generation system.

## Third iteration

- `POST /api/analyze`: descriptive color, grayscale histogram, edge-transition (anti-aliasing) proxy and stroke-width distribution statistics.
- `POST /api/structure`: connected components, contour summary, bounding box, aspect ratios and horizontal/vertical projections for a selected region.
- `POST /api/layout`: measures text fit using the bundled or configured font.
- `POST /api/edit`: creates a design preview with a prominent SAMPLE mark and a SHA-256 audit JSON record. Audit v2 reopens the saved image, checks for a central red-mark pixel cluster, and calculates the output hash itself.
- `GET /api/health`: reports service status.

Run locally:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Open http://127.0.0.1:8000. Set `FONT_PATH` to a local font file if the bundled font is unavailable. No GPU is required.

## Scope and limitations

All descriptors are geometric or pixel statistics, not learned style embeddings. The binary glyph-region analysis does not perform OCR, semantic recognition, character segmentation, or font identification. Stroke width and anti-aliasing are heuristic estimates and need calibration across backgrounds and image resolutions. The visible-mark check is a heuristic integrity check, not proof of authenticity. Outputs are marked samples and are not suitable for official records or claims.
