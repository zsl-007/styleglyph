# StyleGlyph

StyleGlyph is an experimental image-region analysis and design-preview project. The current MVP uses FastAPI, Pillow and OpenCV. It is not yet a diffusion-based font-generation system.

## First development iteration

- processing/style_features.py extracts descriptive visual statistics: foreground/background color, edge density, blur proxy and approximate stroke width.
- processing/layout_adapter.py measures text fit with a horizontal-compression limit. It does not paint or alter image pixels.
- core/provenance.py adds a visible sample mark and JSON audit records containing SHA-256 hashes.
- tests cover feature extraction and provenance safeguards.

## Output integrity

This project is intended for authorized design assets and clearly marked previews. Sample exports must retain a visible SAMPLE / NOT AN OFFICIAL DOCUMENT mark and an audit record. Do not use the software to alter invoices, receipts, identity documents, certificates, or other records in a way that misrepresents their authenticity or meaning.

## Current limitations

No OCR pipeline, learned style encoder, glyph encoder, diffusion model, or neural inpainting model is integrated yet. Extracted statistics are descriptive features, not learned style embeddings. The layout helper measures fit; it is not a font-free glyph generator.

## Tests

Run: python -m unittest discover -s tests -v
