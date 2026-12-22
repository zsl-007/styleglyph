# StyleGlyph

StyleGlyph is an experimental tool for analyzing authorized design assets and creating clearly marked design previews. It is not a font reconstruction or diffusion-generation system.

## Second iteration

- `POST /api/analyze`: extracts descriptive foreground/background color, edge density, blur proxy, approximate stroke width and color variation from a selected region.
- `POST /api/layout`: measures text fit using the bundled or configured font.
- `POST /api/edit`: creates a design preview with a prominent SAMPLE mark and a SHA-256 audit JSON record.
- `GET /api/health`: reports service status.

Run locally:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Open http://127.0.0.1:8000.

Set `FONT_PATH` to a local font file if the bundled font is unavailable. No GPU is required.

## Scope and limitations

The extracted values are descriptive pixel statistics, not learned style embeddings. Layout is measured using an installed font; glyphs are not generated from structural prompts. The preview pipeline is not OCR-verified and is not suitable for official records or claims. Outputs carry a visible sample mark and an audit record by design.
