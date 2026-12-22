# API smoke test

Run this from the repository root after installing `requirements.txt`:

```bash
python -m scripts.smoke_api
```

The smoke suite exercises the FastAPI health response, upload validation, region
analysis/structure/layout, the expected no-checkpoint neural response, and the
marked preview export. It verifies the preview PNG and audit JSON are both
created, then removes only those test artifacts in a `finally` block.

The preview test needs a usable local font. Set `FONT_PATH` to a licensed
installed font if the default candidates are unavailable. The smoke suite does
not need PyTorch, a trained checkpoint, a network connection, or an NVIDIA GPU.
