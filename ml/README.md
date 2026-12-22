# Experimental conditional generator

This optional module provides a trainable architecture and offline checkpoint loader.
It contains **no pretrained weights** and is not connected to the web preview endpoint.
Do not call it a trained or production-ready style-transfer system until an authorized
dataset has been trained and held-out visual evaluation passes.

## Install

Install a PyTorch wheel appropriate for the host CPU/CUDA environment:

    python -m pip install -r ml-requirements.txt

## Dataset

Create a JSONL manifest. Every line must declare authorization and point to an NPZ
file inside the manifest directory:

    {"file":"pairs/sample-0001.npz","authorization":true,"source_id":"owned-design-001"}

Each NPZ contains float32 arrays in [0,1], channel-first and spatially aligned:
- style_rgb: [3,H,W], authorized reference style crop
- glyph_mask: [1,H,W], target glyph structure mask
- target_rgb: [3,H,W], desired styled glyph crop

Use synthetic pairs generated from fonts/textures whose licenses permit training,
or assets you own/have permission to use. Do not scrape third-party designs or include
private documents.

## Train

    python -m ml.train --manifest data/manifest.jsonl --output checkpoints/styleglyph.pt --epochs 20 --batch-size 8 --device auto

For a 16 GB NVIDIA GPU, start with 256x256 crops and batch size 4-8, then measure
peak VRAM. CPU training works but may be slow. The script writes a checkpoint and
JSON report. Training loss alone does not establish visual quality.

## Offline inference

    from ml.inference import load_generator, render
    model = load_generator("checkpoints/styleglyph.pt", device="cuda")
    result = render(model, style_rgb_tensor, glyph_mask_tensor)

Inputs are normalized float tensors [B,3,H,W] and [B,1,H,W]. The generated crop must
be incorporated only into an authorized design preview with the visible SAMPLE mark
and audit record retained.
