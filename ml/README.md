# Experimental conditional generator

This optional module provides a trainable architecture and offline checkpoint loader.
It contains **no pretrained weights**. The web preview endpoint can load a local checkpoint and uses the selected image region as its style-reference crop when a region is selected; otherwise it uses the full image.
Do not call it a trained or production-ready style-transfer system until an authorized
dataset has been trained and held-out visual evaluation passes.

## Generate a synthetic paired dataset

Supply one or more local font files that you own or are licensed to use. The generator
is offline and creates aligned RGB reference crops, target glyph masks, and target RGB
crops with procedural color/grain variation:

    python -m ml.synthetic_data --output data/synthetic --font "C:/Windows/Fonts/arial.ttf" --count 512 --size 128

The resulting manifest declares each generated sample as synthetic and authorized.
Synthetic samples validate the training pipeline; they do not prove generalization to
real-world lettering or complex art textures.

## Prepare real authorized paired samples

Create a CSV with columns `style_image,glyph_mask,target_image,authorization,source_id`. Each row references three aligned local images of identical dimensions: a style-reference crop, a grayscale target glyph mask, and the desired target crop. Paths are relative to the CSV file. Set `authorization` to `true` only when you have rights and permission to use all three assets. A non-empty `source_id` is required: use the same ID for all crops derived from the same original design so group-based validation can keep them together. The converter checks alignment, resizes the pair, and writes the NPZ/JSONL format consumed by training. Input paths must be relative to the CSV directory, resolve to existing files, and remain within that directory; absolute paths, `..` traversal and symlink escapes are rejected:

    python -m ml.prepare_pairs --csv data/paired-inputs.csv --output data/paired --size 128

Use distinct source designs for training and held-out evaluation; do not place near-duplicate crops from the same source in both sets. The authorization field is a user declaration, not a legal verification service. Keep the original files and your permission records.

## Install

Install a PyTorch wheel appropriate for the host CPU/CUDA environment:

    python -m pip install -r ml-requirements.txt

## Train with a held-out split

    python -m ml.train --manifest data/synthetic/manifest.jsonl --output checkpoints/styleglyph.pt --epochs 20 --batch-size 8 --base-channels 32 --device auto

Training splits by `source_id` groups, not individual rows, so samples from one source cannot appear in both train and validation subsets. Each synthetic record receives a distinct generated source ID; real-data CSV rows should share a source ID when they originate from the same underlying design. At least two distinct source groups are required. The split is deterministic. Training saves the best source-group validation checkpoint and a JSON loss history.

The dataset loader rejects malformed/non-object JSONL rows, missing or non-true authorization, empty/non-string source IDs, absolute or escaping sample paths, missing files, missing or unexpected NPZ keys, invalid tensor shapes and non-finite/out-of-range values. NPZ loading disables pickle. Training rejects non-finite/non-positive learning rates, invalid validation fractions, and base-channel widths outside 8–256 (multiples of 8) before loading the manifest. Inference independently validates checkpoint metadata and rejects malformed state dictionaries before constructing the model. The NPZ loader requires exactly the three expected arrays and rejects unexpected payload entries. These checks are defense-in-depth; authorization remains an operator declaration, not independent legal verification.

Inputs must have dimensions divisible by four. For a 16 GB NVIDIA GPU, start with 128-256px crops and batch size 4-8, then measure peak VRAM. For a smaller CPU smoke run, try `--base-channels 8 --size 64 --count 32`; CPU training remains much slower than GPU training. Synthetic validation loss does not establish visual quality on real lettering.

## Offline inference

    from ml.inference import load_generator, render
    model = load_generator("checkpoints/styleglyph.pt", device="cuda")
    result = render(model, style_rgb_tensor, glyph_mask_tensor)

Inputs are normalized float tensors [B,3,H,W] and [B,1,H,W]. The generated crop must be incorporated only into an authorized design preview with the visible SAMPLE mark and audit record retained.

## Profile deployment resources

After training a checkpoint, measure the target host rather than assuming a batch size:

    python -m ml.benchmark --checkpoint checkpoints/styleglyph.pt --device cuda --sizes 128 256 --batches 1 2 4 8 --iterations 5

The report records latency, throughput and peak allocated CUDA memory for each configuration. Use the actual target GPU and leave headroom for the application, driver and other processes. CPU mode is available for functional smoke checks.

## Evaluate on a separate held-out set

Keep a separate manifest that was not used for training and run:

    python -m ml.evaluate --checkpoint checkpoints/styleglyph.pt --manifest data/held-out/manifest.jsonl --device cuda --output evaluation-report.json

The report includes pixel MAE, foreground/background MAE and PSNR. These are diagnostic pixel metrics, not perceptual style similarity scores. Review generated samples visually on representative authorized designs before considering a model usable.

## Web preview style reference

In the web UI, upload an authorized design image and drag-select the region whose visual treatment should guide the experimental generator. The selected crop is resized to the model input size; the target glyph mask is rendered from the configured local font. If no region is selected, the full image is used. The output is a standalone marked sample crop, not a pixel-perfect in-place reconstruction. Keep the SAMPLE mark and audit record intact.
