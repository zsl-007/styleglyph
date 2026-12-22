"""Offline checkpoint loading with strict metadata validation; no network calls."""
from pathlib import Path

import torch

from ml.model import StyleGlyphNet


def load_generator(checkpoint_path, device="cpu"):
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint payload must be a dictionary")
    if checkpoint.get("schema") != "styleglyph.checkpoint.v1":
        raise ValueError("Unsupported checkpoint schema")

    config = checkpoint.get("model_config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint model_config must be a dictionary")
    base_channels = config.get("base_channels", 32)
    if (isinstance(base_channels, bool) or not isinstance(base_channels, int)
            or base_channels < 8 or base_channels > 256 or base_channels % 8):
        raise ValueError("Checkpoint base_channels must be an integer multiple of 8 between 8 and 256")

    state_dict = checkpoint.get("model")
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Checkpoint model state must be a non-empty state dictionary")
    if any(not isinstance(key, str) or not isinstance(value, torch.Tensor)
           for key, value in state_dict.items()):
        raise ValueError("Checkpoint model state must contain only named tensors")

    model = StyleGlyphNet(base_channels=base_channels)
    try:
        model.load_state_dict(state_dict, strict=True)
    except (RuntimeError, TypeError) as exc:
        raise ValueError("Checkpoint model weights do not match the declared architecture") from exc
    model.to(device).eval()
    return model


@torch.inference_mode()
def render(model, style_rgb, glyph_mask):
    """Returns generated crop; caller must preserve visible sample marking and audit."""
    model.eval()
    return model(style_rgb, glyph_mask)
