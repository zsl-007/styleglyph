"""Offline checkpoint loading; no network calls."""
from pathlib import Path
import torch
from ml.model import StyleGlyphNet

def load_generator(checkpoint_path,device="cpu"):
    path=Path(checkpoint_path)
    if not path.is_file(): raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint=torch.load(path,map_location=device,weights_only=True)
    if checkpoint.get("schema")!="styleglyph.checkpoint.v1": raise ValueError("Unsupported checkpoint schema")
    model=StyleGlyphNet(base_channels=int(checkpoint.get("model_config",{}).get("base_channels",32)))
    model.load_state_dict(checkpoint["model"],strict=True); model.to(device).eval()
    return model

@torch.inference_mode()
def render(model,style_rgb,glyph_mask):
    """Returns generated crop; caller must preserve visible sample marking and audit."""
    model.eval()
    return model(style_rgb,glyph_mask)
