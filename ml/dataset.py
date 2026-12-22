"""Manifest-backed paired dataset; no network or implicit collection."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class PairedGlyphDataset(Dataset):
    """NPZ arrays are float32 [0,1]; each record has an explicit source group."""
    def __init__(self, manifest: str | Path):
        self.manifest = Path(manifest)
        self.root = self.manifest.parent.resolve()
        self.records = []
        for line_no, line in enumerate(self.manifest.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"manifest line {line_no} is not valid JSON") from exc
            if not {"file", "authorization", "source_id"}.issubset(record):
                raise ValueError(f"manifest line {line_no} missing file, authorization or source_id")
            if record["authorization"] is not True:
                raise ValueError(f"manifest line {line_no} is not authorized")
            if not isinstance(record["source_id"], str) or not record["source_id"].strip():
                raise ValueError(f"manifest line {line_no} source_id must be a non-empty string")
            if not isinstance(record["file"], str) or not record["file"].strip():
                raise ValueError(f"manifest line {line_no} file must be a non-empty relative path")
            self.records.append(record)
        if not self.records:
            raise ValueError("manifest contains no authorized samples")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path = (self.root / self.records[index]["file"]).resolve()
        if self.root not in path.parents:
            raise ValueError("sample path must remain inside dataset directory")
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: np.asarray(data[key], dtype=np.float32)
                      for key in ("style_rgb", "glyph_mask", "target_rgb")}
        style, mask, target = arrays["style_rgb"], arrays["glyph_mask"], arrays["target_rgb"]
        if style.ndim != 3 or style.shape[0] != 3:
            raise ValueError("style_rgb must be [3,H,W]")
        if target.shape != style.shape:
            raise ValueError("target_rgb must match style_rgb")
        if mask.shape != (1, *style.shape[1:]):
            raise ValueError("glyph_mask must be [1,H,W]")
        for name, value in arrays.items():
            if not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
                raise ValueError(f"{name} must be finite in [0,1]")
        return {key: torch.from_numpy(value) for key, value in arrays.items()}
