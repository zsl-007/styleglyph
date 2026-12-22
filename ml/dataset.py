"""Manifest-backed paired dataset; no network or implicit collection."""
from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath

import numpy as np
import torch
from torch.utils.data import Dataset


class PairedGlyphDataset(Dataset):
    """NPZ arrays are float32 [0,1]: style_rgb [3,H,W], glyph_mask [1,H,W], target_rgb [3,H,W]."""

    def __init__(self, manifest: str | Path):
        self.manifest = Path(manifest).resolve()
        self.root = self.manifest.parent
        self.records = []
        for line_no, line in enumerate(self.manifest.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"manifest line {line_no} must contain valid JSON") from exc
            if not isinstance(record, dict):
                raise ValueError(f"manifest line {line_no} must be a JSON object")
            if not {"file", "authorization", "source_id"}.issubset(record):
                raise ValueError(f"manifest line {line_no} missing required fields: file, authorization, source_id")
            if record["authorization"] is not True:
                raise ValueError(f"manifest line {line_no} is not authorized")
            source_id = record["source_id"]
            if not isinstance(source_id, str) or not source_id.strip():
                raise ValueError(f"manifest line {line_no} source_id must be a non-empty string")
            sample_file = record["file"]
            if not isinstance(sample_file, str) or not sample_file.strip():
                raise ValueError(f"manifest line {line_no} file must be a non-empty relative path")
            candidate = Path(sample_file)
            windows_candidate = PureWindowsPath(sample_file)
            if candidate.is_absolute() or windows_candidate.is_absolute() or windows_candidate.drive:
                raise ValueError(f"manifest line {line_no} file must be a relative path inside dataset directory")
            self.records.append(record)
        if not self.records:
            raise ValueError("manifest contains no authorized samples")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path = (self.root / self.records[index]["file"]).resolve()
        if self.root not in path.parents:
            raise ValueError("sample path must remain inside dataset directory")
        if not path.is_file():
            raise FileNotFoundError(f"dataset sample not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            required = ("style_rgb", "glyph_mask", "target_rgb")
            if set(data.files) != set(required):
                raise ValueError("sample archive must contain exactly the required arrays")
            arrays = {key: np.asarray(data[key], dtype=np.float32) for key in required}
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
