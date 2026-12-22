"""Manifest-backed paired dataset; no network or implicit collection."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

class PairedGlyphDataset(Dataset):
    """NPZ arrays are float32 [0,1]: style_rgb [3,H,W], glyph_mask [1,H,W], target_rgb [3,H,W]."""
    def __init__(self, manifest: str | Path):
        self.manifest=Path(manifest); self.root=self.manifest.parent; self.records=[]
        for line_no,line in enumerate(self.manifest.read_text(encoding="utf-8").splitlines(),1):
            if not line.strip(): continue
            record=json.loads(line)
            if not {"file","authorization"}.issubset(record): raise ValueError(f"manifest line {line_no} missing fields")
            if record["authorization"] is not True: raise ValueError(f"manifest line {line_no} is not authorized")
            self.records.append(record)
        if not self.records: raise ValueError("manifest contains no authorized samples")
    def __len__(self): return len(self.records)
    def __getitem__(self,index):
        path=(self.root/self.records[index]["file"]).resolve()
        if self.root.resolve() not in path.parents: raise ValueError("sample path must remain inside dataset directory")
        with np.load(path,allow_pickle=False) as data:
            arrays={k:np.asarray(data[k],dtype=np.float32) for k in ("style_rgb","glyph_mask","target_rgb")}
        style,mask,target=arrays["style_rgb"],arrays["glyph_mask"],arrays["target_rgb"]
        if style.ndim!=3 or style.shape[0]!=3: raise ValueError("style_rgb must be [3,H,W]")
        if target.shape!=style.shape: raise ValueError("target_rgb must match style_rgb")
        if mask.shape!=(1,*style.shape[1:]): raise ValueError("glyph_mask must be [1,H,W]")
        for name,value in arrays.items():
            if not np.isfinite(value).all() or value.min()<0 or value.max()>1: raise ValueError(f"{name} must be finite in [0,1]")
        return {k:torch.from_numpy(v) for k,v in arrays.items()}
