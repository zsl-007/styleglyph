"""Evaluate a checkpoint on an independent authorized source-held-out manifest."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from ml.dataset import PairedGlyphDataset
from ml.inference import load_generator,render


def _sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_independent_manifest(checkpoint, manifest, dataset):
    training=checkpoint.get("training") or {}
    training_hash=training.get("training_manifest_sha256")
    training_sources=set(training.get("training_source_ids") or [])
    evaluation_hash=_sha256(manifest)
    if not training_hash or not training_sources:
        raise ValueError("checkpoint lacks training provenance; retrain with the current pipeline")
    if evaluation_hash==training_hash:
        raise ValueError("evaluation manifest is the training manifest; provide an independent held-out manifest")
    evaluation_sources=set()
    for index,record in enumerate(dataset.records,1):
        source_id=record.get("source_id")
        if not isinstance(source_id,str) or not source_id.strip():
            raise ValueError(f"evaluation manifest record {index} is missing a non-empty source_id")
        evaluation_sources.add(source_id)
    overlap=training_sources & evaluation_sources
    if overlap:
        raise ValueError(f"evaluation source_id overlaps training data ({len(overlap)} shared source groups)")
    return evaluation_hash, len(evaluation_sources)


def evaluate(checkpoint,manifest,device="auto",batch_size=8):
    if batch_size<1: raise ValueError("batch_size must be positive")
    selected=("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
    if selected.startswith("cuda") and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    checkpoint_data=torch.load(checkpoint,map_location="cpu",weights_only=True)
    dataset=PairedGlyphDataset(manifest)
    manifest_hash,source_groups=_validate_independent_manifest(checkpoint_data,manifest,dataset)
    loader=DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0)
    model=load_generator(checkpoint,device=selected)
    total_abs=0.0; total_pixels=0; fg_abs=0.0; fg_pixels=0; bg_abs=0.0; bg_pixels=0; psnr_values=[]
    with torch.inference_mode():
        for batch in loader:
            style=batch["style_rgb"].to(selected); mask=batch["glyph_mask"].to(selected); target=batch["target_rgb"].to(selected)
            prediction=render(model,style,mask).clamp(0,1)
            error=(prediction-target).abs()
            total_abs+=float(error.sum()); total_pixels+=error.numel()
            foreground=(mask>0.5).expand_as(error)
            background=~foreground
            fg_abs+=float(error.masked_select(foreground).sum()); fg_pixels+=int(foreground.sum())
            bg_abs+=float(error.masked_select(background).sum()); bg_pixels+=int(background.sum())
            mse=((prediction-target)**2).flatten(1).mean(1).clamp_min(1e-12)
            psnr_values.extend((10.0*torch.log10(1.0/mse)).cpu().tolist())
    return {"schema":"styleglyph.evaluation.v1","checkpoint":Path(checkpoint).name,
        "checkpoint_sha256":_sha256(checkpoint),"manifest_sha256":manifest_hash,
        "device":selected,"batch_size":batch_size,"samples":len(dataset),"source_groups":source_groups,
        "mae":total_abs/max(total_pixels,1),
        "foreground_mae":fg_abs/max(fg_pixels,1),"background_mae":bg_abs/max(bg_pixels,1),
        "mean_psnr_db":sum(psnr_values)/max(len(psnr_values),1),
        "warning":"Pixel metrics are not a perceptual style-transfer score; evaluate representative real samples visually."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",required=True); parser.add_argument("--manifest",required=True)
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--batch-size",type=int,default=8); parser.add_argument("--output",default="evaluation-report.json")
    args=parser.parse_args()
    report=evaluate(args.checkpoint,args.manifest,args.device,args.batch_size)
    Path(args.output).write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
