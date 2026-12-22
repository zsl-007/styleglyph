"""Train on explicitly authorized paired NPZ samples."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from ml.dataset import PairedGlyphDataset
from ml.model import StyleGlyphNet

def train(manifest,output,epochs=20,batch_size=8,learning_rate=2e-4,device="auto"):
    if epochs<1 or batch_size<1: raise ValueError("epochs and batch_size must be positive")
    selected=("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
    if selected.startswith("cuda") and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    dataset=PairedGlyphDataset(manifest); loader=DataLoader(dataset,batch_size=batch_size,shuffle=True,num_workers=0)
    model=StyleGlyphNet().to(selected); optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate); history=[]
    for _ in range(epochs):
        model.train(); total=0.0
        for batch in loader:
            style=batch["style_rgb"].to(selected); mask=batch["glyph_mask"].to(selected); target=batch["target_rgb"].to(selected)
            prediction=model(style,mask); loss=((prediction-target).abs()*(0.15+0.85*mask)).mean()
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); total+=float(loss.detach())
        history.append(total/max(len(loader),1))
    destination=Path(output); destination.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"schema":"styleglyph.checkpoint.v1","model":model.state_dict(),
                "model_config":{"base_channels":32},"training":{"epochs":epochs,"batch_size":batch_size,
                "learning_rate":learning_rate,"device":selected,"samples":len(dataset),"loss_history":history},
                "status":"trained_experimental_checkpoint"},destination)
    destination.with_suffix(destination.suffix+".json").write_text(json.dumps(
        {"schema":"styleglyph.training-report.v1","checkpoint":destination.name,"samples":len(dataset),
         "epochs":epochs,"loss_history":history,"warning":"Training loss is not a visual quality metric."},indent=2),encoding="utf-8")
    return destination

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--manifest",required=True)
    p.add_argument("--output",default="checkpoints/styleglyph-experimental.pt"); p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--batch-size",type=int,default=8); p.add_argument("--learning-rate",type=float,default=2e-4)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto"); a=p.parse_args()
    print(f"Saved experimental checkpoint: {train(a.manifest,a.output,a.epochs,a.batch_size,a.learning_rate,a.device)}")
if __name__=="__main__": main()
