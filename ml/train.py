"""Train on explicitly authorized paired NPZ samples with a held-out split."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from ml.dataset import PairedGlyphDataset
from ml.model import StyleGlyphNet

def _loss(model, loader, device, loss_fn):
    model.eval()
    total=0.0
    with torch.inference_mode():
        for batch in loader:
            style=batch["style_rgb"].to(device)
            mask=batch["glyph_mask"].to(device)
            target=batch["target_rgb"].to(device)
            prediction=model(style,mask)
            total+=float(((prediction-target).abs()*(0.15+0.85*mask)).mean())
    return total/max(len(loader),1)

def train(manifest,output,epochs=20,batch_size=8,learning_rate=2e-4,device="auto",validation_fraction=0.1,base_channels=32):
    if epochs<1 or batch_size<1: raise ValueError("epochs and batch_size must be positive")
    if not 0<validation_fraction<0.5: raise ValueError("validation_fraction must be between 0 and 0.5")
    selected=("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
    if selected.startswith("cuda") and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    dataset=PairedGlyphDataset(manifest)
    if len(dataset)<2: raise ValueError("at least two authorized samples are required")
    val_count=max(1,round(len(dataset)*validation_fraction))
    train_count=len(dataset)-val_count
    train_set,val_set=random_split(dataset,[train_count,val_count],generator=torch.Generator().manual_seed(2026))
    train_loader=DataLoader(train_set,batch_size=batch_size,shuffle=True,num_workers=0)
    val_loader=DataLoader(val_set,batch_size=batch_size,shuffle=False,num_workers=0)
    model=StyleGlyphNet(base_channels=base_channels).to(selected)
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate)
    loss_fn=nn.L1Loss()
    history=[]; best_val=float("inf"); best_state=None
    for epoch in range(epochs):
        model.train(); total=0.0
        for batch in train_loader:
            style=batch["style_rgb"].to(selected); mask=batch["glyph_mask"].to(selected); target=batch["target_rgb"].to(selected)
            prediction=model(style,mask)
            loss=((prediction-target).abs()*(0.15+0.85*mask)).mean()
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); total+=float(loss.detach())
        train_loss=total/max(len(train_loader),1)
        val_loss=_loss(model,val_loader,selected,loss_fn)
        history.append({"epoch":epoch+1,"train_loss":train_loss,"validation_loss":val_loss})
        if val_loss<best_val:
            best_val=val_loss
            best_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
    if best_state is None: raise RuntimeError("training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    destination=Path(output); destination.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"schema":"styleglyph.checkpoint.v1","model":model.state_dict(),
        "model_config":{"base_channels":base_channels},"training":{"epochs":epochs,"batch_size":batch_size,
        "learning_rate":learning_rate,"device":selected,"samples":len(dataset),
        "train_samples":train_count,"validation_samples":val_count,"history":history,
        "best_validation_loss":best_val},"status":"trained_experimental_checkpoint"},destination)
    report={"schema":"styleglyph.training-report.v1","checkpoint":destination.name,
        "samples":len(dataset),"train_samples":train_count,"validation_samples":val_count,
        "epochs":epochs,"history":history,"best_validation_loss":best_val,
        "warning":"Synthetic validation loss is not evidence of real-world style-transfer quality."}
    destination.with_suffix(destination.suffix+".json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return destination

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True); p.add_argument("--output",default="checkpoints/styleglyph-experimental.pt")
    p.add_argument("--epochs",type=int,default=20); p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--learning-rate",type=float,default=2e-4); p.add_argument("--validation-fraction",type=float,default=0.1)
    p.add_argument("--base-channels",type=int,default=32)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto"); a=p.parse_args()
    print(f"Saved experimental checkpoint: {train(a.manifest,a.output,a.epochs,a.batch_size,a.learning_rate,a.device,a.validation_fraction,a.base_channels)}")
if __name__=="__main__": main()
