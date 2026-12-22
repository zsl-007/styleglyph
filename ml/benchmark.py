"""Measure offline generator latency and peak device memory for deployment sizing."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import torch
from ml.inference import load_generator,render


def benchmark(checkpoint,device="auto",sizes=(128,256),batches=(1,2,4,8),iterations=5):
    if iterations<1: raise ValueError("iterations must be positive")
    if not sizes or any(size<4 or size%4 for size in sizes):
        raise ValueError("benchmark sizes must be non-empty, at least 4, and divisible by 4")
    if not batches or any(batch_size<1 for batch_size in batches):
        raise ValueError("benchmark batch sizes must be non-empty and positive")
    selected=("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
    if selected.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA benchmark requested but CUDA is unavailable")
    model=load_generator(checkpoint,device=selected)
    results=[]
    for size in sizes:
        for batch_size in batches:
            style=torch.rand(batch_size,3,size,size,device=selected)
            mask=torch.rand(batch_size,1,size,size,device=selected)
            for _ in range(2):
                render(model,style,mask)
            if selected.startswith("cuda"):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started=time.perf_counter()
            for _ in range(iterations):
                render(model,style,mask)
            if selected.startswith("cuda"):
                torch.cuda.synchronize()
                peak=torch.cuda.max_memory_allocated()/1024**3
            else:
                peak=None
            elapsed=time.perf_counter()-started
            results.append({"size":size,"batch_size":batch_size,"iterations":iterations,
                "milliseconds_per_batch":round(elapsed*1000/iterations,2),
                "images_per_second":round(batch_size*iterations/elapsed,2),
                "peak_allocated_gib":round(peak,3) if peak is not None else None})
    return {"schema":"styleglyph.benchmark.v1","device":selected,"results":results,
            "note":"Measure on the target machine; allocated VRAM excludes some driver/context overhead."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--sizes",nargs="+",type=int,default=[128,256])
    parser.add_argument("--batches",nargs="+",type=int,default=[1,2,4,8])
    parser.add_argument("--iterations",type=int,default=5)
    parser.add_argument("--output",default="benchmark-report.json")
    args=parser.parse_args()
    try:
        report=benchmark(args.checkpoint,args.device,args.sizes,args.batches,args.iterations)
    except ValueError as exc:
        parser.error(str(exc))
    Path(args.output).write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
