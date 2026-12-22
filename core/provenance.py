"""Visible sample marking and file-hash audit records."""
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def sha256_file(path):
    digest=hashlib.sha256()
    with open(path,"rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def _stamp_rect(width, height, text_width, text_height, pad, avoid_box=None):
    margin=max(8,min(width,height)//50)
    candidates=[
        (margin, margin),
        (max(margin,width-text_width-2*pad-margin), margin),
        (margin,max(margin,height-text_height-2*pad-margin)),
        (max(margin,width-text_width-2*pad-margin),max(margin,height-text_height-2*pad-margin)),
    ]
    stamp_w=text_width+2*pad; stamp_h=text_height+2*pad
    if avoid_box is None:
        return candidates[3]
    ax,ay,aw,ah=avoid_box
    def overlap(pos):
        x,y=pos
        ix=max(0,min(x+stamp_w,ax+aw)-max(x,ax))
        iy=max(0,min(y+stamp_h,ay+ah)-max(y,ay))
        return ix*iy
    return min(candidates,key=overlap)

def stamp_sample(image: Image.Image, label: str="SAMPLE PREVIEW", avoid_box=None) -> Image.Image:
    if not label.strip():
        raise ValueError("sample label must not be empty")
    out=image.convert("RGBA").copy()
    overlay=Image.new("RGBA",out.size,(0,0,0,0))
    draw=ImageDraw.Draw(overlay)
    size=max(13,min(28,min(out.size)//28))
    font=ImageFont.load_default(size=size)
    pad=max(5,size//3)
    box=draw.textbbox((0,0),label,font=font)
    tw,th=box[2]-box[0],box[3]-box[1]
    x,y=_stamp_rect(out.width,out.height,tw,th,pad,avoid_box)
    draw.rounded_rectangle((x,y,x+tw+2*pad,y+th+2*pad),radius=max(3,pad//2),fill=(145,0,0,235))
    draw.text((x+pad-box[0],y+pad-box[1]),label,font=font,fill=(255,255,255,255))
    result=Image.alpha_composite(out,overlay)
    return result.convert(image.mode if image.mode in ("RGB","RGBA") else "RGB")

def verify_sample_stamp(image: Image.Image) -> bool:
    rgb=np.asarray(image.convert("RGB"))
    h,w=rgb.shape[:2]
    margin=max(8,min(w,h)//50)
    # Verify a red pixel cluster in one of the four corner zones.
    zones=[
        rgb[:max(1,h//4),:max(1,w//2)],
        rgb[:max(1,h//4),w//2:],
        rgb[h//2:,:max(1,w//2)],
        rgb[h//2:,w//2:],
    ]
    for zone in zones:
        red=(zone[:,:,0]>75)&(zone[:,:,0]>zone[:,:,1]*1.65)&(zone[:,:,0]>zone[:,:,2]*1.65)
        if int(red.sum())>=max(12,int(zone.shape[0]*zone.shape[1]*0.001)):
            return True
    return False

def write_audit_record(path, *, source_sha256, output_path, operation, metadata=None):
    output_path=Path(output_path)
    with Image.open(output_path) as image:
        if not verify_sample_stamp(image):
            raise ValueError("output image does not contain a verifiable visible sample stamp")
    output_hash=sha256_file(output_path)
    record={"schema":"styleglyph.audit.v3","created_at":datetime.now(timezone.utc).isoformat(),
            "source_sha256":source_sha256,"output_sha256":output_hash,
            "operation":operation,"sample_marked":True,"stamp_verified":True,
            "verification":"corner-region red-pixel heuristic; not a cryptographic authenticity claim",
            "metadata": metadata or {}}
    audit_path=Path(path)
    temporary_path=audit_path.with_name(f".{audit_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary_path.write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\\n",encoding="utf-8")
        os.replace(temporary_path,audit_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return record
