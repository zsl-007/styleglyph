"""Visible sample marking and reproducible audit records."""
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def sha256_file(path):
    digest=hashlib.sha256()
    with open(path,"rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()

def stamp_sample(image: Image.Image, label: str="SAMPLE · NOT AN OFFICIAL DOCUMENT") -> Image.Image:
    if not label.strip(): raise ValueError("sample label must not be empty")
    out=image.convert("RGBA").copy()
    overlay=Image.new("RGBA",out.size,(0,0,0,0)); draw=ImageDraw.Draw(overlay)
    size=max(14,min(out.size)//22); font=ImageFont.load_default(size=size)
    box=draw.textbbox((0,0),label,font=font); tw,th=box[2]-box[0],box[3]-box[1]
    x,y=max(8,(out.width-tw)//2),max(8,(out.height-th)//2); pad=max(8,size//2)
    draw.rectangle((x-pad,y-pad,x+tw+pad,y+th+pad),fill=(120,0,0,190))
    draw.text((x,y),label,font=font,fill=(255,255,255,255))
    result=Image.alpha_composite(out,overlay)
    return result.convert(image.mode if image.mode in ("RGB","RGBA") else "RGB")

def write_audit_record(path, *, source_sha256, output_sha256, operation, sample_marked=True):
    if not sample_marked: raise ValueError("sample outputs must carry a visible sample mark")
    record={"schema":"styleglyph.audit.v1","created_at":datetime.now(timezone.utc).isoformat(),"source_sha256":source_sha256,"output_sha256":output_sha256,"operation":operation,"sample_marked":True}
    Path(path).write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
