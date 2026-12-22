"""Visible sample marking and verifiable file-hash audit records."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def sha256_file(path):
    digest=hashlib.sha256()
    with open(path,"rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def stamp_sample(image: Image.Image, label: str="SAMPLE · NOT AN OFFICIAL DOCUMENT") -> Image.Image:
    if not label.strip():
        raise ValueError("sample label must not be empty")
    out=image.convert("RGBA").copy()
    overlay=Image.new("RGBA",out.size,(0,0,0,0))
    draw=ImageDraw.Draw(overlay)
    size=max(14,min(out.size)//22)
    font=ImageFont.load_default(size=size)
    box=draw.textbbox((0,0),label,font=font)
    tw,th=box[2]-box[0],box[3]-box[1]
    x,y=max(8,(out.width-tw)//2),max(8,(out.height-th)//2)
    pad=max(8,size//2)
    draw.rectangle((x-pad,y-pad,x+tw+pad,y+th+pad),fill=(120,0,0,220))
    draw.text((x,y),label,font=font,fill=(255,255,255,255))
    result=Image.alpha_composite(out,overlay)
    return result.convert(image.mode if image.mode in ("RGB","RGBA") else "RGB")

def verify_sample_stamp(image: Image.Image) -> bool:
    rgb=image.convert("RGB")
    # The stamp is centered; require a meaningful cluster of dark-red pixels there.
    x0,x1=rgb.width//4,(rgb.width*3)//4
    y0,y1=rgb.height//3,(rgb.height*2)//3
    crop=rgb.crop((x0,y0,x1,y1))
    red=sum(1 for r,g,b in crop.getdata() if r>65 and r>g*1.7 and r>b*1.7)
    return red >= max(12, int(crop.width*crop.height*0.002))

def write_audit_record(path, *, source_sha256, output_path, operation):
    output_path=Path(output_path)
    with Image.open(output_path) as image:
        if not verify_sample_stamp(image):
            raise ValueError("output image does not contain a verifiable visible sample stamp")
    output_hash=sha256_file(output_path)
    record={"schema":"styleglyph.audit.v2","created_at":datetime.now(timezone.utc).isoformat(),
            "source_sha256":source_sha256,"output_sha256":output_hash,
            "operation":operation,"sample_marked":True,"stamp_verified":True,
            "verification":"center-region red-pixel heuristic; not a cryptographic authenticity claim"}
    Path(path).write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return record
