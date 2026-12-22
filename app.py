from __future__ import annotations
import hashlib, io, os, uuid
from pathlib import Path
from typing import Any
import numpy as np
import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
from core.provenance import sha256_file, stamp_sample, write_audit_record
from processing.layout_adapter import measure_text_fit
from processing.style_features import extract_style_features
from processing.evaluation import compare_style_features
from processing.glyph_structure import analyze_glyph_structure

BASE=Path(__file__).parent
STATIC=BASE/"static"; UPLOADS=STATIC/"uploads"; OUTPUTS=STATIC/"outputs"
UPLOADS.mkdir(parents=True,exist_ok=True); OUTPUTS.mkdir(parents=True,exist_ok=True)
MAX_UPLOAD_BYTES=12*1024*1024; MAX_IMAGE_PIXELS=24_000_000
FONT_CANDIDATES=[os.environ.get("FONT_PATH",""),str(BASE/"fonts"/"SourceHanSansCN-Regular#1.otf"),"C:/Windows/Fonts/msyh.ttc","C:/Windows/Fonts/simhei.ttf"]
app=FastAPI(title="StyleGlyph Design Preview")
app.mount("/static",StaticFiles(directory=str(STATIC)),name="static")

def find_font()->str:
    for candidate in FONT_CANDIDATES:
        if candidate and Path(candidate).is_file(): return candidate
    raise HTTPException(status_code=503,detail="No supported font found. Set FONT_PATH or add the bundled font file.")

def save_preview_artifacts(marked: Image.Image, output_path: Path, audit_path: Path, *, source_sha256: str, operation: str, metadata: dict[str, Any]):
    """Persist a marked preview and its audit as one failure-cleaned unit."""
    try:
        marked.save(output_path, format="PNG")
        write_audit_record(audit_path, source_sha256=source_sha256,
                           output_path=output_path, operation=operation, metadata=metadata)
    except Exception:
        output_path.unlink(missing_ok=True)
        audit_path.unlink(missing_ok=True)
        raise

def validate_box(image:Image.Image,x:int,y:int,w:int,h:int):
    if w<3 or h<3: raise HTTPException(status_code=422,detail="Selection must be at least 3x3 pixels.")
    if x<0 or y<0 or x+w>image.width or y+h>image.height: raise HTTPException(status_code=422,detail="Selection is outside the image.")
    return x,y,w,h

async def read_image(upload:UploadFile):
    raw=await upload.read(MAX_UPLOAD_BYTES+1)
    if not raw: raise HTTPException(status_code=400,detail="Empty upload.")
    if len(raw)>MAX_UPLOAD_BYTES: raise HTTPException(status_code=413,detail="Image exceeds the 12 MiB upload limit.")
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            if probe.width*probe.height>MAX_IMAGE_PIXELS: raise HTTPException(status_code=413,detail="Image dimensions are too large.")
            probe.verify()
        with Image.open(io.BytesIO(raw)) as source: image=source.convert("RGB")
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError):
        raise HTTPException(status_code=415,detail="Upload must be a valid supported image.")
    return image,raw

@app.get("/",response_class=HTMLResponse)
def index(): return HTML_PAGE

@app.get("/api/health")
def health():
    checkpoint_value=os.environ.get("STYLEGLYPH_CHECKPOINT","").strip()
    checkpoint=Path(checkpoint_value) if checkpoint_value else None
    try:
        import torch
        torch_available=True
        runtime="cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        torch_available=False
        runtime="cpu"
    checkpoint_available=bool(checkpoint and checkpoint.is_file())
    return {"status":"ok","runtime":runtime,"torch_available":torch_available,
            "checkpoint_configured":checkpoint is not None,"checkpoint_available":checkpoint_available,
            "model_ready":torch_available and checkpoint_available,
            "purpose":"marked design previews"}

@app.post("/api/analyze")
async def api_analyze(image:UploadFile=File(...),x:int=Form(...),y:int=Form(...),w:int=Form(...),h:int=Form(...)):
    source,_=await read_image(image); x,y,w,h=validate_box(source,x,y,w,h)
    features=extract_style_features(np.asarray(source)[y:y+h,x:x+w])
    return JSONResponse({"image_size":{"width":source.width,"height":source.height},"selection":{"x":x,"y":y,"width":w,"height":h},"style":features.to_dict(),"interpretation":"Descriptive pixel statistics only; not a font or learned style embedding."})


@app.post("/api/structure")
async def api_structure(image:UploadFile=File(...),x:int=Form(...),y:int=Form(...),w:int=Form(...),h:int=Form(...)):
    source,_=await read_image(image); x,y,w,h=validate_box(source,x,y,w,h)
    structure=analyze_glyph_structure(np.asarray(source)[y:y+h,x:x+w])
    return JSONResponse({"selection":{"x":x,"y":y,"width":w,"height":h},"structure":structure})

@app.post("/api/layout")
def api_layout(text:str=Form(...),box_width:int=Form(...),box_height:int=Form(...)):
    text=text.strip()
    if not text: raise HTTPException(status_code=422,detail="Text must not be empty.")
    if len(text)>120: raise HTTPException(status_code=422,detail="Text is limited to 120 characters.")
    try: fit=measure_text_fit(text,find_font(),box_width,box_height)
    except ValueError as exc: raise HTTPException(status_code=422,detail=str(exc))
    return JSONResponse({"font_size":fit.font_size,"horizontal_scale":round(fit.horizontal_scale,3),"measured_width":round(fit.measured_width,1),"measured_height":round(fit.measured_height,1),"fits":True,"note":"Layout measurement only; this does not generate or reconstruct a typeface."})

@app.post("/api/edit")
async def api_edit(image:UploadFile=File(...),x:int=Form(...),y:int=Form(...),w:int=Form(...),h:int=Form(...),new_text:str=Form(...)):
    text=new_text.strip()
    if not text: raise HTTPException(status_code=422,detail="Text must not be empty.")
    if len(text)>120: raise HTTPException(status_code=422,detail="Text is limited to 120 characters.")
    source,raw=await read_image(image); x,y,w,h=validate_box(source,x,y,w,h)
    style=extract_style_features(np.asarray(source)[y:y+h,x:x+w])
    font_path=find_font()
    try: fit=measure_text_fit(text,font_path,w,h)
    except ValueError as exc: raise HTTPException(status_code=422,detail="Text does not fit: "+str(exc))
    font=ImageFont.truetype(font_path,fit.font_size)
    layer=Image.new("RGBA",(w,h),(0,0,0,0)); draw=ImageDraw.Draw(layer)
    bbox=draw.textbbox((0,0),text,font=font); tw,th=bbox[2]-bbox[0],bbox[3]-bbox[1]
    draw.text(((w-tw)/2-bbox[0],(h-th)/2-bbox[1]),text,font=font,fill=(*style.foreground_rgb,255))
    if fit.horizontal_scale<0.999:
        scaled=layer.resize((max(1,int(w*fit.horizontal_scale)),h),Image.Resampling.LANCZOS)
        layer=Image.new("RGBA",(w,h),(0,0,0,0)); layer.alpha_composite(scaled,((w-scaled.width)//2,0))
    # Repair the selected preview region before compositing the new sample text.
    source_rgb=np.asarray(source)
    mask=np.zeros(source_rgb.shape[:2],dtype=np.uint8)
    mask[y:y+h,x:x+w]=255
    repaired=cv2.inpaint(source_rgb,mask,3,cv2.INPAINT_TELEA)
    preview=Image.fromarray(repaired).convert("RGBA")
    preview.alpha_composite(layer,(x,y))
    candidate_style=extract_style_features(np.asarray(preview.convert('RGB'))[y:y+h,x:x+w])
    evaluation=compare_style_features(style,candidate_style)
    marked=stamp_sample(preview,avoid_box=(x,y,w,h))
    uid=uuid.uuid4().hex[:12]; output_path=OUTPUTS/(uid+"_sample.png"); audit_path=OUTPUTS/(uid+"_audit.json")
    save_preview_artifacts(marked, output_path, audit_path, source_sha256=hashlib.sha256(raw).hexdigest(), operation="marked_design_preview", metadata={"target_text":text,"selection":{"x":x,"y":y,"width":w,"height":h},"font_file_sha256":sha256_file(font_path),"pipeline":"pillow_text_plus_opencv_inpaint"})
    return JSONResponse({"output_url":"/static/outputs/"+output_path.name,"audit_url":"/static/outputs/"+audit_path.name,"sample_marked":True,"style":style.to_dict(),"evaluation":evaluation,"layout":{"font_size":fit.font_size,"horizontal_scale":round(fit.horizontal_scale,3),"measured_width":round(fit.measured_width,1),"measured_height":round(fit.measured_height,1)},"note":"Preview includes a visible sample mark and an audit record."})


@app.post("/api/generate")
async def api_generate(image:UploadFile=File(...),target_text:str=Form(...),size:int=Form(128),
                      x:int|None=Form(None),y:int|None=Form(None),w:int|None=Form(None),h:int|None=Form(None)):
    """Run an optional local checkpoint and always return a marked/audited sample."""
    text=target_text.strip()
    if not text or len(text)>32:
        raise HTTPException(status_code=422,detail="Target text must contain 1-32 characters.")
    if size not in (128,256):
        raise HTTPException(status_code=422,detail="Generation size must be 128 or 256.")
    checkpoint_value=os.environ.get("STYLEGLYPH_CHECKPOINT","").strip()
    if not checkpoint_value:
        raise HTTPException(status_code=503,detail="No local model checkpoint configured. Set STYLEGLYPH_CHECKPOINT after training.")
    checkpoint=Path(checkpoint_value)
    if not checkpoint.is_file():
        raise HTTPException(status_code=503,detail="Configured model checkpoint does not exist.")
    source,raw=await read_image(image)
    coords=(x,y,w,h)
    if any(value is not None for value in coords):
        if any(value is None for value in coords):
            raise HTTPException(status_code=422,detail="Provide x, y, w and h together for a style-reference selection.")
        x,y,w,h=validate_box(source,x,y,w,h)
        style_source=source.crop((x,y,x+w,y+h))
    else:
        style_source=source
    font_path=find_font()
    try:
        fit=measure_text_fit(text,font_path,size,size)
    except ValueError as exc:
        raise HTTPException(status_code=422,detail=str(exc))
    font=ImageFont.truetype(font_path,fit.font_size)
    glyph=Image.new("L",(size,size),0)
    draw=ImageDraw.Draw(glyph)
    bounds=draw.textbbox((0,0),text,font=font)
    tw,th=bounds[2]-bounds[0],bounds[3]-bounds[1]
    draw.text(((size-tw)/2-bounds[0],(size-th)/2-bounds[1]),text,font=font,fill=255)
    if fit.horizontal_scale<0.999:
        scaled=glyph.resize((max(1,int(size*fit.horizontal_scale)),size),Image.Resampling.LANCZOS)
        glyph=Image.new("L",(size,size),0)
        glyph.paste(scaled,((size-scaled.width)//2,0))
    try:
        import torch
        from ml.inference import load_generator,render
        device="cuda" if torch.cuda.is_available() else "cpu"
        generator=load_generator(checkpoint,device=device)
        style_array=np.asarray(style_source.resize((size,size),Image.Resampling.LANCZOS),dtype=np.float32)/255.0
        mask_array=np.asarray(glyph,dtype=np.float32)/255.0
        style_tensor=torch.from_numpy(np.transpose(style_array,(2,0,1))).unsqueeze(0).to(device)
        mask_tensor=torch.from_numpy(mask_array[None,None,:,:]).to(device)
        output=render(generator,style_tensor,mask_tensor).squeeze(0).cpu().numpy()
    except (ImportError,RuntimeError,ValueError,KeyError,OSError) as exc:
        raise HTTPException(status_code=503,detail="Local model could not be loaded or executed: "+str(exc))
    generated=np.uint8(np.clip(np.transpose(output,(1,2,0))*255.0,0,255))
    preview=Image.fromarray(generated,"RGB").convert("RGBA")
    marked=stamp_sample(preview)
    uid=uuid.uuid4().hex[:12]
    output_path=OUTPUTS/(uid+"_generated_sample.png")
    audit_path=OUTPUTS/(uid+"_audit.json")
    selection={"x":x,"y":y,"width":w,"height":h} if all(v is not None for v in (x,y,w,h)) else None
    save_preview_artifacts(marked, output_path, audit_path, source_sha256=hashlib.sha256(raw).hexdigest(),
        operation="neural_marked_design_preview", metadata={"target_text":text,
        "output_size":size,"style_reference_selection":selection,"checkpoint_sha256":sha256_file(checkpoint),
        "font_file_sha256":sha256_file(font_path),"device":device,"model_schema":"styleglyph.checkpoint.v1"})
    return JSONResponse({"output_url":"/static/outputs/"+output_path.name,
        "audit_url":"/static/outputs/"+audit_path.name,"sample_marked":True,
        "model":"local experimental checkpoint","device":device,
        "note":"Experimental generated crop; visible SAMPLE mark and audit record are retained."})

HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>StyleGlyph · 设计样稿分析</title><style>
:root{font-family:system-ui,"Microsoft YaHei",sans-serif;color:#20242b;background:#f4f6fa}body{margin:24px auto;max-width:1180px;padding:0 16px}
h1{font-size:24px;margin-bottom:6px}.muted{color:#657080;font-size:13px}.notice{padding:12px 14px;border:1px solid #d5a34b;background:#fff8e8;border-radius:10px;margin:16px 0}
.grid{display:grid;grid-template-columns:minmax(320px,1.2fr) minmax(300px,.8fr);gap:16px}.card{background:white;border:1px solid #e1e5eb;border-radius:12px;padding:16px}
canvas{display:block;max-width:100%;height:auto;border:1px solid #d9dee7;border-radius:8px;cursor:crosshair}input[type=text]{padding:9px;border:1px solid #cbd2dc;border-radius:7px;width:min(100%,300px)}
button{border:0;border-radius:8px;background:#2459c5;color:white;padding:10px 14px;cursor:pointer;margin:8px 6px 8px 0}button:disabled{opacity:.5;cursor:not-allowed}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#151b25;color:#dce7f5;padding:12px;border-radius:8px;font-size:12px}.result{max-width:100%;border:1px solid #d9dee7;border-radius:8px}a{color:#2459c5}
@media(max-width:760px){.grid{grid-template-columns:1fr}}</style></head>
<body><h1>StyleGlyph · 设计样稿分析</h1><p class="muted">CPU 版本：区域统计分析 + 字体布局测量 + 带样稿标识的预览。</p>
<div class="notice"><b>样稿保护：</b>生成结果会添加醒目的 SAMPLE 标识并写入审计记录。请仅使用获授权的设计素材。</div>
<div class="grid"><section class="card"><input type="file" id="file" accept="image/png,image/jpeg,image/webp"/>
<p class="muted">上传图片后，在图像上拖拽选择一个设计区域。</p><canvas id="canvas" width="800" height="500"></canvas>
<p id="selection" class="muted">尚未选择区域</p><label>预览文字<br/><input id="newText" type="text" maxlength="120" value="设计样稿"/></label><br/>
<button id="analyze" disabled>分析所选区域</button><button id="layout" disabled>测量文字布局</button><button id="preview" disabled>生成带标识样稿</button><hr/><h3>实验性神经生成</h3><p class="muted">需要本地训练好的 checkpoint；输入整张参考图与目标文字。结果固定带 SAMPLE 标识和审计记录。</p><label>目标文字<br/><input id="targetText" type="text" maxlength="32" value="设计样稿"/></label> <label>输出尺寸 <select id="generationSize"><option value="128">128 × 128</option><option value="256">256 × 256</option></select></label><br/><button id="generate" disabled>运行本地实验模型</button></section>
<section class="card"><h3>区域风格分析</h3><pre id="style">等待选择区域并分析…</pre><h3>文字布局测量</h3><pre id="fit">等待测量…</pre><h3>样稿输出</h3><div id="result" class="muted">尚无输出</div></section></div>
<script>
const canvas=document.getElementById('canvas'),ctx=canvas.getContext('2d'),fileInput=document.getElementById('file'),selection=document.getElementById('selection');
const analyzeBtn=document.getElementById('analyze'),layoutBtn=document.getElementById('layout'),previewBtn=document.getElementById('preview'),generateBtn=document.getElementById('generate');
const styleBox=document.getElementById('style'),fitBox=document.getElementById('fit');let image=null,scale=1,drag=false,start=null,box=null;
fileInput.onchange=e=>{const f=e.target.files[0];if(!f)return;const url=URL.createObjectURL(f),im=new Image();im.onload=()=>{image=im;scale=Math.min(1,800/im.width);canvas.width=Math.round(im.width*scale);canvas.height=Math.round(im.height*scale);ctx.drawImage(im,0,0,canvas.width,canvas.height);box=null;selection.textContent='尚未选择区域';[analyzeBtn,layoutBtn,previewBtn].forEach(b=>b.disabled=true);generateBtn.disabled=false;};im.src=url;};
function point(e){const r=canvas.getBoundingClientRect();return{x:(e.clientX-r.left)*canvas.width/r.width,y:(e.clientY-r.top)*canvas.height/r.height};}
canvas.onpointerdown=e=>{if(!image)return;drag=true;start=point(e);canvas.setPointerCapture(e.pointerId);};
canvas.onpointermove=e=>{if(!drag)return;const p=point(e),x=Math.min(start.x,p.x),y=Math.min(start.y,p.y),w=Math.abs(p.x-start.x),h=Math.abs(p.y-start.y);ctx.drawImage(image,0,0,canvas.width,canvas.height);ctx.strokeStyle='#2459c5';ctx.lineWidth=2;ctx.strokeRect(x,y,w,h);};
canvas.onpointerup=e=>{if(!drag)return;drag=false;const p=point(e),x=Math.min(start.x,p.x),y=Math.min(start.y,p.y),w=Math.abs(p.x-start.x),h=Math.abs(p.y-start.y);if(w<4||h<4)return;box={x:Math.round(x/scale),y:Math.round(y/scale),w:Math.round(w/scale),h:Math.round(h/scale)};selection.textContent='原图区域：x='+box.x+', y='+box.y+', w='+box.w+', h='+box.h;[analyzeBtn,layoutBtn,previewBtn].forEach(b=>b.disabled=false);ctx.drawImage(image,0,0,canvas.width,canvas.height);ctx.strokeStyle='#2459c5';ctx.lineWidth=2;ctx.strokeRect(x,y,w,h);};
function imageForm(){const fd=new FormData();fd.append('image',fileInput.files[0]);fd.append('x',box.x);fd.append('y',box.y);fd.append('w',box.w);fd.append('h',box.h);return fd;}
async function post(url,fd){const r=await fetch(url,{method:'POST',body:fd});const d=await r.json();if(!r.ok)throw new Error(d.detail||'请求失败');return d;}
analyzeBtn.onclick=async()=>{if(!box)return;styleBox.textContent='分析中…';try{const d=await post('/api/analyze',imageForm());styleBox.textContent=JSON.stringify(d,null,2);}catch(e){styleBox.textContent='分析失败：'+e.message;}};
layoutBtn.onclick=async()=>{if(!box)return;fitBox.textContent='测量中…';const fd=new FormData();fd.append('text',document.getElementById('newText').value);fd.append('box_width',box.w);fd.append('box_height',box.h);try{const d=await post('/api/layout',fd);fitBox.textContent=JSON.stringify(d,null,2);}catch(e){fitBox.textContent='测量失败：'+e.message;}};
previewBtn.onclick=async()=>{if(!box)return;const result=document.getElementById('result');result.textContent='生成样稿中…';try{const fd=imageForm();fd.append('new_text',document.getElementById('newText').value);const d=await post('/api/edit',fd);result.innerHTML='<p><b>已添加样稿标识。</b></p><img class="result" src="'+d.output_url+'"/><p><a href="'+d.audit_url+'" target="_blank" rel="noopener">查看审计记录</a></p><pre>'+JSON.stringify({style:d.style,evaluation:d.evaluation,layout:d.layout},null,2)+'</pre>';}catch(e){result.textContent='生成失败：'+e.message;}};
generateBtn.onclick=async()=>{if(!fileInput.files[0])return;const result=document.getElementById('result');result.textContent='调用本地实验模型…';generateBtn.disabled=true;try{const fd=new FormData();fd.append('image',fileInput.files[0]);fd.append('target_text',document.getElementById('targetText').value);fd.append('size',document.getElementById('generationSize').value);if(box){fd.append('x',box.x);fd.append('y',box.y);fd.append('w',box.w);fd.append('h',box.h);}const d=await post('/api/generate',fd);result.innerHTML='<p><b>实验样稿已生成，保留 SAMPLE 标识。</b></p><img class="result" src="'+d.output_url+'"/><p><a href="'+d.audit_url+'" target="_blank" rel="noopener">查看审计记录</a></p><pre>'+JSON.stringify({model:d.model,device:d.device,note:d.note},null,2)+'</pre>';}catch(e){result.textContent='生成失败：'+e.message;}finally{generateBtn.disabled=false;}};
</script></body></html>"""

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="127.0.0.1",port=8000)
