import os
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont, ImageFilter

BASE = Path(__file__).parent
STATIC = BASE / "static"
UPLOADS = STATIC / "uploads"
OUTPUTS = STATIC / "outputs"
UPLOADS.mkdir(parents=True, exist_ok=True)
OUTPUTS.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="StyleGlyph MVP")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


# ---------- 字体查找：只用于“字形结构提示”，不是原字体 ----------
FONT_CANDIDATES = [
    os.environ.get("FONT_PATH", ""),
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
]

def find_font():
    for p in FONT_CANDIDATES:
        if p and Path(p).exists():
            return p
    return None


# ---------- 风格提取：从原图区域拿视觉特征 ----------
def estimate_style(region_rgb: np.ndarray):
    h, w, _ = region_rgb.shape
    gray = cv2.cvtColor(region_rgb, cv2.COLOR_RGB2GRAY)

    # 背景色：取区域边缘像素中位数
    border = np.concatenate([
        region_rgb[0:max(1, h // 10), :, :].reshape(-1, 3),
        region_rgb[-max(1, h // 10):, :, :].reshape(-1, 3),
        region_rgb[:, 0:max(1, w // 10), :].reshape(-1, 3),
        region_rgb[:, -max(1, w // 10):, :].reshape(-1, 3),
    ], axis=0)
    bg_color = np.median(border, axis=0).astype(np.uint8)

    # 前景色：与背景差异大的像素
    diff = np.linalg.norm(region_rgb.astype(np.float32) - bg_color.astype(np.float32), axis=2)
    threshold = max(25.0, np.percentile(diff, 70))
    fg_mask = diff > threshold
    if fg_mask.sum() < 20:
        fg_mask = gray < np.percentile(gray, 10)
    fg_pixels = region_rgb[fg_mask]
    fg_color = np.median(fg_pixels, axis=0).astype(np.uint8) if len(fg_pixels) else np.array([20, 20, 20], np.uint8)

    # 模糊程度：用拉普拉斯方差粗估
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    blur_radius = float(np.clip(2.0 - lap_var / 300.0, 0.0, 1.5))

    return {
        "bg_color": bg_color,
        "fg_color": fg_color,
        "blur_radius": blur_radius,
        "fg_ratio": float(fg_mask.mean()),
    }


# ---------- 字形渲染：通用字体提供“结构”，风格来自原图 ----------
def render_text_layer(size, text, fg_color, font_path, blur_radius):
    w, h = size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    font = None
    font_size = max(12, int(h * 0.7))
    for _ in range(30):
        try:
            font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if tw <= w * 0.95 and th <= h * 0.85:
            break
        font_size = max(8, int(font_size * 0.88))

    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (w - tw) // 2 - bbox[0]
    y = (h - th) // 2 - bbox[1]
    draw.text((x, y), text, font=font, fill=(*fg_color, 255))

    if blur_radius > 0.1:
        layer = layer.filter(ImageFilter.GaussianBlur(blur_radius))
    return layer


# ---------- 主编辑函数 ----------
def edit_text_image(img_rgb: np.ndarray, x, y, w, h, new_text: str):
    H, W = img_rgb.shape[:2]
    x = max(0, min(x, W - 2))
    y = max(0, min(y, H - 2))
    w = max(2, min(w, W - x))
    h = max(2, min(h, H - y))

    region = img_rgb[y:y+h, x:x+w].copy()
    style = estimate_style(region)

    # 1) 擦除原文字：矩形 inpaint，MVP 简化背景修复
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[y:y+h, x:x+w] = 255
    inpainted = cv2.inpaint(img_rgb, mask, 3, cv2.INPAINT_TELEA)

    # 2) 渲染新文字层
    font_path = find_font()
    text_layer = render_text_layer(
        (w, h), new_text, style["fg_color"], font_path, style["blur_radius"]
    )

    # 3) 融合回原图
    base = Image.fromarray(inpainted).convert("RGBA")
    base.alpha_composite(text_layer, (x, y))
    out = np.array(base.convert("RGB"))

    # 4) 非编辑区保真校验
    outside = np.ones((H, W), dtype=bool)
    outside[y:y+h, x:x+w] = False
    diff_out = np.abs(out.astype(np.int16) - img_rgb.astype(np.int16))
    changed_ratio = float((diff_out[outside].max(axis=1) > 2).mean()) if outside.any() else 0.0

    checks = {
        "non_edit_changed_ratio": round(changed_ratio, 6),
        "non_edit_pass": changed_ratio < 0.001,
        "ocr_pass": None,
        "note": "MVP 未接入 OCR；生产环境需加 OCR 校验新文字是否正确。",
    }
    return out, checks, style


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


@app.post("/api/edit")
async def api_edit(
    image: UploadFile = File(...),
    x: int = Form(...),
    y: int = Form(...),
    w: int = Form(...),
    h: int = Form(...),
    new_text: str = Form(...),
):
    uid = uuid.uuid4().hex[:12]
    ext = Path(image.filename or "img.png").suffix or ".png"
    in_path = UPLOADS / f"{uid}{ext}"
    in_path.write_bytes(await image.read())

    img = Image.open(in_path).convert("RGB")
    img_rgb = np.array(img)
    out, checks, style = edit_text_image(img_rgb, x, y, w, h, new_text)

    out_path = OUTPUTS / f"{uid}_out.png"
    Image.fromarray(out).save(out_path)

    return JSONResponse({
        "output_url": f"/static/outputs/{out_path.name}",
        "checks": checks,
        "style": {
            "fg_color": style["fg_color"].tolist(),
            "bg_color": style["bg_color"].tolist(),
            "blur_radius": round(style["blur_radius"], 3),
            "fg_ratio": round(style["fg_ratio"], 3),
        },
    })


HTML_PAGE = """
<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8"/>
<title>StyleGlyph MVP · 无痕改字</title>
<style>
  body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:24px;background:#f7f7f9;color:#222}
  h1{font-size:20px;margin:0 0 12px}
  .row{display:flex;gap:20px;flex-wrap:wrap}
  .card{background:#fff;border:1px solid #e5e5ea;border-radius:12px;padding:14px;box-shadow:0 2px 10px rgba(0,0,0,.04)}
  canvas{max-width:100%;border:1px solid #ddd;border-radius:8px;cursor:crosshair}
  input[type=text]{padding:8px 10px;border:1px solid #ccc;border-radius:8px;width:260px}
  button{padding:9px 14px;border:0;border-radius:8px;background:#2563eb;color:#fff;cursor:pointer}
  button:disabled{background:#9ca3af;cursor:not-allowed}
  .muted{color:#666;font-size:13px}
  pre{background:#111;color:#d1fae5;padding:10px;border-radius:8px;overflow:auto;font-size:12px}
  img.result{max-width:100%;border-radius:8px;border:1px solid #ddd}
</style>
</head>
<body>
<h1>StyleGlyph MVP · 无痕改字</h1>
<p class="muted">上传图片 → 在图上拖拽框选文字 → 输入新文字 → 生成。MVP 不识别字体名，风格从框选区域直接提取。</p>

<div class="row">
  <div class="card">
    <input type="file" id="file" accept="image/*"/><br/><br/>
    <canvas id="canvas" width="800" height="500"></canvas>
    <p class="muted" id="selInfo">未选择区域</p>
  </div>
  <div class="card" style="min-width:320px">
    <div>新文字：</div><br/>
    <input type="text" id="newText" value="限时特惠" placeholder="输入新文字"/>
    <br/><br/>
    <button id="submit" disabled>生成无痕改字</button>
    <p class="muted">框选坐标会按原图尺寸提交。</p>
    <pre id="log">等待操作...</pre>
    <div id="resultWrap"></div>
  </div>
</div>

<script>
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const selInfo = document.getElementById('selInfo');
const submitBtn = document.getElementById('submit');
const log = document.getElementById('log');
let img = null, scale = 1, dragging = false, start = null, sel = null;

document.getElementById('file').onchange = (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const url = URL.createObjectURL(f);
  const im = new Image();
  im.onload = () => {
    img = im;
    const maxW = 800;
    scale = Math.min(1, maxW / im.width);
    canvas.width = Math.round(im.width * scale);
    canvas.height = Math.round(im.height * scale);
    ctx.drawImage(im, 0, 0, canvas.width, canvas.height);
    sel = null; submitBtn.disabled = true;
    selInfo.textContent = '未选择区域';
  };
  im.src = url;
};

function pos(ev){
  const r = canvas.getBoundingClientRect();
  return {x: ev.clientX - r.left, y: ev.clientY - r.top};
}

canvas.onmousedown = (ev) => {
  if (!img) return;
  dragging = true; start = pos(ev); sel = null;
};
canvas.onmousemove = (ev) => {
  if (!dragging || !img) return;
  const p = pos(ev);
  const x = Math.min(start.x, p.x), y = Math.min(start.y, p.y);
  const w = Math.abs(p.x - start.x), h = Math.abs(p.y - start.y);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = '#2563eb'; ctx.lineWidth = 2;
  ctx.strokeRect(x, y, w, h);
};
canvas.onmouseup = (ev) => {
  if (!dragging) return;
  dragging = false;
  const p = pos(ev);
  const x = Math.min(start.x, p.x), y = Math.min(start.y, p.y);
  const w = Math.abs(p.x - start.x), h = Math.abs(p.y - start.y);
  if (w < 4 || h < 4) return;
  sel = {
    x: Math.round(x / scale),
    y: Math.round(y / scale),
    w: Math.round(w / scale),
    h: Math.round(h / scale)
  };
  selInfo.textContent = `选中原图区域: x=${sel.x}, y=${sel.y}, w=${sel.w}, h=${sel.h}`;
  submitBtn.disabled = false;
};

submitBtn.onclick = async () => {
  if (!sel) return;
  const f = document.getElementById('file').files[0];
  if (!f) return;
  const text = document.getElementById('newText').value.trim();
  if (!text) { alert('请输入新文字'); return; }

  submitBtn.disabled = true;
  log.textContent = '生成中...';
  document.getElementById('resultWrap').innerHTML = '';

  const fd = new FormData();
  fd.append('image', f);
  fd.append('x', sel.x); fd.append('y', sel.y);
  fd.append('w', sel.w); fd.append('h', sel.h);
  fd.append('new_text', text);

  try {
    const res = await fetch('/api/edit', {method: 'POST', body: fd});
    const data = await res.json();
    log.textContent = JSON.stringify(data, null, 2);
    const wrap = document.getElementById('resultWrap');
    wrap.innerHTML = `<p class="muted">结果：</p><img class="result" src="${data.output_url}?t=${Date.now()}"/>`;
  } catch (e) {
    log.textContent = '失败: ' + e;
  } finally {
    submitBtn.disabled = false;
  }
};
</script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)