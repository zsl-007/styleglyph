"""Build deterministic-format synthetic paired samples from locally supplied fonts.

The tool is offline. Supply only fonts and textures you are licensed to use.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import string

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter


def _background(size: int, base: tuple[int, int, int], rng: random.Random) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    gradient = ((xx + yy) / max(2 * size - 2, 1) - 0.5) * rng.uniform(-12, 12)
    noise = np.random.default_rng(rng.randrange(2**32)).normal(0, rng.uniform(0.5, 3.0), (size, size))
    arr = np.empty((size, size, 3), dtype=np.float32)
    for channel, value in enumerate(base):
        arr[:, :, channel] = value + gradient + noise
    return np.uint8(np.clip(arr, 0, 255))


def _text_mask(text: str, font: ImageFont.FreeTypeFont, size: int) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    box = draw.textbbox((0, 0), text, font=font, stroke_width=0)
    width, height = box[2] - box[0], box[3] - box[1]
    if width <= 0 or height <= 0:
        raise ValueError("font produced an empty text mask")
    scale = min((size * 0.82) / width, (size * 0.55) / height, 1.0)
    if scale < 1:
        font = ImageFont.truetype(font.path, max(8, int(font.size * scale)))
        box = ImageDraw.Draw(mask).textbbox((0, 0), text, font=font)
        width, height = box[2] - box[0], box[3] - box[1]
    x = (size - width) // 2 - box[0]
    y = (size - height) // 2 - box[1]
    ImageDraw.Draw(mask).text((x, y), text, font=font, fill=255)
    return mask.filter(ImageFilter.GaussianBlur(radius=0.25))


def _render_pair(text: str, reference: str, font_path: str, size: int,
                 foreground: tuple[int, int, int], background: tuple[int, int, int],
                 stroke: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    font_size = rng.randint(int(size * 0.24), int(size * 0.38))
    font = ImageFont.truetype(font_path, font_size)
    target_mask = _text_mask(text, font, size)
    reference_mask = _text_mask(reference, font, size)
    bg = _background(size, background, rng)
    # A shared procedural texture style is applied to reference and target glyphs.
    texture_rng = np.random.default_rng(seed + 7919)
    texture = np.empty((size, size, 3), dtype=np.float32)
    grain = texture_rng.normal(0, 5.0, (size, size, 1))
    for channel, value in enumerate(foreground):
        texture[:, :, channel] = value + grain[:, :, 0]
    texture = np.uint8(np.clip(texture, 0, 255))
    if stroke:
        target_mask = target_mask.filter(ImageFilter.MaxFilter(2 * stroke + 1))
        reference_mask = reference_mask.filter(ImageFilter.MaxFilter(2 * stroke + 1))
    target = np.where(np.asarray(target_mask)[:, :, None] > 0, texture, bg).astype(np.uint8)
    reference_rgb = np.where(np.asarray(reference_mask)[:, :, None] > 0, texture, bg).astype(np.uint8)
    return (np.transpose(reference_rgb.astype(np.float32) / 255.0, (2, 0, 1)),
            np.asarray(target_mask, dtype=np.float32)[None, :, :] / 255.0,
            np.transpose(target.astype(np.float32) / 255.0, (2, 0, 1)))


def generate_dataset(output_dir: str | Path, font_paths: list[str], count: int = 256,
                     size: int = 128, seed: int = 1234) -> Path:
    if count < 1 or size < 64 or size % 4:
        raise ValueError("count must be positive and size must be at least 64 and divisible by 4")
    if not font_paths:
        raise ValueError("at least one local font path is required")
    fonts = [str(Path(p).resolve()) for p in font_paths]
    for font in fonts:
        if not Path(font).is_file():
            raise FileNotFoundError(f"Font file not found: {font}")
        ImageFont.truetype(font, 16)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    records = []
    rng = random.Random(seed)
    alphabet = string.ascii_uppercase + string.digits
    for index in range(count):
        font = rng.choice(fonts)
        target_text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 3)))
        reference_text = "".join(rng.choice(alphabet) for _ in range(rng.randint(3, 7)))
        foreground = tuple(rng.randint(15, 90) for _ in range(3))
        background = tuple(rng.randint(190, 250) for _ in range(3))
        stroke = rng.choice((0, 0, 1))
        style, mask, target = _render_pair(target_text, reference_text, font, size,
                                           foreground, background, stroke, seed + index)
        relative = Path("pairs") / f"sample-{index:06d}.npz"
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination, style_rgb=style, glyph_mask=mask, target_rgb=target)
        records.append({"file": relative.as_posix(), "authorization": True,
                        "source_id": "synthetic-generated", "font_file": Path(font).name,
                        "target_text": target_text, "reference_text": reference_text})
    manifest = root / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
                        encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/synthetic")
    parser.add_argument("--font", nargs="+", required=True, help="Local licensed .ttf/.otf font paths")
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    print(generate_dataset(args.output, args.font, args.count, args.size, args.seed))


if __name__ == "__main__":
    main()
