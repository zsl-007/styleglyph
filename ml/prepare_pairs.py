"""Prepare aligned, explicitly authorized real-image pairs for local training.

CSV columns: style_image,glyph_mask,target_image,authorization,source_id.
All paths are resolved relative to the CSV file. No network access is used.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path, PureWindowsPath
import numpy as np
from PIL import Image, UnidentifiedImageError


def prepare_pairs(csv_path: str | Path, output_dir: str | Path, size: int = 128) -> Path:
    source_csv = Path(csv_path).resolve()
    if size < 64 or size % 4:
        raise ValueError("size must be at least 64 and divisible by 4")
    source_root = source_csv.parent.resolve()
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    records = []
    with source_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"style_image", "glyph_mask", "target_image", "authorization", "source_id"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("CSV must contain style_image,glyph_mask,target_image,authorization,source_id columns")
        for line_no, row in enumerate(reader, 2):
            if str(row.get("authorization", "")).strip().lower() not in ("true", "1", "yes"):
                raise ValueError(f"CSV line {line_no} must explicitly declare authorization=true")
            source_id = str(row.get("source_id", "")).strip()
            if not source_id:
                raise ValueError(f"CSV line {line_no} must provide a non-empty source_id for leakage-safe validation")
            paths = []
            for key in ("style_image", "glyph_mask", "target_image"):
                raw_path = str(row.get(key) or "").strip()
                candidate = Path(raw_path)
                windows_candidate = PureWindowsPath(raw_path)
                if not raw_path or candidate.is_absolute() or windows_candidate.is_absolute() or windows_candidate.drive:
                    raise ValueError(f"CSV line {line_no}: {key} must be a relative path inside the CSV directory")
                resolved = (source_root / candidate).resolve()
                if source_root not in resolved.parents:
                    raise ValueError(f"CSV line {line_no}: {key} resolves outside the CSV directory")
                if not resolved.is_file():
                    raise FileNotFoundError(f"CSV line {line_no}: file not found: {resolved}")
                paths.append(resolved)
            try:
                with Image.open(paths[0]) as im:
                    style = im.convert("RGB")
                with Image.open(paths[1]) as im:
                    mask = im.convert("L")
                with Image.open(paths[2]) as im:
                    target = im.convert("RGB")
            except (UnidentifiedImageError, OSError) as exc:
                raise ValueError(f"CSV line {line_no}: invalid image: {exc}") from exc
            if style.size != mask.size or style.size != target.size:
                raise ValueError(f"CSV line {line_no}: style, mask and target dimensions must match")
            resampling = Image.Resampling.LANCZOS
            style = style.resize((size, size), resampling)
            mask = mask.resize((size, size), resampling)
            target = target.resize((size, size), resampling)
            arrays = {
                "style_rgb": np.transpose(np.asarray(style, dtype=np.float32) / 255.0, (2, 0, 1)),
                "glyph_mask": np.asarray(mask, dtype=np.float32)[None, :, :] / 255.0,
                "target_rgb": np.transpose(np.asarray(target, dtype=np.float32) / 255.0, (2, 0, 1)),
            }
            relative = Path("pairs") / f"pair-{len(records):06d}.npz"
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(destination, **arrays)
            records.append({"file": relative.as_posix(), "authorization": True,
                            "source_id": source_id, "source_type": "user_supplied_authorized_pair"})
    if not records:
        raise ValueError("CSV contains no authorized paired samples")
    manifest = root / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="CSV describing aligned style/mask/target image triples")
    parser.add_argument("--output", default="data/paired")
    parser.add_argument("--size", type=int, default=128)
    args = parser.parse_args()
    print(prepare_pairs(args.csv, args.output, args.size))


if __name__ == "__main__":
    main()
