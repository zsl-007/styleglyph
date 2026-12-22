"""Conservative retention cleanup for generated preview images.

Audit JSON files are deliberately never deleted by this utility. Dry-run is
the default; pass --apply to remove eligible preview PNGs.
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path

PREVIEW_SUFFIXES = ("_sample.png", "_generated_sample.png")

def eligible_previews(output_dir: Path, retention_days: int, now: float | None = None) -> list[Path]:
    if retention_days < 1:
        raise ValueError("retention_days must be at least 1")
    root = output_dir.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("output_dir must be a directory")
    cutoff = (time.time() if now is None else now) - retention_days * 86400
    candidates = []
    for path in root.iterdir():
        if path.is_symlink() or not path.is_file() or not path.name.endswith(PREVIEW_SUFFIXES):
            continue
        try:
            path.resolve(strict=True).relative_to(root)
            if path.stat().st_mtime >= cutoff:
                continue
        except (OSError, ValueError):
            continue
        stem = path.name
        for suffix in PREVIEW_SUFFIXES:
            if stem.endswith(suffix):
                stem = stem[:-len(suffix)]
                break
        audit = root / (stem + "_audit.json")
        if audit.is_file() and not audit.is_symlink():
            candidates.append(path)
    return sorted(candidates)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("static/outputs"))
    parser.add_argument("--retention-days", type=int, default=30)
    parser.add_argument("--apply", action="store_true", help="Actually delete eligible preview PNGs.")
    args = parser.parse_args()
    try:
        candidates = eligible_previews(args.output_dir, args.retention_days)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for path in candidates:
        print(("DELETE " if args.apply else "DRY-RUN ") + str(path))
        if args.apply:
            path.unlink()
    print(f"{'Deleted' if args.apply else 'Eligible'} preview images: {len(candidates)}")
    print("Audit JSON files are never deleted.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
