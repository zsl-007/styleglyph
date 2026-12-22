import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from ml.prepare_pairs import prepare_pairs


class PreparePairsTests(unittest.TestCase):
    def _fixture(self, root, authorization="true", mismatch=False, source_id="sample-1"):
        style = Image.new("RGB", (80, 60), (30, 50, 80))
        mask = Image.new("L", (80, 60), 0)
        ImageDraw.Draw(mask).rectangle((20, 15, 60, 45), fill=255)
        target = Image.new("RGB", ((70, 60) if mismatch else (80, 60)), (210, 220, 230))
        style.save(root / "style.png")
        mask.save(root / "mask.png")
        target.save(root / "target.png")
        with (root / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["style_image", "glyph_mask", "target_image", "authorization", "source_id"])
            writer.writeheader()
            writer.writerow({"style_image": "style.png", "glyph_mask": "mask.png", "target_image": "target.png",
                             "authorization": authorization, "source_id": source_id})

    def test_prepares_aligned_authorized_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._fixture(root)
            manifest = prepare_pairs(root / "pairs.csv", root / "out", size=64)
            row = __import__("json").loads(manifest.read_text(encoding="utf-8").splitlines()[0])
            self.assertTrue(row["authorization"])
            self.assertEqual(row["source_id"], "sample-1")
            with np.load(root / "out" / row["file"], allow_pickle=False) as data:
                self.assertEqual(data["style_rgb"].shape, (3, 64, 64))
                self.assertEqual(data["glyph_mask"].shape, (1, 64, 64))
                self.assertEqual(data["target_rgb"].shape, (3, 64, 64))
                self.assertTrue(np.isfinite(data["style_rgb"]).all())

    def test_requires_explicit_authorization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._fixture(root, authorization="false")
            with self.assertRaisesRegex(ValueError, "authorization=true"):
                prepare_pairs(root / "pairs.csv", root / "out", size=64)

    def test_requires_nonempty_source_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._fixture(root, source_id="")
            with self.assertRaisesRegex(ValueError, "non-empty source_id"):
                prepare_pairs(root / "pairs.csv", root / "out", size=64)

    def test_rejects_misaligned_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._fixture(root, mismatch=True)
            with self.assertRaisesRegex(ValueError, "dimensions must match"):
                prepare_pairs(root / "pairs.csv", root / "out", size=64)

    def test_rejects_invalid_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._fixture(root)
            with self.assertRaises(ValueError):
                prepare_pairs(root / "pairs.csv", root / "out", size=65)


if __name__ == "__main__":
    unittest.main()
