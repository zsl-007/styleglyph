import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import ImageFont
from ml.synthetic_data import generate_dataset

class SyntheticDataTests(unittest.TestCase):
    def test_generates_authorized_manifest_and_aligned_arrays(self):
        font_path = Path(ImageFont.__file__).parent / "fonts" / "DejaVuSans.ttf"
        if not font_path.is_file():
            self.skipTest("Pillow bundled DejaVuSans font is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            manifest = generate_dataset(tmp, [str(font_path)], count=2, size=64, seed=7)
            rows = [__import__("json").loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row["authorization"] is True for row in rows))
            with np.load(Path(tmp) / rows[0]["file"], allow_pickle=False) as data:
                self.assertEqual(data["style_rgb"].shape, (3, 64, 64))
                self.assertEqual(data["glyph_mask"].shape, (1, 64, 64))
                self.assertEqual(data["target_rgb"].shape, (3, 64, 64))
                self.assertTrue(np.isfinite(data["target_rgb"]).all())

    def test_rejects_missing_font(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                generate_dataset(tmp, [str(Path(tmp) / "missing.ttf")], count=1)

if __name__ == "__main__":
    unittest.main()
