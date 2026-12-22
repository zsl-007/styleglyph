import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
    from ml.dataset import PairedGlyphDataset
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional PyTorch dependency is not installed")
class PairedDatasetTests(unittest.TestCase):
    def _manifest(self, root, record):
        path = root / "manifest.jsonl"
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        return path

    def test_requires_source_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "source_id"):
                PairedGlyphDataset(self._manifest(Path(tmp), {"file": "x.npz", "authorization": True}))

    def test_rejects_empty_source_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "non-empty string"):
                PairedGlyphDataset(self._manifest(Path(tmp), {"file": "x.npz", "authorization": True, "source_id": " "}))

    def test_rejects_non_string_source_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "non-empty string"):
                PairedGlyphDataset(self._manifest(Path(tmp), {"file": "x.npz", "authorization": True, "source_id": 42}))

    def test_rejects_unauthorized_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "not authorized"):
                PairedGlyphDataset(self._manifest(Path(tmp), {"file": "x.npz", "authorization": False, "source_id": "s1"}))

    def test_rejects_malformed_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.jsonl"
            path.write_text("{bad json}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "valid JSON"):
                PairedGlyphDataset(path)

    def test_rejects_non_object_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.jsonl"
            path.write_text('["not", "an", "object"]\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON object"):
                PairedGlyphDataset(path)

    def test_rejects_absolute_sample_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "relative path"):
                PairedGlyphDataset(self._manifest(root, {"file": str((root / "x.npz").resolve()), "authorization": True, "source_id": "s1"}))

    def test_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            dataset = PairedGlyphDataset(self._manifest(root, {"file": "../escape.npz", "authorization": True, "source_id": "s1"}))
            with self.assertRaisesRegex(ValueError, "inside dataset"):
                dataset[0]

    def test_rejects_symlink_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "dataset"
            root.mkdir()
            outside = base / "outside.npz"
            np.savez_compressed(outside,
                style_rgb=np.zeros((3, 64, 64), dtype=np.float32),
                glyph_mask=np.zeros((1, 64, 64), dtype=np.float32),
                target_rgb=np.ones((3, 64, 64), dtype=np.float32))
            link = root / "linked.npz"
            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are unavailable on this runner")
            dataset = PairedGlyphDataset(self._manifest(root, {"file": "linked.npz", "authorization": True, "source_id": "s1"}))
            with self.assertRaisesRegex(ValueError, "inside dataset"):
                dataset[0]

    def test_rejects_unexpected_npz_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez_compressed(root / "pair.npz",
                style_rgb=np.zeros((3, 64, 64), dtype=np.float32),
                glyph_mask=np.zeros((1, 64, 64), dtype=np.float32),
                target_rgb=np.ones((3, 64, 64), dtype=np.float32),
                unexpected=np.zeros((1,), dtype=np.float32))
            dataset = PairedGlyphDataset(self._manifest(root, {"file": "pair.npz", "authorization": True, "source_id": "design-1"}))
            with self.assertRaisesRegex(ValueError, "exactly the required arrays"):
                dataset[0]

    def test_loads_valid_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez_compressed(root / "pair.npz",
                style_rgb=np.zeros((3, 64, 64), dtype=np.float32),
                glyph_mask=np.zeros((1, 64, 64), dtype=np.float32),
                target_rgb=np.ones((3, 64, 64), dtype=np.float32))
            dataset = PairedGlyphDataset(self._manifest(root, {"file": "pair.npz", "authorization": True, "source_id": "design-1"}))
            sample = dataset[0]
            self.assertEqual(tuple(sample["style_rgb"].shape), (3, 64, 64))
            self.assertTrue(torch.isfinite(sample["target_rgb"]).all())


if __name__ == "__main__":
    unittest.main()
