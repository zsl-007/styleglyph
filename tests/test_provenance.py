import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from core.provenance import stamp_sample, write_audit_record, verify_sample_stamp, sha256_file


class ProvenanceTests(unittest.TestCase):
    def test_sample_stamp_preserves_dimensions_and_verifies(self):
        image = Image.new("RGB", (640, 360), "white")
        marked = stamp_sample(image)
        self.assertEqual(marked.size, image.size)
        self.assertNotEqual(list(marked.getdata()), list(image.getdata()))
        self.assertTrue(verify_sample_stamp(marked))

    def test_stamp_avoids_selected_corner_when_possible(self):
        image = Image.new("RGB", (640, 360), "white")
        marked = stamp_sample(image, avoid_box=(430, 240, 190, 100))
        self.assertTrue(verify_sample_stamp(marked))
        self.assertEqual(marked.size, image.size)

    def test_audit_hashes_and_requires_visible_mark(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "sample.png"
            audit = Path(tmp) / "audit.json"
            stamp_sample(Image.new("RGB", (640, 360), "white")).save(output)
            record = write_audit_record(audit, source_sha256="source-hash",
                output_path=output, operation="marked_design_preview",
                metadata={"target_text": "demo", "output_size": 128})
            self.assertEqual(record["schema"], "styleglyph.audit.v4")
            self.assertEqual(record["output_sha256"], sha256_file(output))
            stored = json.loads(audit.read_text(encoding="utf-8"))
            self.assertTrue(stored["stamp_verified"])
            self.assertEqual(stored["metadata"]["target_text"], "demo")
            self.assertEqual(stored["metadata"]["output_size"], 128)

    def test_audit_rejects_unmarked_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "plain.png"
            Image.new("RGB", (640, 360), "white").save(output)
            with self.assertRaises(ValueError):
                write_audit_record(Path(tmp) / "audit.json", source_sha256="x",
                    output_path=output, operation="test")


if __name__ == "__main__":
    unittest.main()
