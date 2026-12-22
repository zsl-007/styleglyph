import io
import unittest
from pathlib import Path
from unittest.mock import patch
import os
import tempfile
import app as app_module

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from app import app


class ApiIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        image = Image.new("RGB", (240, 120), "white")
        ImageDraw.Draw(image).rectangle((35, 35, 205, 85), fill=(20, 40, 120))
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        self.image_bytes = stream.getvalue()

    def upload(self):
        return {"image": ("sample.png", self.image_bytes, "image/png")}

    def test_home_exposes_optional_neural_generation_control(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("运行本地实验模型", response.text)
        self.assertIn("/api/generate", response.text)

    def test_health(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json()["runtime"], ("cpu", "cuda"))
        self.assertIn("model_ready", response.json())
        self.assertFalse(response.json()["checkpoint_available"])

    def test_analyze_endpoint(self):
        response = self.client.post("/api/analyze", files=self.upload(),
                                    data={"x": 20, "y": 20, "w": 200, "h": 80})
        self.assertEqual(response.status_code, 200)
        self.assertIn("edge_density", response.json()["style"])

    def test_analyze_rejects_out_of_bounds_selection(self):
        response = self.client.post("/api/analyze", files=self.upload(),
                                    data={"x": 200, "y": 20, "w": 80, "h": 80})
        self.assertEqual(response.status_code, 422)

    def test_rejects_non_image_upload(self):
        response = self.client.post("/api/analyze",
            files={"image": ("not-image.png", b"not an image", "image/png")},
            data={"x": 0, "y": 0, "w": 10, "h": 10})
        self.assertEqual(response.status_code, 415)

    def test_rejects_upload_over_size_limit(self):
        response = self.client.post("/api/analyze",
            files={"image": ("large.png", b"x" * (12 * 1024 * 1024 + 1), "image/png")},
            data={"x": 0, "y": 0, "w": 10, "h": 10})
        self.assertEqual(response.status_code, 413)

    def test_structure_endpoint(self):
        response = self.client.post("/api/structure", files=self.upload(),
                                    data={"x": 20, "y": 20, "w": 200, "h": 80})
        self.assertEqual(response.status_code, 200)
        self.assertIn("component_count", response.json()["structure"])

    def test_layout_endpoint(self):
        response = self.client.post("/api/layout",
                                    data={"text": "样稿测试", "box_width": 200, "box_height": 80})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["fits"])

    def test_generate_rejects_invalid_size_before_checkpoint_lookup(self):
        with patch.dict(os.environ, {"STYLEGLYPH_CHECKPOINT": ""}):
            response = self.client.post("/api/generate", files=self.upload(),
                                        data={"target_text": "A", "size": 512})
        self.assertEqual(response.status_code, 422)

    def test_generate_requires_local_checkpoint(self):
        with patch.dict(os.environ, {"STYLEGLYPH_CHECKPOINT": ""}):
            response = self.client.post("/api/generate", files=self.upload(),
                                        data={"target_text": "A", "size": 128})
        self.assertEqual(response.status_code, 503)
        self.assertIn("checkpoint", response.json()["detail"].lower())

    def test_preview_artifact_failure_removes_orphan_image_and_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "preview_sample.png"
            audit = Path(directory) / "preview_audit.json"
            image = Image.new("RGBA", (80, 80), "white")
            with patch.object(app_module, "write_audit_record", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    app_module.save_preview_artifacts(image, output, audit,
                        source_sha256="0" * 64, operation="test_preview",
                        metadata={"test": True})
            self.assertFalse(output.exists())
            self.assertFalse(audit.exists())

    def test_edit_export_is_marked_and_audited(self):
        response = self.client.post("/api/edit", files=self.upload(),
            data={"x": 20, "y": 20, "w": 200, "h": 80, "new_text": "设计预览"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["sample_marked"])
        self.assertIn("foreground_rgb_euclidean_delta", data["evaluation"])
        output = Path("static") / "outputs" / data["output_url"].split("/")[-1]
        audit = Path("static") / "outputs" / data["audit_url"].split("/")[-1]
        try:
            self.assertTrue(output.is_file())
            self.assertTrue(audit.is_file())
            self.assertIn("output_sha256", __import__("json").loads(audit.read_text(encoding="utf-8")))
        finally:
            output.unlink(missing_ok=True)
            audit.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
