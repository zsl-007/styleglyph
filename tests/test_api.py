import io
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from app import app

class ApiIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)
        image=Image.new("RGB",(240,120),"white")
        ImageDraw.Draw(image).rectangle((35,35,205,85),fill=(20,40,120))
        stream=io.BytesIO(); image.save(stream,format="PNG")
        self.image_bytes=stream.getvalue()
    def upload(self):
        return {"image":("sample.png",self.image_bytes,"image/png")}
    def test_home_exposes_optional_neural_generation_control(self):
        response=self.client.get("/")
        self.assertEqual(response.status_code,200)
        self.assertIn("运行本地实验模型",response.text)
        self.assertIn("/api/generate",response.text)

    def test_health(self):
        response=self.client.get("/api/health")
        self.assertEqual(response.status_code,200)
        self.assertIn(response.json()["runtime"],("cpu","cuda"))
        self.assertIn("model_ready",response.json())
        self.assertFalse(response.json()["checkpoint_available"])
    def test_analyze_endpoint(self):
        response=self.client.post("/api/analyze",files=self.upload(),data={"x":20,"y":20,"w":200,"h":80})
        self.assertEqual(response.status_code,200)
        self.assertIn("edge_density",response.json()["style"])
    def test_analyze_rejects_out_of_bounds_selection(self):
        response=self.client.post("/api/analyze",files=self.upload(),data={"x":200,"y":20,"w":80,"h":80})
        self.assertEqual(response.status_code,422)
    def test_structure_endpoint(self):
        response=self.client.post("/api/structure",files=self.upload(),data={"x":20,"y":20,"w":200,"h":80})
        self.assertEqual(response.status_code,200)
        self.assertIn("component_count",response.json()["structure"])
    def test_layout_endpoint(self):
        response=self.client.post("/api/layout",data={"text":"样稿测试","box_width":200,"box_height":80})
        self.assertEqual(response.status_code,200)
        self.assertTrue(response.json()["fits"])
    def test_generate_requires_local_checkpoint(self):
        import os
        from unittest.mock import patch
        with patch.dict(os.environ, {"STYLEGLYPH_CHECKPOINT": ""}):
            response=self.client.post("/api/generate",files=self.upload(),data={"target_text":"A","size":128})
        self.assertEqual(response.status_code,503)
        self.assertIn("checkpoint",response.json()["detail"].lower())

    def test_edit_export_is_marked_and_audited(self):
        response=self.client.post("/api/edit",files=self.upload(),data={"x":20,"y":20,"w":200,"h":80,"new_text":"设计预览"})
        self.assertEqual(response.status_code,200)
        data=response.json()
        self.assertTrue(data["sample_marked"])
        self.assertIn("foreground_rgb_euclidean_delta",data["evaluation"])
        audit=Path("static")/"outputs"/data["audit_url"].split("/")[-1]
        self.assertTrue(audit.is_file())

if __name__=="__main__": unittest.main()
