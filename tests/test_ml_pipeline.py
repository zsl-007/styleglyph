import tempfile
import unittest
import io
import os
import json
import hashlib
from pathlib import Path
from unittest.mock import patch
try:
    import torch
    from PIL import Image, ImageFont
    from ml.synthetic_data import generate_dataset
    from ml.train import train, grouped_split_indices
    from ml.inference import load_generator, render
    from ml.evaluate import evaluate
    from ml.benchmark import benchmark
except ImportError:
    torch=None

def find_test_font():
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        Path(ImageFont.__file__).parent / "fonts" / "DejaVuSans.ttf",
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
    ]
    return next((path for path in candidates if path.is_file()), None)

@unittest.skipIf(torch is None,"optional PyTorch dependency is not installed")
class ConditionalPipelineTests(unittest.TestCase):
    def test_grouped_split_keeps_sources_disjoint_and_deterministic(self):
        records = [
            {"file": "a1.npz", "source_id": "source-a"},
            {"file": "a2.npz", "source_id": "source-a"},
            {"file": "b1.npz", "source_id": "source-b"},
            {"file": "c1.npz", "source_id": "source-c"},
            {"file": "d1.npz", "source_id": "source-d"},
        ]
        train_ids, val_ids = grouped_split_indices(records, 0.25)
        self.assertEqual((train_ids, val_ids), grouped_split_indices(records, 0.25))
        train_sources = {records[i]["source_id"] for i in train_ids}
        val_sources = {records[i]["source_id"] for i in val_ids}
        self.assertTrue(train_sources.isdisjoint(val_sources))
        self.assertEqual(set(train_ids) | set(val_ids), set(range(len(records))))

    def test_training_rejects_single_source_group(self):
        with self.assertRaisesRegex(ValueError, "distinct source_id"):
            grouped_split_indices([{"file": "a", "source_id": "same"},
                                   {"file": "b", "source_id": "same"}])

    def test_training_rejects_invalid_hyperparameters_before_reading_manifest(self):
        for kwargs, message in [
            ({"learning_rate": 0}, "learning_rate"),
            ({"learning_rate": float("nan")}, "learning_rate"),
            ({"base_channels": 7}, "base_channels"),
            ({"base_channels": 264}, "base_channels"),
            ({"validation_fraction": 0.5}, "validation_fraction"),
        ]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, message):
                    train("missing-manifest.jsonl", "unused.pt", **kwargs)


    def test_atomic_checkpoint_save_preserves_previous_file_on_failure(self):
        from ml.train import _atomic_torch_save, _atomic_write_text
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / 'model.pt'
            checkpoint.write_bytes(b'previous-checkpoint')
            with patch('ml.train.torch.save', side_effect=OSError('disk full')):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    _atomic_torch_save({'model': {}}, checkpoint)
            self.assertEqual(checkpoint.read_bytes(), b'previous-checkpoint')
            self.assertEqual(list(Path(tmp).iterdir()), [checkpoint])

            report = Path(tmp) / 'model.pt.json'
            report.write_text('previous-report', encoding='utf-8')
            with patch.object(Path, 'write_text', side_effect=OSError('disk full')):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    _atomic_write_text('new-report', report)
            self.assertEqual(report.read_text(encoding='utf-8'), 'previous-report')
            self.assertEqual(set(Path(tmp).iterdir()), {checkpoint, report})

    def test_checkpoint_loader_rejects_malformed_metadata_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            cases = [
                ([], "payload must be a dictionary"),
                ({"schema": "wrong"}, "Unsupported checkpoint schema"),
                ({"schema": "styleglyph.checkpoint.v1", "model_config": []},
                 "model_config must be a dictionary"),
                ({"schema": "styleglyph.checkpoint.v1",
                  "model_config": {"base_channels": 7}, "model": {"x": torch.tensor(1)}},
                 "base_channels"),
                ({"schema": "styleglyph.checkpoint.v1",
                  "model_config": {"base_channels": 8}, "model": []},
                 "state dictionary"),
            ]
            for index, (payload, message) in enumerate(cases):
                with self.subTest(index=index):
                    path = Path(tmp) / f"invalid-{index}.pt"
                    torch.save(payload, path)
                    with self.assertRaisesRegex(ValueError, message):
                        load_generator(path, device="cpu")

    def test_benchmark_rejects_invalid_parameters_before_loading_checkpoint(self):
        with self.assertRaisesRegex(ValueError,"iterations must be positive"):
            benchmark("not-needed.pt",iterations=0)
        with self.assertRaisesRegex(ValueError,"batch sizes"):
            benchmark("not-needed.pt",batches=())

    def test_synthetic_train_checkpoint_and_offline_inference(self):
        font_path=find_test_font()
        if font_path is None:
            self.skipTest("No test font is installed on this runner")
        with tempfile.TemporaryDirectory() as tmp:
            train_manifest=generate_dataset(Path(tmp)/"train-data",[str(font_path)],count=5,size=64,seed=11)
            heldout_manifest=generate_dataset(Path(tmp)/"heldout-data",[str(font_path)],count=3,size=64,seed=991)
            records=[json.loads(line) for line in train_manifest.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len({r["source_id"] for r in records}),5)
            checkpoint=train(str(train_manifest),str(Path(tmp)/"model.pt"),epochs=1,batch_size=2,device="cpu",base_channels=8)
            self.assertTrue(checkpoint.is_file())
            self.assertTrue(checkpoint.with_suffix(".pt.json").is_file())
            report=json.loads(checkpoint.with_suffix(".pt.json").read_text(encoding="utf-8"))
            self.assertEqual(report["split_strategy"],"source_id_group_holdout")
            self.assertGreater(report["train_source_groups"],0)
            self.assertGreater(report["validation_source_groups"],0)
            self.assertEqual(report["training_manifest_sha256"],hashlib.sha256(train_manifest.read_bytes()).hexdigest())
            model=load_generator(checkpoint,device="cpu")
            with torch.inference_mode():
                result=render(model,torch.rand(1,3,64,64),torch.rand(1,1,64,64))
            self.assertEqual(tuple(result.shape),(1,3,64,64))
            with self.assertRaisesRegex(ValueError,"training manifest"):
                evaluate(checkpoint,str(train_manifest),device="cpu",batch_size=2)
            heldout_records=[json.loads(line) for line in heldout_manifest.read_text(encoding="utf-8").splitlines()]
            heldout_records[0]["source_id"]=records[0]["source_id"]
            overlap_manifest=heldout_manifest.parent/"overlap.jsonl"
            overlap_manifest.write_text("".join(json.dumps(row)+"\n" for row in heldout_records),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"overlaps training data"):
                evaluate(checkpoint,str(overlap_manifest),device="cpu",batch_size=2)
            metrics=evaluate(checkpoint,str(heldout_manifest),device="cpu",batch_size=2)
            self.assertEqual(metrics["samples"],3)
            self.assertEqual(metrics["source_groups"],3)
            self.assertGreaterEqual(metrics["mae"],0)
            self.assertEqual(metrics["checkpoint_sha256"],hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            self.assertEqual(metrics["manifest_sha256"],hashlib.sha256(heldout_manifest.read_bytes()).hexdigest())
            self.assertEqual(metrics["device"],"cpu")
            from fastapi.testclient import TestClient
            from app import app
            image=Image.new("RGB",(96,96),"white")
            stream=io.BytesIO()
            image.save(stream,format="PNG")
            with patch.dict(os.environ,{"STYLEGLYPH_CHECKPOINT":str(checkpoint)}):
                response=TestClient(app).post("/api/generate",
                    files={"image":("style.png",stream.getvalue(),"image/png")},
                    data={"target_text":"A","size":128,"x":8,"y":8,"w":80,"h":80})
            self.assertEqual(response.status_code,200,response.text)
            self.assertTrue(response.json()["sample_marked"])
            audit_path=Path("static")/"outputs"/response.json()["audit_url"].split("/")[-1]
            self.assertTrue(audit_path.is_file())
            audit=json.loads(audit_path.read_text(encoding="utf-8"))
            self.assertEqual(audit["operation"],"neural_marked_design_preview")
            self.assertEqual(audit["metadata"]["target_text"],"A")
            self.assertEqual(audit["metadata"]["output_size"],128)
            self.assertEqual(audit["metadata"]["device"],"cpu")
            self.assertEqual(len(audit["metadata"]["checkpoint_sha256"]),64)
            self.assertEqual(audit["metadata"]["style_reference_selection"],{"x":8,"y":8,"width":80,"height":80})
            Path(response.json()["output_url"].lstrip("/")).unlink(missing_ok=True)
            Path(response.json()["audit_url"].lstrip("/")).unlink(missing_ok=True)

if __name__=="__main__": unittest.main()
