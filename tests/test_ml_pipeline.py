import tempfile
import unittest
from pathlib import Path
try:
    import torch
    from PIL import ImageFont
    from ml.synthetic_data import generate_dataset
    from ml.train import train
    from ml.inference import load_generator, render
    from ml.evaluate import evaluate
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
    def test_synthetic_train_checkpoint_and_offline_inference(self):
        font_path=find_test_font()
        if font_path is None:
            self.skipTest("No test font is installed on this runner")
        with tempfile.TemporaryDirectory() as tmp:
            manifest=generate_dataset(Path(tmp)/"data",[str(font_path)],count=5,size=64,seed=11)
            checkpoint=train(str(manifest),str(Path(tmp)/"model.pt"),epochs=1,batch_size=2,device="cpu",base_channels=8)
            self.assertTrue(checkpoint.is_file())
            self.assertTrue(checkpoint.with_suffix(".pt.json").is_file())
            model=load_generator(checkpoint,device="cpu")
            with torch.inference_mode():
                result=render(model,torch.rand(1,3,64,64),torch.rand(1,1,64,64))
            self.assertEqual(tuple(result.shape),(1,3,64,64))
            metrics=evaluate(checkpoint,str(manifest),device="cpu",batch_size=2)
            self.assertEqual(metrics["samples"],5)
            self.assertGreaterEqual(metrics["mae"],0)

if __name__=="__main__": unittest.main()
