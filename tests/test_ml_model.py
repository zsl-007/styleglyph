import unittest
try:
    import torch
    from ml.model import StyleGlyphNet
except ImportError:
    torch = None

@unittest.skipIf(torch is None, "optional PyTorch dependency is not installed")
class ConditionalModelTests(unittest.TestCase):
    def test_forward_preserves_spatial_shape(self):
        model=StyleGlyphNet(base_channels=8).eval()
        with torch.inference_mode():
            result=model(torch.rand(2,3,64,64),torch.rand(2,1,64,64))
        self.assertEqual(tuple(result.shape),(2,3,64,64))
        self.assertGreaterEqual(float(result.min()),0)
        self.assertLessEqual(float(result.max()),1)

    def test_rejects_non_aligned_shapes(self):
        model=StyleGlyphNet(base_channels=8)
        with self.assertRaises(ValueError):
            model(torch.rand(1,3,65,64),torch.rand(1,1,65,64))

if __name__=="__main__": unittest.main()
