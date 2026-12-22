import unittest
import numpy as np
from processing.style_features import extract_style_features
class StyleFeatureTests(unittest.TestCase):
 def test_extracts_feature_schema(self):
  image=np.full((80,160,3),245,dtype=np.uint8); image[25:55,30:130]=25
  f=extract_style_features(image)
  self.assertEqual(len(f.foreground_rgb),3); self.assertGreater(f.foreground_ratio,0); self.assertGreater(f.edge_density,0); self.assertGreater(f.stroke_width_px,0)
  self.assertEqual(len(f.grayscale_histogram),16); self.assertGreaterEqual(f.edge_transition_ratio,0)
  self.assertLessEqual(f.stroke_width_p10_px,f.stroke_width_p90_px)
 def test_rejects_invalid_input(self):
  with self.assertRaises(ValueError): extract_style_features(np.zeros((10,10),dtype=np.uint8))
if __name__=="__main__": unittest.main()
