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
  self.assertEqual(f.mask_quality,"ok")
 def test_binary_black_white_mask_does_not_collapse(self):
  image=np.full((180,320,3),255,dtype=np.uint8)
  image[35:145,40:280]=0
  f=extract_style_features(image)
  self.assertGreater(f.foreground_ratio,0.15)
  self.assertLess(f.foreground_ratio,0.9)
  self.assertGreater(f.stroke_width_px,0)
 def test_colored_background_dark_foreground(self):
  image=np.full((120,220,3),(252,190,15),dtype=np.uint8)
  image[35:85,55:165]=(3,5,4)
  f=extract_style_features(image)
  self.assertGreater(f.foreground_ratio,0.05)
  self.assertLess(f.foreground_ratio,0.7)
  self.assertLess(max(f.foreground_rgb),30)
 def test_rejects_invalid_input(self):
  with self.assertRaises(ValueError): extract_style_features(np.zeros((10,10),dtype=np.uint8))

if __name__=="__main__": unittest.main()
