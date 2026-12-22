import unittest
import numpy as np
from processing.style_features import extract_style_features
from processing.evaluation import compare_style_features

class StyleEvaluationTests(unittest.TestCase):
 def test_reports_transparent_deltas(self):
  ref=np.full((90,180,3),255,dtype=np.uint8); ref[25:65,35:145]=20
  cand=np.full((90,180,3),255,dtype=np.uint8); cand[30:60,40:140]=30
  result=compare_style_features(extract_style_features(ref),extract_style_features(cand))
  self.assertGreater(result["foreground_rgb_euclidean_delta"],0)
  self.assertIsNotNone(result["stroke_width_ratio_candidate_to_reference"])
  self.assertIn("not a perceptual similarity score",result["interpretation"])

if __name__=="__main__": unittest.main()
