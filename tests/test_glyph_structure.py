import unittest
import numpy as np
from processing.glyph_structure import analyze_glyph_structure
class GlyphStructureTests(unittest.TestCase):
 def test_extracts_components_and_projections(self):
  image=np.full((60,100,3),255,dtype=np.uint8)
  image[15:45,15:22]=0; image[15:22,15:35]=0
  result=analyze_glyph_structure(image)
  self.assertGreaterEqual(result["component_count"],1)
  self.assertEqual(len(result["horizontal_projection"]),60)
  self.assertEqual(len(result["vertical_projection"]),100)
  self.assertIsNotNone(result["bounding_box"])
 def test_rejects_invalid_input(self):
  with self.assertRaises(ValueError): analyze_glyph_structure(np.zeros((8,8),dtype=np.uint8))
if __name__=="__main__": unittest.main()
