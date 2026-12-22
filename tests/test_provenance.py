import tempfile, unittest
from pathlib import Path
from PIL import Image
from core.provenance import stamp_sample, write_audit_record
class ProvenanceTests(unittest.TestCase):
 def test_sample_stamp_preserves_dimensions(self):
  image=Image.new("RGB",(320,180),"white"); marked=stamp_sample(image)
  self.assertEqual(marked.size,image.size); self.assertNotEqual(list(marked.getdata()),list(image.getdata()))
 def test_audit_requires_marked_sample(self):
  with tempfile.TemporaryDirectory() as tmp:
   with self.assertRaises(ValueError): write_audit_record(Path(tmp)/"a.json",source_sha256="a",output_sha256="b",operation="preview",sample_marked=False)
if __name__=="__main__": unittest.main()
