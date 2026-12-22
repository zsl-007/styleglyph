import os
import tempfile
import unittest
from pathlib import Path
from scripts.cleanup_outputs import eligible_previews

class CleanupOutputsTests(unittest.TestCase):
    def test_only_old_previews_with_audit_are_eligible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            preview = root / "abc_sample.png"
            audit = root / "abc_audit.json"
            orphan = root / "orphan_sample.png"
            recent = root / "recent_generated_sample.png"
            for path in (preview, audit, orphan, recent):
                path.write_bytes(b"test")
            old = 1_600_000_000
            os.utime(preview, (old, old))
            os.utime(audit, (old, old))
            os.utime(orphan, (old, old))
            self.assertEqual(eligible_previews(root, 30, now=1_700_000_000), [preview])

    def test_rejects_non_positive_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                eligible_previews(Path(tmp), 0)

if __name__ == "__main__":
    unittest.main()
