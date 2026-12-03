import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.bundle_results import bundle
from scripts.export_repository import export, verify


class HandoffTests(unittest.TestCase):
    def test_bundle_includes_diagnostics_but_not_weights_or_secrets(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)/'run'
            (run/'train').mkdir(parents=True)
            (run/'val/examples').mkdir(parents=True)
            (run/'run_status.json').write_text('{"state":"failed"}')
            (run/'train/latest.pt').write_bytes(b'not a real checkpoint')
            (run/'train/train.jsonl').write_text('{"step":1}\n')
            (run/'.env').write_text('TEST_FIXTURE=not_a_secret')
            (run/'val/examples/0000.png').write_bytes(b'example fixture')
            output = bundle(run, Path(temp)/'results.zip')
            with zipfile.ZipFile(output) as archive:
                self.assertIn('run_status.json', archive.namelist())
                self.assertIn('val/examples/0000.png', archive.namelist())
                self.assertNotIn('train/latest.pt', archive.namelist())
                self.assertNotIn('.env', archive.namelist())
                self.assertEqual(len(json.loads(archive.read('bundle_manifest.json'))['files']), 3)
            with self.assertRaises(FileExistsError):
                bundle(run, output)

    def test_bundle_rejects_external_symlink(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root/'run'
            run.mkdir()
            (root/'outside').write_text('fixture')
            (run/'console.log').symlink_to(root/'outside')
            with self.assertRaises(ValueError):
                bundle(run, root/'results.zip')

    def test_export_is_allowlisted_and_verifies_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'source'
            (root/'configs').mkdir(parents=True)
            (root/'docs/extracted').mkdir(parents=True)
            (root/'README.md').write_text('Project fixture')
            (root/'configs/pilot.json').write_text('{}')
            (root/'configs/private.local.json').write_text('{}')
            (root/'docs/extracted/lecture.txt').write_text('Excluded fixture')
            (root/'.env').write_text('Excluded fixture')
            (root/'slides.pdf').write_text('Excluded fixture')
            output = Path(temp)/'export'
            self.assertEqual(export(root, output), 2)
            self.assertEqual(verify(output), 2)
            self.assertFalse((output/'.env').exists())
            self.assertFalse((output/'configs/private.local.json').exists())
            (output/'README.md').write_text('Changed')
            with self.assertRaises(ValueError):
                verify(output)

    def test_export_rejects_extra_unreviewed_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'source'
            root.mkdir()
            (root/'README.md').write_text('Fixture')
            output = Path(temp)/'export'
            export(root, output)
            (output/'unexpected.txt').write_text('Fixture')
            with self.assertRaises(ValueError):
                verify(output)


if __name__ == '__main__':
    unittest.main()
