import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from scripts.bundle_results import bundle
from scripts.run_pilot import config_for_run
import zipfile


class ContinuationTests(unittest.TestCase):
    def test_resume_preserves_saved_model_data_and_optimizer_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            checkpoint=root/'latest.pt'
            checkpoint.touch()
            original=dict(max_steps=100, max_seconds=1800, data_root='/saved/images',
                          manifest='/saved/splits.json', base_channels=32, batch_size=8,
                          accumulation=4, checkpoint_every=25, keep_every=100, seed=2445,
                          learning_rate=.0002, device='cuda', bf16=True)
            (root/'config.json').write_text(json.dumps(original))
            args=SimpleNamespace(resume=checkpoint,max_steps=2000)
            actual=config_for_run(args)
            self.assertEqual(actual['max_steps'],2000)
            self.assertEqual({k:v for k,v in actual.items() if k!='max_steps'},
                             {k:v for k,v in original.items() if k!='max_steps'})
            self.assertEqual(json.loads((root/'config.json').read_text()),original)

    def test_missing_resume_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                config_for_run(SimpleNamespace(resume=Path(temp)/'missing.pt',max_steps=2000))

    def test_result_bundle_keeps_both_validation_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run'
            (root/'val').mkdir(parents=True)
            (root/'reference_val').mkdir()
            (root/'resume.json').write_text('{"checkpoint_sha256":"test-fixture"}')
            (root/'val/summary.json').write_text('{"checkpoint_step":2000}')
            (root/'reference_val/summary.json').write_text('{"checkpoint_step":100}')
            archive=bundle(root,Path(temp)/'results.zip')
            with zipfile.ZipFile(archive) as stream:
                self.assertIn('reference_val/summary.json',stream.namelist())
                self.assertIn('val/summary.json',stream.namelist())
                self.assertIn('resume.json',stream.namelist())


if __name__=='__main__':
    unittest.main()
