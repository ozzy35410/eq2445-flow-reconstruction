import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from final03 import protocol as P

ROOT = Path(__file__).resolve().parents[1]
HAS_RUNTIME = all(importlib.util.find_spec(n) is not None for n in ('torch', 'flow_matching'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pixel_hash(path):
    with Image.open(path) as image:
        rgb = image.convert('RGB')
        return hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()


def tiny_manifest(root, train=8, val=2, test=2):
    rows = []
    for i in range(train+val+test):
        rel = 'train/c%d/img_%02d.JPEG' % (i % 2, i)
        path = root/rel
        path.parent.mkdir(parents=True, exist_ok=True)
        base = np.random.RandomState(i).randint(0, 255, size=(4, 4, 3)).astype(np.uint8)
        Image.fromarray(np.kron(base, np.ones((10, 10, 1), dtype=np.uint8))).save(path, quality=95)
        split = 'train' if i < train else 'val' if i < train+val else 'test'
        rows.append(dict(path=rel, group=rel, split=split, sha256=sha(path), pixel_sha256=pixel_hash(path)))
    return dict(version=1, images=rows)


def fake_final02(models, folder_of=lambda mid: '/k/runs/final02/training/'+mid):
    plan = dict(evaluation_source_sha256=P.FROZEN['final02'], datasets=dict(full=dict(manifest='/k/manifest.json')),
                models={mid: dict(id=mid, method=mid.split('_')[0], seed=int(mid.rsplit('_s', 1)[1]),
                                  image_size=256 if '256px' in mid else 128, folder=folder_of(mid)) for mid in models})
    status = dict(state='completed', jobs={'train_'+mid: dict(state='completed', outputs={'step_030000.pt': 'h_'+mid})
                                           for mid in models})
    return plan, status


class Final03PlanTests(unittest.TestCase):
    def test_plan_is_frozen_core_first_and_json_stable(self):
        plan = P.build_plan('/k/runs/final03', *fake_final02(P.CORE+P.SUPPLEMENTARY))
        self.assertEqual([j['model'] for j in plan['jobs']], list(P.CORE+P.SUPPLEMENTARY))
        self.assertEqual(plan['counts'], dict(core=9, supplementary=4))
        for job in plan['jobs']:
            self.assertEqual({k: job['spec'][k] for k in ('step', 'weights', 'family', 'limit')},
                             dict(step=30000, weights='ema', family='standard', limit=200))
            self.assertEqual(job['spec']['examples'], job['model'].endswith('_s2445'))
            self.assertTrue(plan['models'][job['model']]['checkpoint'].endswith('/step_030000.pt'))
        self.assertEqual(plan, json.loads(json.dumps(plan)))          # what plan.json reads back as
        self.assertEqual(plan['split'], 'test')

    def test_untrained_model_is_refused(self):
        plan, status = fake_final02(P.CORE)
        status['jobs']['train_m1_s2446']['state'] = 'failed'
        with self.assertRaises(ValueError):
            P.build_plan('/k/runs/final03', plan, status, P.CORE)

    def test_protocol_document_lists_every_table_row(self):
        text = (ROOT/P.PROTOCOL_DOCUMENT).read_text()
        for variants in P.TABLE_ROWS.values():
            for variant in variants:
                self.assertIn('`%s`' % variant, text)
        self.assertIn('EMA', text)


@unittest.skipUnless(HAS_RUNTIME, 'requires torch and flow_matching')
class Final03RuntimeTests(unittest.TestCase):
    """A tiny Final02 run on CPU, then the real Final03 controller: interruption, hard kill, resume, one-shot guard."""

    @classmethod
    def setUpClass(cls):
        import torch
        from final02 import protocol as P2
        cls.temp = tempfile.TemporaryDirectory()
        root = cls.root = Path(cls.temp.name)
        manifest = tiny_manifest(root/'data')
        cls.manifest = root/'manifest.json'
        cls.manifest.write_text(json.dumps(manifest))
        cls.test_paths = [r['path'] for r in manifest['images'] if r['split'] == 'test']
        cls.f2 = root/'runs/final02'
        models, outputs = {}, {}
        for mid, method in (('m1_s2445', 'm1'), ('m3_s2445', 'm3')):
            folder = cls.f2/'training'/mid
            cfg = dict(data_root=str(root/'data'), manifest=str(cls.manifest), image_size=16, base_channels=8, batch_size=2,
                       accumulation=2, learning_rate=1e-3, sigma_min=.05, sigma_max=.4, device='cpu', bf16=False, seed=7,
                       max_steps=4, max_seconds=600, checkpoint_every=2,
                       final02=dict(objective=P2.METHODS[method], levels=2, zero_probability=.5, cache=True, ema_decay=.9,
                                    keep_steps=[2, 4]))
            path = root/(mid+'.json')
            path.write_text(json.dumps(cfg))
            result = subprocess.run([sys.executable, '-m', 'final02.train', '--config', str(path), '--out', str(folder)],
                                    cwd=ROOT, capture_output=True, text=True, timeout=600)
            assert result.returncode == 0, result.stderr[-3000:]
            state = torch.load(folder/'latest.pt', weights_only=True)
            state['step'] = 30000                     # relabel the tiny checkpoint as the frozen 30k step
            torch.save(state, folder/'step_030000.pt')
            models[mid] = dict(id=mid, method=method, seed=2445, image_size=16, folder=str(folder))
            outputs[mid] = sha(folder/'step_030000.pt')
        plan = dict(evaluation_source_sha256=P.FROZEN['final02'], models=models,
                    datasets=dict(full=dict(manifest=str(cls.manifest))))
        status = dict(state='completed', jobs={'train_'+m: dict(state='completed', outputs={'step_030000.pt': h})
                                               for m, h in outputs.items()})
        (cls.f2/'plan.json').write_text(json.dumps(plan))
        (cls.f2/'status.json').write_text(json.dumps(status))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_main(self, out, *extra, interrupt_at=None):
        from final03 import campaign as C
        launched = []
        original = C.run_command

        def fake(command, log, deadline):
            module = command[command.index('-m')+1]
            if module != 'final03.evaluate':
                target = Path(command[command.index('--output')+1])
                target.write_text(json.dumps(dict(gpu='cpu test', packages={}, failures=0, errors=0)))
                return
            launched.append(Path(command[command.index('--out')+1]).name)
            if interrupt_at is not None and len(launched) == interrupt_at:
                raise KeyboardInterrupt
            return original(command+['--device', 'cpu', '--psnr-only'], log, deadline)

        with mock.patch.object(C, 'run_command', fake), mock.patch.object(C, 'checks', lambda: dict(test=True)), \
                mock.patch.object(C, 'MODELS', ('m1_s2445', 'm3_s2445')), mock.patch.object(C, 'LIMIT', 2), \
                mock.patch.object(P, 'FULL_MANIFEST_SHA256', sha(self.manifest)):
            code = C.main(['--out', str(out), '--final02', str(self.f2), '--max-minutes', '30', *extra])
        return code, launched

    def test_interrupt_kill_resume_and_one_shot_guard(self):
        out = self.root/'runs/final03'
        code, launched = self.run_main(out, interrupt_at=2)
        self.assertEqual((code, launched), (1, ['test_m1_s2445', 'test_m3_s2445']))
        self.assertTrue((self.root/'runs'/P.MARKER).exists())
        status = json.loads((out/'status.json').read_text())
        self.assertEqual(status['jobs']['test_m1_s2445']['state'], 'completed')
        status['state'] = 'running'                               # what a killed server leaves behind
        status['jobs']['test_m3_s2445'] = dict(state='running', started_utc='x')
        (out/'status.json').write_text(json.dumps(status))
        code, launched = self.run_main(out, '--resume')
        self.assertEqual((code, launched), (0, ['test_m3_s2445']))   # the completed job is validated, not rerun
        for mid in ('m1_s2445', 'm3_s2445'):
            summary = json.loads((out/'jobs'/('test_'+mid)/'summary.json').read_text())
            self.assertEqual((summary['split'], summary['final_test_used']), ('test', True))
            self.assertEqual(sorted(summary['images']), sorted(self.test_paths))
            self.assertEqual(summary['evaluation_source_sha256'], P.FROZEN['final02'])
        direct = json.loads((out/'jobs/test_m3_s2445/summary.json').read_text())
        self.assertEqual({r['variant'] for r in direct['results']}, {'direct'})
        self.assertTrue((self.root/'runs/final03_results.zip').exists())
        with self.assertRaises(ValueError):                       # a second fresh start is refused
            self.run_main(self.root/'runs/final03_again')
        with (self.f2/'training/m1_s2445/step_030000.pt').open('ab') as stream:
            stream.write(b'0')
        try:
            with self.assertRaises(ValueError):                   # a changed checkpoint is refused on resume
                self.run_main(out, '--resume')
        finally:
            with (self.f2/'training/m1_s2445/step_030000.pt').open('rb+') as stream:
                stream.truncate(stream.seek(0, 2)-1)

    def test_evaluation_refuses_other_settings(self):
        from final03.evaluate import TestEvaluation
        for spec in (dict(family='deep', weights='ema'), dict(family='standard', weights='raw')):
            with self.assertRaises(ValueError):
                TestEvaluation(dict(spec, model='m1_s2445', step=30000, limit=2), self.root/'unused')


if __name__ == '__main__':
    unittest.main()
