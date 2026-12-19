import csv
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from final02 import protocol as P2
from final03 import protocol as P3
from scripts import reproduce as R


class ReproduceTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.out = Path(self.folder.name)/'run'

    def tearDown(self):
        self.folder.cleanup()

    def test_recorded_splits(self):
        paths = R.install_manifests(self.out)
        full, d2k = (json.loads(paths[n].read_text())['images'] for n in ('full', 'd2k'))
        count = lambda rows: {s: sum(r['split'] == s for r in rows) for s in ('train', 'val', 'test')}
        self.assertEqual(count(full), dict(train=12994, val=200, test=200))
        self.assertEqual(count(d2k), dict(train=2000, val=200, test=200))
        held = lambda rows: {(r['path'], r['split'], r['sha256']) for r in rows if r['split'] != 'train'}
        self.assertEqual(held(full), held(d2k))
        paths['full'].write_text('{}')
        with self.assertRaises(ValueError):
            R.install_manifests(self.out)

    def test_settings_match_the_protocols(self):
        plan, jobs = R.build(self.out)
        config = plan['models']['m1_s2445']['config']
        expected = dict(learning_rate=2e-4, sigma_min=.05, sigma_max=.4, bf16=True, image_size=128, base_channels=64,
                        batch_size=8, accumulation=4, seed=2445, max_steps=30000, checkpoint_every=500)
        self.assertEqual({k: config[k] for k in expected}, expected)
        self.assertEqual(config['final02']['ema_decay'], .999)
        for mid in P3.CORE+P3.SUPPLEMENTARY:
            spec = jobs['test_'+mid]['spec']
            self.assertEqual((spec['step'], spec['weights'], spec['limit'], spec['family']), (30000, 'ema', 200, 'standard'))
            self.assertEqual(jobs['test_'+mid]['depends_on'], ['train_'+mid])

    def test_selection_adds_training_first(self):
        _, jobs = R.build(self.out)
        self.assertEqual(R.select(jobs, ['test_m3_s2445', 'train_m3_s2445']), ['train_m3_s2445', 'test_m3_s2445'])
        self.assertEqual(len(R.select(jobs, ['core'])), 27)
        self.assertEqual(set(R.select(jobs, ['all'])), set(jobs))
        with self.assertRaises(SystemExit):
            R.select(jobs, ['missing'])

    def test_training_resumes_until_finished(self):
        plan, _ = R.build(self.out, smoke=True)
        model = plan['models']['m3_s2445']
        folder, calls = Path(model['folder']), []

        def fake(module, *arguments):
            calls.append('--resume' in arguments)
            folder.mkdir(parents=True, exist_ok=True)
            (folder/'latest.json').write_text(json.dumps(dict(step=3*len(calls))))
        with mock.patch.object(R, 'call', fake):
            R.train(model)
            R.train(model)
        self.assertEqual(calls, [False, True])

    def test_compare_uses_matching_published_rows(self):
        folder = self.out/'jobs/test_m3_s2445'
        folder.mkdir(parents=True)
        meta = dict(split='test', weights='ema', spec=dict(model='m3_s2445', step=30000, limit=200))
        (folder/'summary.json').write_text(json.dumps(meta))
        with (folder/'per_image.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['image', 'variant', 'sigma', 'psnr', 'lpips', 'dists'])
            writer.writerows([['a', 'direct', '0.2', 30, .1, .1], ['b', 'direct', '0.2', 32, .3, .1]])
        with mock.patch('builtins.print'):
            row, = R.compare(self.out)
        self.assertAlmostEqual(row['psnr'], 31)
        self.assertAlmostEqual(row['published_psnr'], 30.94, delta=.05)
        meta['spec']['limit'] = 8
        (folder/'summary.json').write_text(json.dumps(meta))
        with mock.patch('builtins.print'):
            self.assertEqual(R.compare(self.out), [])

    def test_compressed_splits_are_the_audited_files(self):
        data = gzip.decompress((R.ROOT/'manifests/imagenette_full.json.gz').read_bytes())
        self.assertEqual(hashlib.sha256(data).hexdigest(), P2.FULL_MANIFEST_SHA256)


if __name__ == '__main__':
    unittest.main()
