import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile

import numpy as np
from PIL import Image

from final02 import protocol as P
from final02.data import subset_manifest, nearest_pairs
from final02.report import package

ROOT = Path(__file__).resolve().parents[1]
HAS_RUNTIME = all(importlib.util.find_spec(n) is not None for n in ('torch', 'flow_matching'))
BASE = dict(data_root='/d', manifest='/m.json', image_size=64, base_channels=32, batch_size=8, accumulation=4,
            learning_rate=2e-4, max_steps=10, max_seconds=60, checkpoint_every=5, keep_every=5, seed=1,
            sigma_min=.05, sigma_max=.4, device='cuda', bf16=True)


def pixel_hash(path):
    with Image.open(path) as image:
        rgb = image.convert('RGB')
        return hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_image(path, seed, size=40):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)
    base = rng.randint(0, 255, size=(4, 4, 3)).astype(np.uint8)
    Image.fromarray(np.kron(base, np.ones((size//4, size//4, 1), dtype=np.uint8))).save(path, quality=95)


def tiny_full(root, train=8, val=2, test=2):
    """Full-pool style manifest: paths under train/<class>/, original-style manifest without the prefix."""
    full, original = [], []
    for i in range(train+val+test):
        rel = 'c%d/img_%02d.JPEG' % (i % 2, i)
        write_image(root/'train'/rel, i)
        split = 'train' if i < train else 'val' if i < train+val else 'test'
        row = dict(path='train/'+rel, group='train/'+rel, split=split, sha256=sha(root/'train'/rel),
                   pixel_sha256=pixel_hash(root/'train'/rel))
        full.append(row)
        if split != 'train' or i < train//2:
            original.append(dict(row, path=rel, group=rel))
    return dict(version=1, images=full), dict(version=1, images=original)


class Final02PlanTests(unittest.TestCase):
    def setUp(self):
        self.plan = P.build_plan('/p', '/p/runs/final02', BASE, '/p/runs/final01/datasets/full/manifest.json')

    def test_plan_covers_questions_and_puts_r1_to_r3_first(self):
        ids = [j['id'] for j in self.plan['jobs']]
        self.assertEqual(ids[:3], ['prepare_data', 'calibration', 'train_m1_s2445'])
        self.assertEqual(set(self.plan['question_coverage']), set(P.QUESTIONS))
        trains = [i for i in ids if i.startswith('train_')]
        self.assertEqual(trains[:3], ['train_m1_s2445', 'train_m3_s2445', 'train_m2j_s2445'])
        self.assertEqual(len(trains), 15)
        self.assertEqual(trains[-3:], ['train_m1_256px_s2445', 'train_m3_256px_s2445', 'train_m2j_256px_s2445'])
        # R1-R3 are fully evaluated (EMA and raw) before the seed repeats start.
        first_seed = ids.index('train_m1_s2446')
        for mid in ('m1_s2445', 'm3_s2445', 'm2j_s2445'):
            for weights in ('ema', 'raw'):
                self.assertLess(ids.index('eval_%s_%s' % (mid, weights)), first_seed)

    def test_every_evaluation_depends_on_its_training_and_uses_a_kept_checkpoint(self):
        for job in self.plan['jobs']:
            spec = job['spec']
            if job['kind'] == 'evaluate' and spec['family'] != 'calibration':
                self.assertEqual(job['depends_on'], ['train_'+spec['model']])
                self.assertIn(spec['step'], P.KEEP_STEPS)
                self.assertIn(spec['weights'], ('ema', 'raw'))
            self.assertNotIn('test', json.dumps(spec).replace('latest', ''))

    def test_training_configurations(self):
        models = self.plan['models']
        self.assertEqual(models['m1_s2445']['config']['final02']['objective'], {'source': 'latent'})
        self.assertEqual(models['m2j_s2445']['config']['final02']['objective'], {'source': 'observed', 'tau': .1})
        self.assertEqual(models['m3_s2445']['config']['final02']['objective'], {'task': 'direct'})
        self.assertEqual(models['m1_b32_s2445']['config']['base_channels'], 32)
        self.assertTrue(models['m1_d2k_s2445']['config']['manifest'].endswith('datasets/d2k/manifest.json'))
        big = models['m1_256px_s2445']['config']
        self.assertEqual((big['image_size'], big['final02']['levels'], big['batch_size']*big['accumulation']), (256, 4, 32))
        for m in models.values():
            cfg = m['config']
            self.assertEqual(cfg['final02']['zero_probability'], .1)
            self.assertEqual(cfg['final02']['keep_steps'][-1], cfg['max_steps'])
            self.assertEqual(cfg['batch_size']*cfg['accumulation'], 32)

    def test_ema_warmup(self):
        self.assertAlmostEqual(P.ema_decay(0), .1)
        self.assertEqual(P.ema_decay(100000), P.EMA_DECAY)


class Final02DataTests(unittest.TestCase):
    def test_subset_keeps_held_out_rows_and_original_training_identities(self):
        with tempfile.TemporaryDirectory() as temp:
            full, original = tiny_full(Path(temp))
            subset = subset_manifest(full, original)
            held = [r for r in full['images'] if r['split'] != 'train']
            self.assertEqual([r for r in subset['images'] if r['split'] != 'train'], sorted(held, key=lambda r: r['path']))
            self.assertEqual(sorted(r['path'] for r in subset['images'] if r['split'] == 'train'),
                             sorted('train/'+r['path'] for r in original['images'] if r['split'] == 'train'))
            original['images'].append(dict(original['images'][0], path='c9/missing.JPEG', group='c9/missing.JPEG',
                                           pixel_sha256='x'))
            with self.assertRaises(ValueError):
                subset_manifest(full, original)

    def test_nearest_pairs_finds_a_planted_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            full, _ = tiny_full(root)
            held = [r for r in full['images'] if r['split'] == 'val'][0]
            copy = root/'train/c0/copy.JPEG'
            with Image.open(root/held['path']) as image:
                image.crop((1, 1, 39, 39)).resize((40, 40)).save(copy, quality=90)
            full['images'].append(dict(path='train/c0/copy.JPEG', group='train/c0/copy.JPEG', split='train',
                                       sha256=sha(copy), pixel_sha256=pixel_hash(copy)))
            pairs, summary = nearest_pairs(root, full, count=3)
            self.assertEqual(pairs[0][1:3], ('train/c0/copy.JPEG', held['path']))
            self.assertEqual(summary['training_images'], 9)


class Final02ReportTests(unittest.TestCase):
    def test_zip_excludes_weights_training_folders_sources_and_unfinished_jobs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'final02'
            for path in ('jobs/done/summary.json', 'jobs/pending/summary.json', 'source/x.json', 'training/m/train.jsonl',
                         'training/m/step_000002.pt', 'jobs/done/examples/a.png'):
                (root/path).parent.mkdir(parents=True, exist_ok=True)
                (root/path).write_text('{}')
            (root/'training/m/latest.json').write_text(json.dumps(dict(step=2, max_steps=6)))
            (root/'status.json').write_text(json.dumps(dict(jobs=dict(done=dict(state='completed')))))
            with zipfile.ZipFile(package(root)) as z:
                names = set(z.namelist())
                manifest = json.loads(z.read('final02/bundle_manifest.json'))
            self.assertIn('final02/jobs/done/summary.json', names)
            self.assertIn('final02/jobs/done/examples/a.png', names)
            self.assertFalse(any(n.endswith('.pt') or '/source/' in n or '/training/' in n or '/pending/' in n for n in names))
            self.assertEqual(manifest['training_progress'], {'m': dict(step=2, max_steps=6)})


@unittest.skipUnless(HAS_RUNTIME, 'torch and flow_matching required')
class Final02RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        full, _ = tiny_full(cls.root/'data', train=8, val=2, test=2)
        cls.manifest = cls.root/'manifest.json'
        cls.manifest.write_text(json.dumps(full))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def config(self, method='m1', steps=4):
        return dict(data_root=str(self.root/'data'), manifest=str(self.manifest), image_size=16, base_channels=8,
                    batch_size=2, accumulation=2, learning_rate=1e-3, sigma_min=.05, sigma_max=.4, device='cpu',
                    bf16=False, seed=7, max_steps=steps, max_seconds=600, checkpoint_every=2,
                    final02=dict(objective=P.METHODS[method], levels=2, zero_probability=.5, cache=True, ema_decay=.9,
                                 keep_steps=[2, steps]))

    def train(self, cfg, out, resume=None, module='final02.train'):
        path = out.with_suffix('.json')
        path.write_text(json.dumps(cfg))
        command = [sys.executable, '-m', module, '--config', str(path), '--out', str(out)]
        if resume:
            command += ['--resume', str(resume)]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=600)
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])

    def test_raw_trajectory_matches_final01_loop_and_resume_is_exact(self):
        import torch
        cfg = self.config()
        self.train(cfg, self.root/'a')
        old = {k: v for k, v in cfg.items() if k != 'final02'}
        old.update(keep_every=2, final01=dict(objective=cfg['final02']['objective'], levels=2, zero_probability=.5, cache=True))
        self.train(old, self.root/'legacy', module='final01.train')
        a = torch.load(self.root/'a/latest.pt', weights_only=True)
        legacy = torch.load(self.root/'legacy/latest.pt', weights_only=True)
        self.assertEqual(a['step'], 4)
        for key, value in legacy['model'].items():
            self.assertTrue(torch.equal(a['model'][key], value), key)
        self.assertFalse(all(torch.equal(a['ema'][k], a['model'][k]) for k in a['model']))
        self.assertEqual(json.loads((self.root/'a/latest.json').read_text()), dict(step=4, max_steps=4))
        self.train(cfg, self.root/'b', resume=self.root/'a/step_000002.pt')
        b = torch.load(self.root/'b/latest.pt', weights_only=True)
        for part in ('model', 'ema'):
            for key, value in a[part].items():
                self.assertTrue(torch.equal(b[part][key], value), part+key)

    def test_controller_trains_evaluates_and_validates_all_families(self):
        from final02 import campaign as C
        out = self.root/'campaign'
        (out/'configs').mkdir(parents=True)
        models = {}
        for method in ('m1', 'm3', 'm2j'):
            models[method] = dict(id=method, folder=str(out/'training'/method), config=self.config(method, 4))
        jobs = []
        for method in models:
            jobs.append(dict(id='train_'+method, kind='train', questions=['F1'], depends_on=[], output=str(out/('jobs/train_'+method)),
                             spec=dict(model=method)))
        specs = [('m1', 'standard', 'ema', 4, True), ('m1', 'deep', 'raw', 4, False), ('m1', 'loss', 'raw', 2, False),
                 ('m3', 'standard', 'ema', 4, True), ('m2j', 'standard', 'raw', 4, False)]
        for method, family, weights, step, examples in specs:
            jobs.append(dict(id='%s_%s_%s' % (family, method, weights), kind='evaluate', questions=['F1'], depends_on=['train_'+method],
                             output=str(out/'jobs'/('%s_%s_%s' % (family, method, weights))),
                             spec=dict(model=method, step=step, weights=weights, family=family, limit=2, examples=examples)))
        jobs.append(dict(id='calibration', kind='evaluate', questions=['D1'], depends_on=[], output=str(out/'jobs/calibration'),
                         spec=dict(family='calibration', sizes=[16, 32], limit=2, data_root=str(self.root/'data'),
                                   manifest=str(self.manifest))))
        plan = dict(models=models, jobs=jobs, validation_images=[r['path'] for r in json.loads(self.manifest.read_text())['images']
                                                                   if r['split'] == 'val'])
        state = dict(jobs={})
        original = C.run_command

        def cpu(command, log, deadline):
            if '-m' in command and command[command.index('-m')+1] == 'final02.evaluate':
                command = command+['--device', 'cpu', '--psnr-only']
            return original(command, log, deadline)
        C.run_command = cpu
        try:
            with (out/'console.log').open('a') as log:
                for job in jobs:
                    outputs = C.execute(job, plan, state, out, log, time.monotonic()+900)
                    state['jobs'][job['id']] = dict(state='completed', outputs=outputs)
                    self.assertEqual(C.validate_job(job, plan, state), outputs)
        finally:
            C.run_command = original
        summary = json.loads((out/'jobs/train_m1/summary.json').read_text())
        self.assertEqual((summary['updates'], summary['invocations']), (4, 1))
        standard = json.loads((out/'jobs/standard_m1_ema/summary.json').read_text())
        variants = {r['variant'] for r in standard['results']}
        self.assertTrue({'e1_mean1', 'e32_mean8', 'e2_mean4'} <= variants)
        self.assertEqual({r['sigma'] for r in standard['results']}, set(P.STANDARD[128]['sigmas']))
        self.assertTrue(standard['examples'])
        deep = json.loads((out/'jobs/deep_m1_raw/summary.json').read_text())
        self.assertIn('rk4_32_mean8', {r['variant'] for r in deep['results']})
        self.assertTrue(json.loads((out/'jobs/loss_m1_raw/summary.json').read_text())['field_loss'])
        z0 = json.loads((out/'jobs/standard_m2j_raw/summary.json').read_text())
        self.assertIn('z0_e2', {r['variant'] for r in z0['results']})
        direct = json.loads((out/'jobs/standard_m3_ema/summary.json').read_text())
        self.assertEqual({r['variant'] for r in direct['results']}, {'direct'})
        calibration = json.loads((out/'jobs/calibration/summary.json').read_text())
        self.assertIn('32px_jpeg_quality_50', {r['variant'] for r in calibration['results']})
        # A changed checkpoint is detected (the controller refuses outputs that differ from the recorded ones).
        with (Path(models['m1']['folder'])/'step_000004.pt').open('ab') as stream:
            stream.write(b'0')
        self.assertNotEqual(C.validate_job(jobs[0], plan, state), state['jobs']['train_m1']['outputs'])


if __name__ == '__main__':
    unittest.main()
