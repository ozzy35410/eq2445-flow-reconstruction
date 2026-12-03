import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image

from final01 import protocol as P
from final01.data import copy_members, build
from final01.report import package

ROOT = Path(__file__).resolve().parents[1]
HAS_RUNTIME = all(importlib.util.find_spec(n) is not None for n in ('torch', 'flow_matching'))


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


def tiny_dataset(root, train=6, val=2, test=2, size=40):
    rows = []
    for i in range(train+val+test):
        rel = 'c%d/img_%02d.JPEG' % (i % 2, i)
        write_image(root/rel, i, size)
        split = 'train' if i < train else 'val' if i < train+val else 'test'
        rows.append(dict(path=rel, group=rel, split=split, sha256=sha(root/rel), pixel_sha256=pixel_hash(root/rel)))
    return dict(version=1, images=rows)


def previous_plan():
    models = {}
    def add(mid, label, seed, updates, dataset='original'):
        models[mid] = dict(id=mid, label=label, seed=seed, optimizer_updates=updates, image_size=64, dataset=dataset,
                           checkpoint='/x/%s.pt' % mid, source='s')
    for label in P.DEEP_LABELS:
        for seed in (2445, 2446, 2447):
            add('%s_%d' % (label, seed), label, seed, 10000)
    for updates in (200, 2000):
        add('b_%d' % updates, 'baseline', 2445, updates)
        add('j_%d' % updates, 'observed_jitter01', 2445, updates)
        add('e_%d' % updates, 'baseline', 2445, updates, 'expanded')
    add('e_10000', 'baseline', 2445, 10000, 'expanded')
    add('src128', 'baseline', 2445, 2000, 'source320')
    models['src128']['image_size'] = 128
    return dict(models=models, datasets=dict(source320=dict(manifest='/x/source320.json')))


class Final01PlanTests(unittest.TestCase):
    def test_plan_covers_every_question_and_orders_pilots_first(self):
        base = dict(data_root='/d', manifest='/m.json', image_size=64, base_channels=32, batch_size=8, accumulation=4,
                    learning_rate=2e-4, max_steps=10, max_seconds=60, checkpoint_every=5, keep_every=5, seed=1,
                    sigma_min=.05, sigma_max=.4, device='cuda', bf16=True)
        plan = P.build_plan('/p', '/p/runs/final01', base, previous_plan())
        ids = [j['id'] for j in plan['jobs']]
        self.assertEqual(ids[0], 'prepare_full')
        self.assertTrue(all(i.startswith('pilot_') for i in ids[1:1+len(P.PILOTS)]))
        self.assertEqual(set(plan['question_coverage']), set(P.QUESTIONS))
        self.assertEqual(sum(j['spec'].get('family') == 'deep' for j in plan['jobs']), 15)
        self.assertNotIn('src128', plan['models'])
        for name, cfg in plan['pilots'].items():
            self.assertEqual(cfg['final01']['zero_probability'], .1)
            self.assertEqual(cfg['batch_size']*cfg['accumulation'], 32)
            self.assertEqual(cfg['image_size'] % 2**cfg['final01']['levels'], 0)
            self.assertEqual(cfg['manifest'], plan['datasets']['full']['manifest'])
        loss = [j for j in plan['jobs'] if j['spec'].get('family') == 'loss']
        self.assertTrue(all(plan['models'][j['spec']['model']]['label'] in P.LOSS_LABELS for j in loss))

    def test_missing_archived_model_is_rejected(self):
        previous = previous_plan()
        del previous['models']['direct_2447']
        with self.assertRaises(ValueError):
            P.select_models(previous)

    def test_time_grids_are_increasing_with_exact_endpoints(self):
        for kind in ('uniform', 'early', 'late'):
            for steps in (1, 2, 3, 8, 128):
                grid = P.time_grid(steps, kind)
                self.assertEqual((grid[0], grid[-1], len(grid)), (0., 1., steps+1))
        self.assertLess(P.time_grid(4, 'early')[1], P.time_grid(4)[1])
        self.assertGreater(P.time_grid(4, 'late')[1], P.time_grid(4)[1])
        self.assertEqual(P.calls_per_output(64, 'rk4'), 256)

    def test_frozen_sources_are_unchanged(self):
        self.assertEqual(P.check_frozen(), P.FROZEN)

    def test_installation_manifest_detects_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for folder in P.FOLDERS:
                (root/folder).mkdir()
            names = ['tests/test_final01.py', 'final01/runtime.py', 'final01/evaluate.py']
            (root/'tests').mkdir()
            for name in names:
                (root/name).write_text('# '+name)
            manifest = dict(implementation_sha256=P.implementation_hash(root),
                            files=[dict(path=n, sha256=P.file_hash(root/n)) for n in names])
            (root/P.UPDATE_MANIFEST).write_text(json.dumps(manifest))
            self.assertEqual(P.verify_installation(root)['files_verified'], 3)
            (root/'final01/runtime.py').write_text('changed')
            with self.assertRaises(ValueError):
                P.verify_installation(root)

    def test_result_zip_excludes_weights_sources_and_unfinished_jobs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'final01'
            for rel in ('jobs/done/summary.json', 'jobs/running/summary.json', 'source/final01/x.json',
                        'pilots/p/train.jsonl', 'jobs/done/model.pt', 'plan.json'):
                (root/rel).parent.mkdir(parents=True, exist_ok=True)
                (root/rel).write_text('{}')
            (root/'status.json').write_text(json.dumps(dict(jobs=dict(done=dict(state='completed'), running=dict(state='running')))))
            archive = package(root)
            with zipfile.ZipFile(archive) as z:
                names = set(z.namelist())
            self.assertIn('final01/jobs/done/summary.json', names)
            self.assertIn('final01/plan.json', names)
            self.assertFalse(any('running' in n or 'source' in n or n.endswith('.pt') or 'pilots' in n for n in names))


class Final01DataTests(unittest.TestCase):
    def test_full_pool_keeps_held_out_identities_and_drops_duplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            original_root = temp/'orig'
            original = tiny_dataset(original_root, size=40)
            (temp/'orig.json').write_text(json.dumps(original))
            staging = temp/'staging/imagenette2-320'
            members = {}
            for row in original['images']:
                write_image(staging/'train'/row['path'], int(row['path'][-7:-5])+100, 256)
                members['train/'+row['path']] = staging/'train'/row['path']
            write_image(staging/'val/c0/new_01.JPEG', 500, 256)
            members['val/c0/new_01.JPEG'] = staging/'val/c0/new_01.JPEG'
            dup = staging/'val/c1/dup_of_test.JPEG'
            dup.parent.mkdir(parents=True, exist_ok=True)
            dup.write_bytes((staging/'train'/original['images'][-1]['path']).read_bytes())
            members['val/c1/dup_of_test.JPEG'] = dup
            near = staging/'val/c1/near_of_val.JPEG'
            with Image.open(staging/'train'/original['images'][6]['path']) as image:
                image.save(near, quality=70)
            members['val/c1/near_of_val.JPEG'] = near
            (staging/'readme.txt').write_text('ignored')
            archive = temp/'archive.tgz'
            with tarfile.open(archive, 'w:gz') as tar:
                tar.add(staging/'readme.txt', 'imagenette2-320/readme.txt')
                for rel, path in sorted(members.items()):
                    tar.add(path, 'imagenette2-320/'+rel)
            full = temp/'full'
            self.assertEqual(copy_members(archive, full)['copied'], len(members))
            self.assertEqual(copy_members(archive, full)['already_present'], len(members))
            source320 = dict(version=1, images=[dict(r, sha256=sha(full/'train'/r['path'])) for r in original['images']])
            (temp/'s320.json').write_text(json.dumps(source320))
            manifest, details = build(full, temp/'orig.json', temp/'s320.json', held_counts=(2, 2))
            splits = {r['path']: r['split'] for r in manifest['images']}
            for row in original['images']:
                if row['split'] != 'train':
                    self.assertEqual(splits['train/'+row['path']], row['split'])
            self.assertIn('val/c0/new_01.JPEG', splits)
            self.assertNotIn('val/c1/dup_of_test.JPEG', splits)
            self.assertNotIn('val/c1/near_of_val.JPEG', splits)
            self.assertEqual(details['training_images'], 7)
            (full/'train'/original['images'][7]['path']).write_bytes(b'tampered')
            with self.assertRaises(ValueError):
                build(full, temp/'orig.json', temp/'s320.json', held_counts=(2, 2))

    def test_unsafe_archive_member_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp)/'bad.tgz'
            with tarfile.open(archive, 'w:gz') as tar:
                info = tarfile.TarInfo('imagenette2-320/train/../../evil.JPEG')
                info.size = 1
                tar.addfile(info, io.BytesIO(b'x'))
            with self.assertRaises(ValueError):
                copy_members(archive, Path(temp)/'out')


@unittest.skipUnless(HAS_RUNTIME, 'Requires PyTorch/flow_matching; enforced on KTH before the campaign')
class Final01RuntimeTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)

    def test_two_level_unet_equals_archived_unet(self):
        import torch
        from eq2445.model import ConditionalUNet
        from final01.model import ScalableUNet, from_archived_state
        torch.manual_seed(0)
        old, new = ConditionalUNet(32).eval(), ScalableUNet(32, 2).eval()
        self.assertEqual(sum(p.numel() for p in new.parameters()), 821987)
        new.load_state_dict(from_archived_state(old.state_dict()))
        x, y = torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32)
        torch.testing.assert_close(old(x, .3, y, .2), new(x, .3, y, .2), rtol=0, atol=0)
        deep = ScalableUNet(16, 4)
        self.assertEqual(deep(torch.randn(1, 3, 32, 32), .5, torch.randn(1, 3, 32, 32), .1).shape, (1, 3, 32, 32))
        with self.assertRaises(ValueError):
            deep(torch.randn(1, 3, 24, 24), .5, torch.randn(1, 3, 24, 24), .1)

    def test_latent_pair_matches_archived_sampler_bit_for_bit(self):
        import torch
        from eq2445.flow import training_pair as old_pair
        from final01.runtime import training_pair
        x = torch.randn(3, 3, 16, 16)
        torch.manual_seed(7); a, ya, sa = old_pair(x, .05, .4); state = torch.get_rng_state()
        torch.manual_seed(7); b, yb, sb = training_pair(x, .05, .4, dict(objective=dict(source='latent'), zero_probability=0.))
        for u, v in [(a.x_t, b.x_t), (a.dx_t, b.dx_t), (ya, yb), (sa, sb)]:
            torch.testing.assert_close(u, v, rtol=0, atol=0)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_clean_mixture_and_direct_targets(self):
        import torch
        from final01.runtime import training_pair
        x = torch.randn(400, 3, 4, 4)
        torch.manual_seed(1)
        path, y, sigma = training_pair(x, .05, .4, dict(objective=dict(task='direct'), zero_probability=.5))
        zero = sigma == 0
        self.assertTrue(.3 < zero.float().mean() < .7)
        torch.testing.assert_close(y[zero], x[zero], rtol=0, atol=0)
        torch.testing.assert_close(path.dx_t, x-y)
        self.assertTrue(torch.equal(path.t, torch.zeros(400)))
        torch.manual_seed(2)
        path, y, sigma = training_pair(x, .05, .4, dict(objective=dict(source='observed', tau=.1), zero_probability=0.))
        t = path.t[:, None, None, None]
        source = (path.x_t-t*x)/(1-t)
        torch.testing.assert_close(path.dx_t, x-source, rtol=1e-4, atol=1e-4)
        self.assertAlmostEqual(float((source-y).std()), .1, delta=.005)
        with self.assertRaises(ValueError):
            training_pair(x, .05, .4, dict(objective=dict(source='denoiser'), zero_probability=0.))

    def test_uniform_euler_matches_archived_integrator_and_rk4_is_exact_for_linear_time(self):
        import torch
        from followup06.runtime import integrate as archived
        from final01.runtime import integrate
        from final01.model import ScalableUNet
        torch.manual_seed(3)
        model = ScalableUNet(8, 2).eval()
        x, y = torch.randn(2, 3, 16, 16), torch.randn(2, 3, 16, 16)
        a, ca = archived(model, x, y, .2, dict(source='latent'), 8, 'euler')
        b, cb = integrate(model, x, y, .2, P.time_grid(8), 'euler')
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)
        self.assertEqual((ca, cb), (8, 8))

        class Linear(torch.nn.Module):
            def forward(self, v, t, c, s):
                return torch.full_like(v, 2*float(t))
        out, calls = integrate(Linear(), torch.zeros(1, 3, 4, 4), torch.zeros(1, 3, 4, 4), 0., P.time_grid(3, 'early'), 'rk4')
        torch.testing.assert_close(out, torch.ones(1, 3, 4, 4))
        self.assertEqual(calls, 12)

    def test_tiny_training_and_both_evaluation_families_end_to_end(self):
        import csv
        from final01.evaluate import Evaluation
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            manifest = tiny_dataset(temp/'images', size=24)
            (temp/'manifest.json').write_text(json.dumps(manifest))
            for objective in (dict(source='latent'), dict(task='direct')):
                cfg = dict(data_root=str(temp/'images'), manifest=str(temp/'manifest.json'), image_size=16, base_channels=8,
                           batch_size=2, accumulation=1, learning_rate=1e-3, max_steps=3, max_seconds=120,
                           checkpoint_every=3, keep_every=3, seed=5, sigma_min=.05, sigma_max=.4, device='cpu', bf16=False,
                           final01=dict(objective=objective, levels=2, zero_probability=.1, cache=True))
                name = objective.get('task', objective.get('source'))
                (temp/(name+'.json')).write_text(json.dumps(cfg))
                result = subprocess.run([sys.executable, '-m', 'final01.train', '--config', str(temp/(name+'.json')),
                                         '--out', str(temp/name)], cwd=ROOT, capture_output=True, text=True, timeout=600)
                self.assertEqual(result.returncode, 0, result.stderr[-3000:])
                self.assertIn('cached_images', result.stdout)
                families = ('deep', 'loss') if name == 'latent' else ('deep',)
                for family in families:
                    out = temp/('%s_%s' % (name, family))
                    meta = Evaluation(temp/name/'latest.pt', dict(family=family, limit=2, model=name), out,
                                      device='cpu', psnr_only=True).run()
                    with (out/'per_image.csv').open() as stream:
                        rows = list(csv.DictReader(stream))
                    grids = {}
                    for r in rows:
                        grids.setdefault(r['image'], set()).add((r['sigma'], r['variant']))
                    self.assertEqual(len(grids), 2)
                    self.assertEqual(len({frozenset(g) for g in grids.values()}), 1)
                    self.assertFalse(meta['final_test_used'])
                    self.assertTrue(meta['zero_noise_training'])
                    for r in rows:
                        if r.get('identity_residual'):
                            self.assertLess(abs(float(r['identity_residual'])), 1e-9)
                    variants = {r['variant'] for r in rows}
                    if family == 'deep' and name == 'latent':
                        self.assertTrue({'e128_mean8', 'rk4_64_mean8', 'early8_mean4', 'late2_mean1', 'z0_e32'} <= variants)
                        sigma0 = [r for r in rows if float(r['sigma']) == 0 and r['variant'] == 'e8_mean1']
                        self.assertTrue(sigma0 and all(float(r['input_psnr']) == float('inf') for r in sigma0))
                        self.assertTrue(any(r.get('solver_mse_to_reference') for r in rows))
                    if family == 'deep' and name == 'direct':
                        self.assertEqual(variants, {'direct'})
                    if family == 'loss':
                        self.assertEqual(set(meta['field_loss']), {str(s) for s in P.LOSS_SIGMAS})
                        self.assertEqual(len(meta['field_loss']['0.2']['profile']), P.LOSS_TIMES+1)


if __name__ == '__main__':
    unittest.main()
