"""Deep-dive and field-error evaluations on validation images (the test split is never loaded).

family 'deep'  : D0 noise-free ceiling (sigma=0), E1 step grid with mean/spread decomposition, E2 reference
                 solution, E3 K-averaging, E4 spread-error correlation, E5 sigma x N, E6 time grids, E7 z=0 start.
family 'loss'  : D3 CFM loss on fixed (x, eta, z, t) samples, t=0 plus 32 stratified times, and a light
                 reconstruction so every checkpoint has a quality point.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from eq2445.data import ImageDataset, file_hash
from eq2445.evaluate import fixed_noise, save_triplet
from eq2445.metrics import ImageMetrics
from research.evaluate import balanced_records
from followup06.analysis import decomposition
from . import protocol as P
from .runtime import load_model, objective, predict, path_target

REPRESENTATIVES = {'n03000684/n03000684_10248.JPEG', 'n03417042/n03417042_10108.JPEG'}
SKIP = {'sigma', 'k', 'steps', 'nfe_total', 'nfe_per_output', 'draws'}


def pearson(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a-a.mean(), b-b.mean()
    scale = float(a.norm()*b.norm())
    return float((a*b).sum())/scale if scale > 0 else None


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['variant'], float(row['sigma']))].append(row)
    result = []
    for (variant, sigma), items in sorted(groups.items()):
        scores = {}
        for column in sorted(set().union(*(set(r) for r in items))-SKIP):
            values = [r[column] for r in items if isinstance(r.get(column), (int, float)) and not isinstance(r[column], bool)]
            if not values:
                continue
            finite = [v for v in values if math.isfinite(v)]
            if any(math.isnan(v) for v in values):
                raise ValueError('NaN in '+column)
            scores[column] = dict(mean=float(np.mean(finite)) if finite and len(finite) == len(values) else None,
                                  n=len(values), positive_infinity_count=sum(v == math.inf for v in values))
        result.append(dict(variant=variant, sigma=sigma, n_images=len({r['image'] for r in items}), scores=scores))
    return result


class Evaluation:
    def __init__(self, checkpoint, spec, out, device='cuda', psnr_only=False):
        if spec['family'] not in ('deep', 'loss'):
            raise ValueError('Unknown family')
        self.device = torch.device(device)
        self.spec, self.out, self.checkpoint = spec, Path(out), checkpoint
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model, self.state = load_model(checkpoint, self.device)
        self.cfg = self.state['config']
        self.obj = objective(self.state)
        self.direct = self.obj.get('task') == 'direct'
        if file_hash(self.cfg['manifest']) != self.state['manifest_sha256']:
            raise ValueError('Manifest changed since training')
        self.dataset = ImageDataset(self.cfg['data_root'], self.cfg['manifest'], 'val', self.cfg['image_size'])
        self.dataset.records = balanced_records(self.dataset.records, spec['limit'])
        if len(self.dataset) != spec['limit'] or any(r['split'] != 'val' for r in self.dataset.records):
            raise ValueError('Validation selection changed')
        self.metrics = ImageMetrics(self.device, perceptual=not psnr_only, lpips=not psnr_only)
        self.out.mkdir(parents=True, exist_ok=False)
        (self.out/'examples').mkdir()
        self.rows, self.profile, self.examples, self.input_cache = [], [], [], {}
        self.psnr_only = psnr_only
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()

    def noise(self, clean, image, purpose, seed):
        return fixed_noise(clean.shape, image, purpose, seed).to(self.device)

    def score(self, image, clean, obs, pred, variant, sigma, **extra):
        target = (clean.double()+1)/2
        clipped = (pred.double().clamp(-1, 1)+1)/2
        scores = self.metrics(target.float(), clipped.float())
        key = (image, hashlib.sha256(obs.cpu().numpy().tobytes()).hexdigest())
        if key not in self.input_cache:
            self.input_cache[key] = self.metrics(target.float(), ((obs.clamp(-1, 1)+1)/2).float())
        row = dict(image=image, variant=variant, sigma=float(sigma),
                   mse=float((target-clipped).square().mean()),
                   raw_mse=float((clean.double()-pred.double()).square().mean()),
                   output_clipped_fraction=float((pred.abs() > 1).float().mean()), **extra)
        row.update({k: v[0] for k, v in scores.items() if k != 'psnr'})
        row['psnr'] = math.inf if row['mse'] == 0 else -10*math.log10(row['mse'])
        row.update({'input_'+k: v[0] for k, v in self.input_cache[key].items()})
        self.rows.append(row)
        if image in REPRESENTATIVES and (variant in ('direct', 'e1_mean1', 'e2_mean1', 'e8_mean1', 'e32_mean1', 'e8_mean8', 'rk4_64_mean1', 'z0_e8')):
            path = 'examples/%s_sigma_%s_%s.png' % (Path(image).stem, sigma, variant)
            save_triplet(self.out/path, clean, obs, pred)
            self.examples.append(dict(path=path, image=image, sigma=float(sigma), variant=variant))
        return row

    def draws(self, clean, image, count):
        return torch.cat([self.noise(clean, image, 'latent', d) for d in range(count)])

    def run_deep(self, image, clean):
        for sigma in P.SIGMAS:
            obs = clean+sigma*self.noise(clean, image, 'observation', 0)
            if self.direct:
                pred, calls = predict(self.model, self.state, obs, torch.zeros_like(obs), sigma)
                self.score(image, clean, obs, pred, 'direct', sigma, k=1, steps=1, nfe_per_output=calls, nfe_total=calls)
                continue
            z = self.draws(clean, image, P.DRAWS)
            cond = obs.expand(P.DRAWS, -1, -1, -1)
            truth = clean.cpu().numpy()[0]
            reference = None
            if sigma in P.REFERENCE_SIGMAS:
                reference, calls = predict(self.model, self.state, cond, z, sigma, P.REFERENCE['steps'], P.REFERENCE['method'])
                dec = decomposition(truth, reference.cpu().numpy())
                for k in (1, P.DRAWS):
                    self.score(image, clean, obs, reference[:k].mean(0, keepdim=True), 'rk4_64_mean%d' % k, sigma,
                               k=k, steps=P.REFERENCE['steps'], method='rk4', nfe_per_output=calls, nfe_total=k*calls, **dec)
            for steps in P.N_GRID:
                tick = time.perf_counter()
                outputs, calls = predict(self.model, self.state, cond, z, sigma, steps, 'euler')
                elapsed = time.perf_counter()-tick
                dec = decomposition(truth, outputs.cpu().numpy())
                std = outputs.std(0, unbiased=False).mean(0)
                extra = dict(dec, batch_seconds=elapsed, draws=P.DRAWS,
                             spread_error_corr_mean=pearson(std, (outputs.mean(0)-clean[0]).abs().mean(0)),
                             spread_error_corr_single=pearson(std, (outputs[0]-clean[0]).abs().mean(0)))
                if reference is not None:
                    extra.update(solver_mse_to_reference=float((outputs.double()-reference.double()).square().mean()),
                                 reference_draw_mse=float((reference.double()-clean.double()).square().mean()))
                for k in P.K_VALUES:
                    self.score(image, clean, obs, outputs[:k].mean(0, keepdim=True), 'e%d_mean%d' % (steps, k), sigma,
                               k=k, steps=steps, method='euler', nfe_per_output=calls, nfe_total=k*calls, **extra)
            if sigma in P.GRID_SIGMAS:
                for grid in P.GRIDS:
                    for steps in P.GRID_STEPS:
                        outputs, calls = predict(self.model, self.state, cond, z, sigma, steps, 'euler', grid)
                        dec = decomposition(truth, outputs.cpu().numpy())
                        for k in P.GRID_K:
                            self.score(image, clean, obs, outputs[:k].mean(0, keepdim=True), '%s%d_mean%d' % (grid, steps, k),
                                       sigma, k=k, steps=steps, method='euler', grid=grid, nfe_per_output=calls,
                                       nfe_total=k*calls, **dec)
            for steps in P.ZERO_START_STEPS:
                pred, calls = predict(self.model, self.state, obs, torch.zeros_like(obs), sigma, steps, 'euler')
                self.score(image, clean, obs, pred, 'z0_e%d' % steps, sigma, k=1, steps=steps, method='euler',
                           nfe_per_output=calls, nfe_total=calls, start='zero')

    def run_loss(self, image, clean):
        if self.direct:
            raise ValueError('Field error is defined for flow models only')
        times = [0.]+[(j+.5)/P.LOSS_TIMES for j in range(P.LOSS_TIMES)]
        t = torch.tensor(times, device=self.device)
        x = clean.expand(len(times), -1, -1, -1)
        for sigma in P.LOSS_SIGMAS:
            obs = (clean+sigma*self.noise(clean, image, 'observation', 0)).expand(len(times), -1, -1, -1)
            z = torch.cat([self.noise(clean, image, 'field_loss_latent', j) for j in range(len(times))])
            state, target = path_target(self.obj, x, obs, z, t)
            with torch.no_grad():
                field = self.model(state, t, obs, sigma).float()
            losses = (field.double()-target.double()).square().flatten(1).mean(1).cpu().tolist()
            for time_value, value in zip(times, losses):
                self.profile.append(dict(image=image, sigma=sigma, t=time_value, loss=value))
        for sigma in P.LIGHT_SIGMAS:
            obs = clean+sigma*self.noise(clean, image, 'observation', 0)
            z = self.draws(clean, image, P.LIGHT_DRAWS)
            cond = obs.expand(P.LIGHT_DRAWS, -1, -1, -1)
            for steps in P.LIGHT_STEPS:
                outputs, calls = predict(self.model, self.state, cond, z, sigma, steps, 'euler')
                dec = decomposition(clean.cpu().numpy()[0], outputs.cpu().numpy())
                for k in (1, P.LIGHT_DRAWS):
                    self.score(image, clean, obs, outputs[:k].mean(0, keepdim=True), 'e%d_mean%d' % (steps, k), sigma,
                               k=k, steps=steps, method='euler', nfe_per_output=calls, nfe_total=k*calls, **dec)

    def run(self):
        started = time.monotonic()
        with torch.no_grad():
            for index in range(len(self.dataset)):
                array, image = self.dataset[index]
                clean = torch.from_numpy(array)[None].to(self.device)
                (self.run_deep if self.spec['family'] == 'deep' else self.run_loss)(image, clean)
                if (index+1) % 10 == 0:
                    print('Evaluated', index+1, '/', len(self.dataset), self.spec['family'], flush=True)
        columns = sorted(set().union(*(set(r) for r in self.rows)))
        with (self.out/'per_image.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.rows)
        field = {}
        if self.profile:
            with (self.out/'field_loss.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['image', 'sigma', 't', 'loss'])
                writer.writeheader()
                writer.writerows(self.profile)
            for sigma in P.LOSS_SIGMAS:
                rows = [r for r in self.profile if r['sigma'] == sigma]
                by_t = defaultdict(list)
                for r in rows:
                    by_t[r['t']].append(r['loss'])
                field[str(sigma)] = dict(stratified_mean=float(np.mean([r['loss'] for r in rows if r['t'] > 0])),
                                         t0_mean=float(np.mean(by_t[0.])),
                                         profile={str(k): float(np.mean(v)) for k, v in sorted(by_t.items())})
        meta = dict(spec=self.spec, checkpoint_sha256=file_hash(self.checkpoint), optimizer_updates=self.state['step'],
                    training_seed=self.cfg['seed'], model_source_sha256=self.state['source_sha256'],
                    evaluation_source_sha256=P.implementation_hash(), manifest_sha256=self.state['manifest_sha256'],
                    images=[r['path'] for r in self.dataset.records], image_size=self.cfg['image_size'], split='val',
                    objective=self.obj, zero_noise_training=self.cfg.get('research', {}).get('zero_probability', 0) > 0 or
                    self.cfg.get('final01', {}).get('zero_probability', 0) > 0,
                    metrics='debug_psnr_only' if self.psnr_only else 'psnr_dists_lpips_alex',
                    results=aggregate(self.rows), field_loss=field, examples=self.examples, fp32=True, tf32=False,
                    seconds=time.monotonic()-started, final_test_used=False,
                    peak_torch_allocated_bytes=torch.cuda.max_memory_allocated() if self.device.type == 'cuda' else 0,
                    scope=('sigma=0 rows use y=x. Archived models were trained with sigma in [0.05,0.40] unless '
                           'zero_noise_training is true; their sigma=0 rows are outside the training range.'))
        (self.out/'summary.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
        return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--spec', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--psnr-only', action='store_true')
    a = p.parse_args()
    Evaluation(a.checkpoint, json.loads(a.spec.read_text()), a.out, a.device, a.psnr_only).run()


if __name__ == '__main__':
    main()
