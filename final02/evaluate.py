"""Validation evaluation of the Final02 models (the test split is never loaded).

family 'standard'    : sigma grid incl. sigma = 0 (D0, D2), Euler N grid with 8 draws, K-averages, mean/spread
                       decomposition, spread-error correlation, z = 0 start for Method 2(j), example PNGs (F2).
family 'deep'        : sigma in {0, 0.2}, full N grid and an RK4 reference solution (E1-E5).
family 'loss'        : CFM loss on fixed samples (t = 0 plus 32 stratified times) and a light reconstruction (D3).
family 'calibration' : controlled distortions of clean validation images at several resolutions (D1); no model.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time
from collections import defaultdict

import numpy as np
from PIL import Image
import torch

from eq2445.data import ImageDataset, file_hash
from eq2445.evaluate import fixed_noise
from eq2445.metrics import ImageMetrics
from research.evaluate import balanced_records, calibrations
from followup06.analysis import decomposition
from final01.evaluate import pearson, aggregate
from . import protocol as P
from .runtime import load_model, objective, predict, path_target


def save_png(path, image):
    array = ((image[0].detach().cpu().float().clamp(-1, 1)+1)/2).permute(1, 2, 0).numpy()
    Image.fromarray(np.rint(array*255).astype(np.uint8)).save(path)


class Evaluation:
    def __init__(self, spec, out, checkpoint=None, device='cuda', psnr_only=False):
        if spec['family'] not in ('standard', 'deep', 'loss', 'calibration'):
            raise ValueError('Unknown family')
        self.device = torch.device(device)
        self.spec, self.out, self.checkpoint = spec, Path(out), checkpoint
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.metrics = ImageMetrics(self.device, perceptual=not psnr_only, lpips=not psnr_only)
        self.psnr_only = psnr_only
        if spec['family'] == 'calibration':
            if checkpoint is not None:
                raise ValueError('Calibration uses no model')
            self.model = self.state = None
        else:
            self.model, self.state = load_model(checkpoint, self.device, spec['weights'])
            cfg = self.state['config']
            if self.state['step'] != spec['step']:
                raise ValueError('Checkpoint step differs from the job')
            if file_hash(cfg['manifest']) != self.state['manifest_sha256']:
                raise ValueError('Manifest changed since training')
            self.obj = objective(self.state)
            self.direct = self.obj.get('task') == 'direct'
            self.dataset = self.validation(cfg['data_root'], cfg['manifest'], cfg['image_size'])
            if spec['family'] == 'loss' and self.direct:
                raise ValueError('Field error is defined for flow models only')
        self.out.mkdir(parents=True, exist_ok=False)
        (self.out/'examples').mkdir()
        self.rows, self.profile, self.examples, self.input_cache = [], [], [], {}
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()

    def validation(self, root, manifest, size):
        dataset = ImageDataset(root, manifest, 'val', size)
        dataset.records = balanced_records(dataset.records, self.spec['limit'])
        if len(dataset) != self.spec['limit'] or any(r['split'] != 'val' for r in dataset.records):
            raise ValueError('Validation selection changed')
        return dataset

    def noise(self, clean, image, purpose, seed):
        return fixed_noise(clean.shape, image, purpose, seed).to(self.device)

    def score(self, image, clean, obs, pred, variant, sigma, **extra):
        target = (clean.double()+1)/2
        clipped = (pred.double().clamp(-1, 1)+1)/2
        scores = self.metrics(target.float(), clipped.float())
        key = (image, hashlib.sha256(obs.cpu().numpy().tobytes()).hexdigest())
        if key not in self.input_cache:
            self.input_cache[key] = self.metrics(target.float(), ((obs.clamp(-1, 1)+1)/2).float())
        row = dict(image=image, variant=variant, sigma=float(sigma), mse=float((target-clipped).square().mean()),
                   raw_mse=float((clean.double()-pred.double()).square().mean()),
                   output_clipped_fraction=float((pred.abs() > 1).float().mean()), **extra)
        row.update({k: v[0] for k, v in scores.items() if k != 'psnr'})
        row['psnr'] = math.inf if row['mse'] == 0 else -10*math.log10(row['mse'])
        row.update({'input_'+k: v[0] for k, v in self.input_cache[key].items()})
        self.rows.append(row)
        if self.example(image) and sigma in P.EXAMPLE_SIGMAS and variant in P.EXAMPLE_VARIANTS:
            stem = Path(image).stem
            name = 'examples/%s_sigma_%s_%s.png' % (stem, sigma, variant)
            save_png(self.out/name, pred)
            for extra_name, value in (('examples/%s_clean.png' % stem, clean), ('examples/%s_sigma_%s_input.png' % (stem, sigma), obs)):
                if not (self.out/extra_name).exists():
                    save_png(self.out/extra_name, value)
            self.examples.append(dict(path=name, image=image, sigma=float(sigma), variant=variant))
        return row

    def example(self, image):
        return self.spec.get('examples') and image in {r['path'] for r in self.dataset.records[:10]}

    def draws(self, clean, image, count):
        return torch.cat([self.noise(clean, image, 'latent', d) for d in range(count)])

    def euler_rows(self, image, clean, obs, sigma, steps_grid, k_values, reference=None):
        z = self.draws(clean, image, P.DRAWS)
        cond = obs.expand(P.DRAWS, -1, -1, -1)
        truth = clean.cpu().numpy()[0]
        if reference is not None:
            tick = time.perf_counter()
            ref, calls = predict(self.model, self.state, cond, z, sigma, reference['steps'], reference['method'])
            elapsed = time.perf_counter()-tick
            dec = decomposition(truth, ref.cpu().numpy())
            for k in (1, P.DRAWS):
                self.score(image, clean, obs, ref[:k].mean(0, keepdim=True), '%s_%d_mean%d' % (reference['method'], reference['steps'], k),
                           sigma, k=k, steps=reference['steps'], method=reference['method'], nfe_per_output=calls,
                           nfe_total=k*calls, batch_seconds=elapsed, **dec)
        for steps in steps_grid:
            tick = time.perf_counter()
            outputs, calls = predict(self.model, self.state, cond, z, sigma, steps, 'euler')
            elapsed = time.perf_counter()-tick
            std = outputs.std(0, unbiased=False).mean(0)
            extra = dict(decomposition(truth, outputs.cpu().numpy()), batch_seconds=elapsed, draws=P.DRAWS,
                         spread_error_corr_mean=pearson(std, (outputs.mean(0)-clean[0]).abs().mean(0)),
                         spread_error_corr_single=pearson(std, (outputs[0]-clean[0]).abs().mean(0)))
            if reference is not None:
                extra.update(solver_mse_to_reference=float((outputs.double()-ref.double()).square().mean()),
                             reference_draw_mse=float((ref.double()-clean.double()).square().mean()))
            for k in k_values:
                self.score(image, clean, obs, outputs[:k].mean(0, keepdim=True), 'e%d_mean%d' % (steps, k), sigma,
                           k=k, steps=steps, method='euler', nfe_per_output=calls, nfe_total=k*calls, **extra)

    def run_standard(self, image, clean):
        grid = P.STANDARD[256 if self.state['config']['image_size'] >= 256 else 128]
        for sigma in grid['sigmas']:
            obs = clean+sigma*self.noise(clean, image, 'observation', 0)
            if self.direct:
                tick = time.perf_counter()
                pred, calls = predict(self.model, self.state, obs, torch.zeros_like(obs), sigma)
                self.score(image, clean, obs, pred, 'direct', sigma, k=1, steps=1, nfe_per_output=calls, nfe_total=calls,
                           batch_seconds=time.perf_counter()-tick)
                continue
            self.euler_rows(image, clean, obs, sigma, grid['steps'], grid['k_values'])
            if self.obj.get('source') == 'observed' and self.obj.get('tau', 0) > 0:
                for steps in P.ZERO_START_STEPS:
                    pred, calls = predict(self.model, self.state, obs, torch.zeros_like(obs), sigma, steps, 'euler')
                    self.score(image, clean, obs, pred, 'z0_e%d' % steps, sigma, k=1, steps=steps, method='euler',
                               nfe_per_output=calls, nfe_total=calls, start='zero')

    def run_deep(self, image, clean):
        if self.direct:
            raise ValueError('The deep family is for flow models')
        for sigma in P.DEEP['sigmas']:
            obs = clean+sigma*self.noise(clean, image, 'observation', 0)
            self.euler_rows(image, clean, obs, sigma, P.DEEP['steps'], P.DEEP['k_values'], P.DEEP['reference'])

    def run_loss(self, image, clean):
        times = [0.]+[(j+.5)/P.LOSS['times'] for j in range(P.LOSS['times'])]
        t = torch.tensor(times, device=self.device)
        x = clean.expand(len(times), -1, -1, -1)
        for sigma in P.LOSS['sigmas']:
            obs = (clean+sigma*self.noise(clean, image, 'observation', 0)).expand(len(times), -1, -1, -1)
            z = torch.cat([self.noise(clean, image, 'field_loss_latent', j) for j in range(len(times))])
            state, target = path_target(self.obj, x, obs, z, t)
            with torch.no_grad():
                field = self.model(state, t, obs, sigma).float()
            losses = (field.double()-target.double()).square().flatten(1).mean(1).cpu().tolist()
            for time_value, value in zip(times, losses):
                self.profile.append(dict(image=image, sigma=sigma, t=time_value, loss=value))
        for sigma in P.LOSS['light_sigmas']:
            obs = clean+sigma*self.noise(clean, image, 'observation', 0)
            z = self.draws(clean, image, P.LOSS['light_draws'])
            cond = obs.expand(P.LOSS['light_draws'], -1, -1, -1)
            for steps in P.LOSS['light_steps']:
                outputs, calls = predict(self.model, self.state, cond, z, sigma, steps, 'euler')
                dec = decomposition(clean.cpu().numpy()[0], outputs.cpu().numpy())
                for k in (1, P.LOSS['light_draws']):
                    self.score(image, clean, obs, outputs[:k].mean(0, keepdim=True), 'e%d_mean%d' % (steps, k), sigma,
                               k=k, steps=steps, method='euler', nfe_per_output=calls, nfe_total=k*calls, **dec)

    def run_calibration(self):
        for size in self.spec['sizes']:
            dataset = self.validation(self.spec['data_root'], self.spec['manifest'], size)
            for index in range(len(dataset)):
                array, image = dataset[index]
                clean = torch.from_numpy(array)[None].to(self.device)
                noise = self.noise(clean, image, 'calibration', 0)
                for name, distorted in calibrations(clean, noise):
                    self.score(image, clean, distorted, distorted, '%dpx_%s' % (size, name), 0., image_size=size)
            print('Calibrated', size, 'px', flush=True)

    def run(self):
        started = time.monotonic()
        with torch.no_grad():
            if self.spec['family'] == 'calibration':
                self.dataset = None
                self.run_calibration()
            else:
                runner = dict(standard=self.run_standard, deep=self.run_deep, loss=self.run_loss)[self.spec['family']]
                for index in range(len(self.dataset)):
                    array, image = self.dataset[index]
                    runner(image, torch.from_numpy(array)[None].to(self.device))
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
            for sigma in P.LOSS['sigmas']:
                by_t = defaultdict(list)
                for r in self.profile:
                    if r['sigma'] == sigma:
                        by_t[r['t']].append(r['loss'])
                field[str(sigma)] = dict(stratified_mean=float(np.mean([v for t, vs in by_t.items() if t > 0 for v in vs])),
                                         t0_mean=float(np.mean(by_t[0.])),
                                         profile={str(k): float(np.mean(v)) for k, v in sorted(by_t.items())})
        meta = dict(spec=self.spec, family=self.spec['family'], split='val', final_test_used=False,
                    evaluation_source_sha256=P.implementation_hash(),
                    metrics='debug_psnr_only' if self.psnr_only else 'psnr_dists_lpips_alex',
                    results=aggregate(self.rows), field_loss=field, examples=self.examples, fp32=True, tf32=False,
                    seconds=time.monotonic()-started,
                    peak_torch_allocated_bytes=torch.cuda.max_memory_allocated() if self.device.type == 'cuda' else 0)
        if self.state is not None:
            cfg = self.state['config']
            meta.update(checkpoint_sha256=file_hash(self.checkpoint), optimizer_updates=self.state['step'],
                        weights=self.spec['weights'], training_seed=cfg['seed'], image_size=cfg['image_size'],
                        model_source_sha256=self.state['source_sha256'], manifest_sha256=self.state['manifest_sha256'],
                        objective=self.obj, zero_noise_training=cfg['final02']['zero_probability'] > 0,
                        images=[r['path'] for r in self.dataset.records])
        else:
            meta.update(images=sorted({r['image'] for r in self.rows}), manifest_sha256=file_hash(self.spec['manifest']))
        (self.out/'summary.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
        return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--spec', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--psnr-only', action='store_true')
    a = p.parse_args()
    Evaluation(json.loads(a.spec.read_text()), a.out, a.checkpoint, a.device, a.psnr_only).run()


if __name__ == '__main__':
    main()
