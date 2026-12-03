"""One job per process: python -m recon01.jobs --id <job> --out runs/recon01"""
import argparse
import csv
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from . import core as C

NS = [1, 2, 4, 8, 16, 32, 64, 128]
PAIRS = [(1, 1), (2, 2), (4, 4), (8, 8), (32, 32), (128, 128), (4, 64), (64, 4), (8, 128), (128, 8)]   # example PNGs
G = dict(kind='grid', limit=100, ns=NS, methods=['midpoint', 'euler'], batch=25, examples=10)
PLAN = [
    dict(id='checks', kind='checks', limit=20),
    dict(id='grid_A_64', model='uncond64', reading='A', size=64, **dict(G, batch=50)),
    dict(id='train_A_128', kind='train'),
    dict(id='grid_A_128', model='uncond128', reading='A', size=128, **G),
    dict(id='exact_A_128', kind='exact', model='uncond128', reading='A', size=128, limit=20, batch=20, ns=[1, 2, 4, 8, 16, 32, 64]),
    dict(id='precision_A_128', kind='precision', model='uncond128', reading='A', size=128, limit=10, batch=10),
    dict(id='grid_B_m1_128', model='m1_128', reading='B', size=128, **G),
    dict(id='grid_C_m1_128', model='m1_128', reading='C', sigma=.2, size=128, **G),
    dict(id='untrained_128', model='untrained', reading='A', size=128, **dict(G, limit=20, batch=20, examples=0)),
    dict(id='bits_A_128', kind='bits', model='uncond128', reading='A', size=128, sigmas=[0.], limit=100, batch=25),
    dict(id='bits_C_m1_128', kind='bits', model='m1_128', reading='C', size=128, sigmas=[.05, .1, .2, .3, .4], limit=100, batch=25),
    dict(id='updates_A_128', kind='updates', size=128, limit=50, batch=25, steps=[2000, 10000, 30000], ns=[2, 8, 32, 128]),
    dict(id='exact_C_m1_128', kind='exact', model='m1_128', reading='C', sigma=.2, size=128, limit=20, batch=20, ns=[2, 4, 8, 16, 32, 64]),
    dict(id='grid_B_m2j_128', model='m2j_128', reading='B', size=128, **dict(G, limit=50)),
    dict(id='grid_C_m2j_128', model='m2j_128', reading='C', sigma=.2, size=128, **dict(G, limit=50)),
    dict(id='grid_B_m1_256', model='m1_256', reading='B', size=256, **dict(G, limit=20, batch=5, ns=[1, 4, 16, 64], examples=2)),
    dict(id='grid_C_m1_256', model='m1_256', reading='C', sigma=.2, size=256, **dict(G, limit=20, batch=5, ns=[1, 4, 16, 64], examples=2)),
]
DEPENDS = {i: 'train_A_128' for i in ('grid_A_128', 'exact_A_128', 'precision_A_128', 'bits_A_128', 'updates_A_128')}


class Context:
    def __init__(self, root, device, data_root, manifest):
        self.root, self.device = Path(root), torch.device(device)
        self.data_root, self.manifest = data_root, manifest

    def val(self, size, limit):
        return C.images('val', size, limit, self.data_root, self.manifest)

    def train_images(self, size, limit):
        return C.images('train', size, limit, self.data_root, self.manifest)

    def model(self, name, step=30000):
        if name == 'uncond64':
            return C.load_unconditional64(self.device)
        if name == 'uncond128':
            path = self.root/'training/uncond128'/('step_%06d.pt' % step)
            model, saved = C.load_unconditional128(path, self.device)
            if saved != step:
                raise ValueError('Wrong training step')
            return model
        if name == 'untrained':
            return C.untrained(self.device)
        return C.load_final02(name, self.device)


def write_csv(path, rows):
    if not rows:
        raise ValueError('No rows for '+str(path))
    with Path(path).open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def field_for(model, x, paths, job, device, sigma=None):
    sigma = job.get('sigma', 0.) if sigma is None else sigma
    cond, label = C.condition(x, paths, job['reading'], sigma)
    return C.Field(model, cond, label)


@torch.no_grad()
def grid(job, ctx, out):
    model = ctx.model(job['model'])
    data = ctx.val(job['size'], job['limit'])
    cells, codes, done = [], [], 0
    if job['examples']:
        (out/'examples').mkdir()
    for x, paths in C.batches(data, job['batch']):
        x = x.to(ctx.device)
        field = field_for(model, x, paths, job, ctx.device)
        encoded = {}
        for method in job['methods']:
            for e in job['ns']:
                encoded[method, e] = C.encode(field, x, e, method)
        reference = encoded['midpoint', max(job['ns'])]
        for (method, e), code in encoded.items():
            codes += C.rows(paths, C.code_statistics(code, reference), method=method, encoder_steps=e)
            for d in job['ns']:
                xh = C.decode(field, code, d, method)
                cells += C.rows(paths, C.quality(x, xh), method=method, encoder_steps=e, decoder_steps=d,
                                nfe=C.CALLS[method]*(e+d))
                if (e, d) in PAIRS:
                    for i, p in enumerate(paths):
                        if done+i < job['examples']:
                            stem = '%02d_%s' % (done+i, Path(p).stem)
                            C.save_png(out/'examples'/('%s_%s_E%d_D%d.png' % (stem, method, e, d)), xh[i])
                            if d == e:
                                C.save_png(out/'examples'/('%s_%s_code_E%d.png' % (stem, method, e)), code[i], -3, 3)
        for i, p in enumerate(paths):
            if done+i < job['examples']:
                stem = '%02d_%s' % (done+i, Path(p).stem)
                C.save_png(out/'examples'/(stem+'_x.png'), x[i])
                np.savez_compressed(out/'examples'/(stem+'_code_midpoint.npz'), code=reference[i].cpu().numpy())
                if job['reading'] == 'C':
                    C.save_png(out/'examples'/(stem+'_y.png'), field.cond[i])
                if job['reading'] != 'B':        # control: a random start instead of the image's own code
                    z = C.noise(x.shape[1:], p, 'latent').to(x)[None]
                    f = C.Field(model, field.cond[i:i+1], field.sigma)
                    C.save_png(out/'examples'/(stem+'_random_start.png'), C.decode(f, z, 64, 'midpoint')[0])
        done += len(paths)
        print('%s: %d/%d images' % (job['id'], done, len(data)), flush=True)
    write_csv(out/'per_image.csv', cells)
    write_csv(out/'codes.csv', codes)
    return dict(images=[p for _, p in data])


@torch.no_grad()
def exact(job, ctx, out):
    """Encoder that is the algebraic inverse of the Euler decoder, and a reversible two-state solver."""
    result = []
    data = ctx.val(job['size'], job['limit'])
    for precision in ('fp32', 'fp64'):
        dtype = torch.float32 if precision == 'fp32' else torch.float64
        model = ctx.model(job['model']).to(dtype)
        for x, paths in C.batches(data, job['batch']):
            x = x.to(ctx.device, dtype)
            for n in job['ns']:
                field = field_for(model, x, paths, job, ctx.device)
                base = dict(method='euler', steps=n, precision=precision)
                xh = C.decode(field, C.encode(field, x, n, 'euler'), n, 'euler')
                result += C.rows(paths, C.quality(x, xh), scheme='naive', encoder_calls=n, **base)
                if precision == 'fp32':
                    before = field.calls
                    code, worst = C.encode_exact_euler(field, x, n, 1e-6)
                    calls = field.calls-before
                    xh = C.decode(field, code, n, 'euler')
                    q = dict(C.quality(x, xh), residual=worst.tolist(),
                             code_rms=code.double().flatten(1).square().mean(1).sqrt().tolist())
                    result += C.rows(paths, q, scheme='inverse', encoder_calls=calls, **base)
                z, zh = C.reversible_heun(field, (x, x.clone()), n, reverse=True)
                xh, _ = C.reversible_heun(field, (z, zh), n, reverse=False)
                result += C.rows(paths, C.quality(x, xh), scheme='reversible_heun_2state', encoder_calls=n+1, **base)
                if precision == 'fp32':
                    xh, _ = C.reversible_heun(field, (z, z.clone()), n, reverse=False)
                    result += C.rows(paths, C.quality(x, xh), scheme='reversible_heun_1state', encoder_calls=n+1, **base)
            print(job['id'], precision, 'batch done', flush=True)
    keys = []
    for r in result:
        for k in r:
            if k not in keys:
                keys.append(k)
    write_csv(out/'per_image.csv', [{k: r.get(k, '') for k in keys} for r in result])
    return dict(images=[p for _, p in data])


@torch.no_grad()
def precision(job, ctx, out):
    result = []
    data = ctx.val(job['size'], job['limit'])
    grids = {'midpoint': [16, 64, 256, 1024], 'rk4': [16, 64, 256]}
    for name, dtype in (('fp32', torch.float32), ('fp64', torch.float64)):
        model = ctx.model(job['model']).to(dtype)
        for x, paths in C.batches(data, job['batch']):
            x = x.to(ctx.device, dtype)
            field = field_for(model, x, paths, job, ctx.device)
            for method, ns in grids.items():
                for n in ns:
                    xh = C.decode(field, C.encode(field, x, n, method), n, method)
                    result += C.rows(paths, C.quality(x, xh), method=method, steps=n, precision=name)
                    print(job['id'], name, method, n, flush=True)
    write_csv(out/'per_image.csv', result)
    return dict(images=[p for _, p in data])


@torch.no_grad()
def updates(job, ctx, out):
    result = []
    data = ctx.val(job['size'], job['limit'])
    for step in job['steps']:
        model = ctx.model('uncond128', step)
        for x, paths in C.batches(data, job['batch']):
            x = x.to(ctx.device)
            field = field_for(model, x, paths, dict(reading='A'), ctx.device)
            for method in ('euler', 'midpoint'):
                for n in job['ns']:
                    xh = C.decode(field, C.encode(field, x, n, method), n, method)
                    result += C.rows(paths, C.quality(x, xh), updates=step, method=method, steps=n)
        print(job['id'], step, flush=True)
    write_csv(out/'per_image.csv', result)
    return dict(images=[p for _, p in data])


def quantize(u, bits, low, high):
    """Uniform quantizer used by Naicheng's D5 experiments (global range from training images)."""
    level = 2**bits-1
    q = torch.round((u.clamp(low, high)-low)*(level/(high-low)))*((high-low)/level)+low
    return q, ((u < low) | (u > high)).flatten(1).double().mean(1)


@torch.no_grad()
def bits(job, ctx, out):
    model = ctx.model(job['model'])
    data, calib = ctx.val(job['size'], job['limit']), ctx.train_images(job['size'], 100)
    result, ranges = [], {}
    for sigma in job['sigmas']:
        low, high = {}, {}

        def representations(x, code, y):
            r = dict(code=code, x=x)
            if job['reading'] == 'C':
                r.update(code_minus_y=code-y, residual=x-y)
            return r
        for x, paths in C.batches(calib, job['batch']):
            x = x.to(ctx.device)
            field = field_for(model, x, paths, job, ctx.device, sigma)
            for k, v in representations(x, C.encode(field, x, 64, 'midpoint'), field.cond).items():
                low[k] = min(low.get(k, np.inf), float(v.min()))
                high[k] = max(high.get(k, -np.inf), float(v.max()))
        ranges[str(sigma)] = {k: [low[k], high[k]] for k in low}
        for x, paths in C.batches(data, job['batch']):
            x = x.to(ctx.device)
            field = field_for(model, x, paths, job, ctx.device, sigma)
            y = field.cond
            code = C.encode(field, x, 64, 'midpoint')
            result += C.rows(paths, dict(C.quality(x, C.decode(field, code, 64, 'midpoint')), clipping=[0.]*len(paths)),
                             sigma=sigma, representation='code', bits=32)
            for b in (4, 6, 8):
                for k, v in representations(x, code, y).items():
                    q, clipping = quantize(v, b, low[k], high[k])
                    if k == 'code':
                        xh = C.decode(field, q, 64, 'midpoint')
                    elif k == 'code_minus_y':
                        xh = C.decode(field, q+y, 64, 'midpoint')
                    else:
                        xh = q+y if k == 'residual' else q
                    result += C.rows(paths, dict(C.quality(x, xh), clipping=clipping.tolist()),
                                     sigma=sigma, representation=k, bits=b)
        print(job['id'], 'sigma', sigma, flush=True)
    write_csv(out/'per_image.csv', result)
    return dict(images=[p for _, p in data], calibration_ranges=ranges, calibration_images=[p for _, p in calib])


@torch.no_grad()
def checks(job, ctx, out):
    """Implementation checks with known answers; a failed check stops the job."""
    data = ctx.val(64, job['limit'])
    x, paths = next(C.batches(data, job['limit']))
    x = x.to(ctx.device)
    report = {}

    class Zero:
        def __call__(self, u, t, c, s):
            return torch.zeros_like(u)

    class Linear:
        def __init__(self, a):
            self.a = a

        def __call__(self, u, t, c, s):
            return self.a*u
    zero = C.Field(Zero(), None, 0.)
    for method in ('euler', 'midpoint', 'rk4'):
        for e, d in ((1, 1), (4, 64), (64, 4)):
            xh = C.decode(zero, C.encode(zero, x, e, method), d, method)
            if not torch.equal(xh, x):
                raise AssertionError('Zero field must return x exactly')
    report['zero_field_identical'] = True
    for n in (4, 16):                          # Euler on v = a u: round trip factor (1-(a/n)^2)^n; midpoint likewise known
        for a in (.5, -1.5):
            h = a/n
            known = {'euler': (1-h)*(1+h), 'midpoint': (1-h+h*h/2)*(1+h+h*h/2)}
            for method, factor in known.items():
                u = x.double()
                f = C.Field(Linear(a), None, 0.)
                xh = C.decode(f, C.encode(f, u, n, method), n, method)
                if float((xh-u*factor**n).abs().max()) > 1e-12:
                    raise AssertionError('Known linear round trip differs: '+method)
    report['linear_field_known_factor'] = True
    model = C.load_unconditional64(ctx.device)
    for reading, sigma in (('A', 0.), ('B', 0.), ('C', .2)):
        cond, label = C.condition(x, paths, reading, sigma)
        want = {'A': torch.zeros_like(x), 'B': x}.get(reading)
        if want is not None and not torch.equal(cond, want):
            raise AssertionError('Wrong condition')
        if reading == 'C' and abs(float((cond-x).std())-.2) > .01:
            raise AssertionError('Wrong observation noise')
        report['reading_'+reading] = dict(sigma=label)
    f = C.Field(model, torch.zeros_like(x), 0.)
    before = f.calls
    C.encode(f, x, 8, 'midpoint')
    if f.calls-before != 16:
        raise AssertionError('Network-call accounting')
    r = C.quality(x, C.decode(f, C.encode(f, x, 100, 'midpoint'), 100, 'midpoint'))
    report['archived_64px_midpoint100'] = dict(mean_mse=float(np.mean(r['mse'])), note='earlier record: 2.2e-7 (n=40), 2.3e-7 (n=200)')
    report['archived_64px_midpoint100_mean_psnr_clipped'] = float(np.mean([-10*np.log10(v) for v in r['mse01_clipped']]))
    (out/'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return dict(images=paths, report=report)


def train(job, ctx, out):
    cfg = dict(learning_rate=2e-4, device=ctx.device.type, bf16=True, data_root=str(ctx.data_root), manifest=str(ctx.manifest),
               image_size=128, base_channels=64, batch_size=8, accumulation=4, seed=2445, max_steps=30000, checkpoint_every=500,
               recon01=dict(objective='unconditional_latent', levels=3, cache=True, ema_decay=.999,
                            keep_steps=[2000, 10000, 20000, 30000]))
    folder = ctx.root/'training/uncond128'
    path = ctx.root/'configs/uncond128.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    C.write_json(path, cfg)
    subprocess.run([sys.executable, '-u', '-m', 'recon01.train', '--config', str(path), '--out', str(folder)], check=True)
    final = folder/'step_030000.pt'
    rows = [json.loads(line) for line in (folder/'train.jsonl').read_text().splitlines()]
    last = {}
    for r in rows:
        last[r['step']] = r
    if sorted(last) != list(range(1, 30001)):
        raise ValueError('Training log incomplete')
    (out/'loss.csv').write_text('step,loss,seconds\n'+''.join('%d,%.6f,%.4f\n' % (s, r['loss'], r['seconds']) for s, r in sorted(last.items())))
    return dict(config=cfg, checkpoint=str(final), checkpoint_sha256=C.file_hash(final),
                training_hours=sum(r['seconds'] for r in last.values())/3600,
                mean_loss_last_1000=float(np.mean([last[s]['loss'] for s in range(29001, 30001)])))


KINDS = dict(grid=grid, exact=exact, precision=precision, updates=updates, bits=bits, checks=checks, train=train)


def run_job(job, ctx):
    C.exact_arithmetic()
    out = ctx.root/'jobs'/job['id']
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    extra = KINDS[job['kind']](job, ctx, out)
    summary = dict(job=job, source_sha256=C.implementation_hash(), seconds=time.monotonic()-started, split='val',
                   final_test_used=False, manifest_sha256=C.file_hash(ctx.manifest), python=platform.python_version(),
                   torch=str(torch.__version__), device=torch.cuda.get_device_name() if ctx.device.type == 'cuda' else 'cpu', **extra)
    C.write_json(out/'summary.json', summary)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--id', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--data-root', type=Path, default=C.DATA_ROOT)
    p.add_argument('--manifest', type=Path, default=C.MANIFEST)
    a = p.parse_args(argv)
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('No GPU: open the medium (1g.20gb) server')
    job = [j for j in PLAN if j['id'] == a.id][0]
    run_job(job, Context(a.out.resolve(), a.device, a.data_root.resolve(), a.manifest.resolve()))


if __name__ == '__main__':
    main()
