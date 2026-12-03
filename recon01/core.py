"""Models, data, ODE encoder/decoder and per-image measurements. Validation and training images only.

Encoder: integrates dx/dt = v(x, t) from t = 1 to t = 0. Decoder: from t = 0 to t = 1. Same network in both directions.
Readings of "no extra noise" (the condition given to the network, identical in encoder and decoder):
  A  unconditional field: no y at all (both condition channels are zero, sigma = 0)
  B  conditional field, y = x and sigma = 0
  C  conditional field, y = x + sigma*eta with sigma > 0 (y is noisy, the code path is not)
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from eq2445.data import ImageDataset, file_hash, read_manifest
from eq2445.model import ConditionalUNet
from eq2445.protocol import stable_seed
from final01.model import ScalableUNet

ROOT = Path(__file__).resolve().parents[1]
FULL_MANIFEST_SHA256 = 'cdf0ca1e931d7b59726bd3555ca8eff428eeb4c8a5d585c8cdbb2f964bec01e5'
DATA_ROOT = ROOT/'data/imagenette2-320-full'
MANIFEST = ROOT/'runs/final01/datasets/full/manifest.json'
TRAINING = ROOT/'runs/final02/training'
# Final02 checkpoints (30k updates); hashes from the Final03 plan. EMA weights are used, as in Final03.
CHECKPOINTS = {
    'm1_128': ('m1_s2445', 128, '436b9f13db978a40c0d1ad6a08ea035b434cc3d830ab57ef1a65b51879063f40'),
    'm2j_128': ('m2j_s2445', 128, '7554f79c8aa29cfc25c177266ec3a094be31dfbc55f28d232d81015fff409166'),
    'm1_256': ('m1_256px_s2445', 256, '3f5897a9bdb98309253930a908cb0ff1c3dfcd5618eb000f201173bd4873f1b8'),
}
SOURCES = ('__init__.py', 'core.py', 'train.py', 'jobs.py', 'run.py')


def implementation_hash():
    digest = hashlib.sha256()
    for name in SOURCES:
        digest.update(name.encode())
        digest.update((Path(__file__).parent/name).read_bytes())
    return digest.hexdigest()


def exact_arithmetic():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


# ---------------------------------------------------------------- data

def balanced_records(records, limit):
    """Same class-balanced order as research.evaluate.balanced_records (all earlier validation studies)."""
    groups = defaultdict(list)
    for row in records:
        groups[Path(row['path']).parent.as_posix()].append(row)
    result = []
    for index in range(max(map(len, groups.values()))):
        for key in sorted(groups):
            if index < len(groups[key]):
                result.append(groups[key][index])
                if len(result) == limit:
                    return result
    return result


def images(split, size, limit, root, manifest):
    if split not in ('val', 'train'):
        raise ValueError('Only validation and training images are allowed here')
    if file_hash(manifest) != FULL_MANIFEST_SHA256:
        raise ValueError('Unexpected data manifest: '+str(manifest))
    if split == 'train':                       # hash only the few photos that are used
        rows = balanced_records([r for r in read_manifest(manifest)['images'] if r['split'] == 'train'], limit)
        from eq2445.data import load_rgb
        for r in rows:
            if file_hash(Path(root)/r['path']) != r['sha256']:
                raise ValueError('Image changed: '+r['path'])
        return [(torch.from_numpy(load_rgb(Path(root)/r['path'], size)), r['path']) for r in rows]
    data = ImageDataset(root, manifest, 'val', size)
    data.records = balanced_records(data.records, limit)
    if len(data) != limit or any(r['split'] != 'val' for r in data.records):
        raise ValueError('Validation selection changed')
    return [(torch.from_numpy(a), p) for a, p in (data[i] for i in range(limit))]


def noise(shape, path, purpose, seed=0):
    """Same generator as eq2445.evaluate.fixed_noise (one image at a time)."""
    generator = torch.Generator().manual_seed(stable_seed(path, purpose, seed))
    return torch.randn((1,)+tuple(shape), generator=generator)[0]


def batches(items, size):
    for i in range(0, len(items), size):
        part = items[i:i+size]
        yield torch.stack([x for x, _ in part]), [p for _, p in part]


def condition(x, paths, reading, sigma):
    """(condition image, sigma label) handed to the network in both directions."""
    if reading == 'A':
        return torch.zeros_like(x), 0.
    if reading == 'B':
        return x.clone(), 0.
    if reading == 'C':
        if not sigma > 0:
            raise ValueError('Reading C needs a positive sigma')
        eta = torch.stack([noise(x.shape[1:], p, 'observation') for p in paths]).to(x.device, x.dtype)
        return x+sigma*eta, float(sigma)
    raise ValueError('Unknown reading '+str(reading))


# ---------------------------------------------------------------- models

def load_final02(name, device):
    folder, size, digest = CHECKPOINTS[name]
    path = TRAINING/folder/'step_030000.pt'
    if file_hash(path) != digest:
        raise ValueError('Checkpoint differs from the Final03 record: %s' % path)
    state = torch.load(path, map_location='cpu', weights_only=True)
    cfg = state['config']
    if state['step'] != 30000 or cfg['image_size'] != size:
        raise ValueError('Unexpected checkpoint contents')
    model = ScalableUNet(cfg['base_channels'], cfg['final02']['levels'])
    model.load_state_dict(state['ema'])
    return model.to(device).eval().requires_grad_(False)


def load_unconditional128(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['config']['recon01']['objective'] != 'unconditional_latent':
        raise ValueError('Not the unconditional model')
    model = ScalableUNet(state['config']['base_channels'], state['config']['recon01']['levels'])
    model.load_state_dict(state['ema'])
    return model.to(device).eval().requires_grad_(False), state['step']


def load_unconditional64(device):
    """Archived 2 November model (64 px, 10k updates, raw weights), bundled as weights only."""
    state = torch.load(Path(__file__).parent/'assets/unconditional64_s2445_10k.pt', map_location='cpu', weights_only=True)
    model = ConditionalUNet(state['base_channels'])
    model.load_state_dict(state['model'])
    return model.to(device).eval().requires_grad_(False)


def untrained(device, seed=0, base=64, levels=3):
    torch.manual_seed(seed)
    return ScalableUNet(base, levels).to(device).eval().requires_grad_(False)


# ---------------------------------------------------------------- ODE encoder and decoder

CALLS = {'euler': 1, 'midpoint': 2, 'rk4': 4}


class Field:
    """Velocity field for a fixed condition; counts network evaluations (one per batch call)."""
    def __init__(self, model, cond, sigma):
        self.model, self.cond, self.sigma, self.calls = model, cond, sigma, 0

    def __call__(self, x, t):
        self.calls += 1
        return self.model(x, t, self.cond, self.sigma)


@torch.no_grad()
def decode(field, code, steps, method):
    u, h = code.clone(), 1./steps
    for k in range(steps):
        t = k/steps
        if method == 'euler':
            u = u+h*field(u, t)
        elif method == 'midpoint':
            u = u+h*field(u+h/2*field(u, t), t+h/2)
        elif method == 'rk4':
            k1 = field(u, t)
            k2 = field(u+h/2*k1, t+h/2)
            k3 = field(u+h/2*k2, t+h/2)
            k4 = field(u+h*k3, (k+1)/steps)
            u = u+h*(k1+2*k2+2*k3+k4)/6
        else:
            raise ValueError(method)
    return u


@torch.no_grad()
def encode(field, x, steps, method):
    """The same solver run in reversed time: nodes k/steps visited from 1 down to 0, negative step."""
    u, h = x.clone(), 1./steps
    for k in range(steps, 0, -1):
        t = k/steps
        if method == 'euler':
            u = u-h*field(u, t)
        elif method == 'midpoint':
            u = u-h*field(u-h/2*field(u, t), t-h/2)
        elif method == 'rk4':
            k1 = field(u, t)
            k2 = field(u-h/2*k1, t-h/2)
            k3 = field(u-h/2*k2, t-h/2)
            k4 = field(u-h*k3, (k-1)/steps)
            u = u-h*(k1+2*k2+2*k3+k4)/6
        else:
            raise ValueError(method)
    return u


@torch.no_grad()
def encode_exact_euler(field, x, steps, tolerance, iterations=100):
    """Algebraic inverse of the Euler decoder: solve u + h*v(u, t_k) = w for each step (damped fixed point).

    Returns the code, the per-image largest final residual and the number of network calls.
    """
    w, h = x.clone(), 1./steps
    flat = lambda a: a.flatten(1).abs().amax(1)
    worst = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
    for k in range(steps-1, -1, -1):
        t = k/steps
        best = w-h*field(w, t)
        r = w-best-h*field(best, t)
        size = flat(r)
        omega = torch.ones_like(size)
        for _ in range(iterations):
            if bool((size <= tolerance).all()):
                break
            trial = best+omega[:, None, None, None]*r
            r_trial = w-trial-h*field(trial, t)
            s_trial = flat(r_trial)
            ok = s_trial < size
            mask = ok[:, None, None, None]
            best, r = torch.where(mask, trial, best), torch.where(mask, r_trial, r)
            size = torch.where(ok, s_trial, size)
            omega = torch.where(ok, (omega*1.2).clamp(max=1.), omega*.5)
            if bool((omega < 1e-4).all()):
                break
        worst = torch.maximum(worst, size)
        w = best
    return w, worst


@torch.no_grad()
def reversible_heun(field, state, steps, reverse):
    """Algebraically reversible two-state solver (Kidger et al. 2021): the same steps undo themselves exactly.

    The state is (z, zh); the code is therefore two images, not one.
    """
    z, zh = state
    h = (-1. if reverse else 1.)/steps
    f = field(zh, 1. if reverse else 0.)
    for k in range(steps):
        k_next = steps-k-1 if reverse else k+1
        zh_next = 2*z-zh+h*f
        f_next = field(zh_next, k_next/steps)
        z = z+h/2*(f+f_next)
        zh, f = zh_next, f_next
    return z, zh


# ---------------------------------------------------------------- measurements

def quality(x, xh):
    """Per-image errors between the original and the reconstruction (model units [-1, 1])."""
    e = (xh.double()-x.double()).flatten(1)
    mse = e.square().mean(1)
    clipped = ((xh.double().clamp(-1, 1)-x.double()).flatten(1)/2).square().mean(1)
    same8 = (torch.round((xh.double().clamp(-1, 1)+1)*127.5) == torch.round((x.double()+1)*127.5)).flatten(1)
    return dict(mse=mse.tolist(), max_abs=e.abs().amax(1).tolist(), mse01_clipped=clipped.tolist(),
                exact8_fraction=same8.double().mean(1).tolist(), exact8_image=same8.all(1).long().tolist(),
                identical=(xh == x).flatten(1).all(1).long().tolist())


def code_statistics(code, reference):
    c = code.double()
    f = c.flatten(1)
    mean, std = f.mean(1), f.std(1, unbiased=False)
    z = (f-mean[:, None])/std[:, None]
    dx = c[..., 1:]-c[..., 1:].mean((1, 2, 3), keepdim=True)
    sx = c[..., :-1]-c[..., :-1].mean((1, 2, 3), keepdim=True)
    lag1 = (dx*sx).flatten(1).mean(1)/(dx.flatten(1).std(1, unbiased=False)*sx.flatten(1).std(1, unbiased=False))
    return dict(code_mean=mean.tolist(), code_std=std.tolist(), code_max=f.abs().amax(1).tolist(),
                code_kurtosis=z.pow(4).mean(1).tolist(), code_lag1=lag1.tolist(),
                code_mse_vs_reference=(c-reference.double()).flatten(1).square().mean(1).tolist())


def rows(paths, columns, **fixed):
    keys = list(columns)
    return [dict(image=p, **fixed, **{k: columns[k][i] for k in keys}) for i, p in enumerate(paths)]


def save_png(path, image, low=-1., high=1.):
    a = ((image.detach().cpu().float()-low)/(high-low)).clamp(0, 1).permute(1, 2, 0).numpy()
    Image.fromarray(np.rint(a*255).astype(np.uint8)).save(path)


def write_json(path, value):
    temporary = Path(path).with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)
