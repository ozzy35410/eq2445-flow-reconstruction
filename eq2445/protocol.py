"""CPU reference utilities. No model or GPU dependencies."""
import hashlib
import math

import numpy as np


def stable_seed(sample_id, purpose, seed):
    key = '{}|{}|{}'.format(sample_id, purpose, seed).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'little') % (2**31)


def validate_sigma(sigma):
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError('sigma must be finite and nonnegative')


def corrupt(clean, sigma, noise):
    """Noise sigma is in model units [-1,1], not display units [0,1]."""
    validate_sigma(float(sigma))
    if clean.shape != noise.shape:
        raise ValueError('clean/noise shapes differ')
    return clean + sigma * noise


def psnr(reference, prediction):
    """Per-image PSNR for finite, same-shaped RGB arrays in [0,1]."""
    a, b = np.asarray(reference), np.asarray(prediction)
    if a.shape != b.shape or a.size == 0:
        raise ValueError('Expected nonempty matching shapes')
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('Non-finite image')
    if min(a.min(), b.min()) < 0 or max(a.max(), b.max()) > 1:
        raise ValueError('PSNR input outside [0,1]')
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float('inf') if mse == 0 else -10 * math.log10(mse)


def integrate_reference(velocity, initial, steps, method='euler'):
    """Reference integration for analytic CPU checks only, not learned inference."""
    if steps < 1 or method not in ('euler', 'midpoint'):
        raise ValueError('Invalid integration settings')
    state = np.asarray(initial, dtype=np.float64).copy()
    dt = 1.0 / steps
    for i in range(steps):
        t = i * dt
        v = velocity(state, t)
        if method == 'midpoint':
            v = velocity(state + dt * v / 2, t + dt / 2)
        state += dt * v
    return state

