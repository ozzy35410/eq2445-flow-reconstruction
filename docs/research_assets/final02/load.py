"""Shared loaders for the Final02 analysis (validation set only)."""
import csv, json, os
from collections import defaultdict
import numpy as np

R = os.environ.get('R', os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../server_files/final02_results/final02/jobs'))
SEEDS = [2445, 2446, 2447]
METHODS = {'m1': 'Method 1', 'm2j': 'Method 2(j)', 'm2': 'Method 2', 'm3': 'Direct'}


def summary(job):
    return json.load(open(f'{R}/{job}/summary.json'))


def results(job):
    """{(variant, sigma): {metric: mean}}"""
    return {(r['variant'], r['sigma']): {k: v['mean'] for k, v in r['scores'].items()} for r in summary(job)['results']}


def rows(job):
    with open(f'{R}/{job}/per_image.csv') as f:
        return list(csv.DictReader(f))


def per_image(job, metric, variant, sigma):
    """{image: value} for one condition."""
    out = {}
    for r in rows(job):
        if r['variant'] == variant and abs(float(r['sigma'])-sigma) < 1e-9 and r.get(metric) not in (None, ''):
            out[r['image']] = float(r[metric])
    return out


def paired(a, b, n=4000, seed=0):
    """Mean of b-a over shared images with a 95% bootstrap interval."""
    keys = sorted(set(a) & set(b))
    d = np.array([b[k]-a[k] for k in keys])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), len(d)


def psnr_of(mse01):
    return -10*np.log10(mse01)
