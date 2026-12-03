import json, glob, os, csv, math
from collections import defaultdict
import numpy as np
R = os.environ.get('R', os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../server_files/final01_results/final01/jobs'))
LABELS = ['baseline', 'zero_mixture', 'observed_jitter01', 'observed', 'direct']
SEEDS = [2445, 2446, 2447]

def deep(label):
    out = {}
    for s in SEEDS:
        d = json.load(open(f'{R}/deep_{label}_s{s}/summary.json'))
        for r in d['results']:
            out.setdefault((r['variant'], r['sigma']), []).append({k: v['mean'] for k, v in r['scores'].items()})
    return out

def stat(rows, key):
    v = np.array([r[key] for r in rows if r.get(key) is not None], dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0), len(v)

def per_image(label, seed):
    with open(f'{R}/deep_{label}_s{seed}/per_image.csv') as f:
        return list(csv.DictReader(f))
