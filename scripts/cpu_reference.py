"""Analytic ODE/PSNR checks; deliberately no claims about a trained model."""
import argparse
import json
from pathlib import Path

import numpy as np

from eq2445.protocol import integrate_reference, psnr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    records = []
    for steps in [4, 8, 16, 32, 64]:
        for method in ['euler', 'midpoint']:
            result = integrate_reference(lambda x, t: -x, np.ones(1), steps, method)
            records.append(dict(steps=steps, method=method, nfe=steps*(1 if method == 'euler' else 2),
                                absolute_error=float(abs(result[0]-np.exp(-1)))))
    result = dict(kind='analytic_cpu_sanity_check_not_trained_image_model',
                  ode='dx/dt=-x, x(0)=1, exact x(1)=exp(-1)', results=records,
                  psnr_known_offset_db=psnr(np.full((8,8,3), .5), np.full((8,8,3), .6)))
    (args.out/'result.json').write_text(json.dumps(result, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for method in ['euler', 'midpoint']:
        rows = [r for r in records if r['method'] == method]
        ax.loglog([r['nfe'] for r in rows], [r['absolute_error'] for r in rows], 'o-', label=method)
    ax.set(xlabel='Vector field evaluations (NFE)', ylabel='Absolute endpoint error',
           title='Analytic CPU check — no trained image model')
    ax.legend()
    ax.grid(True, alpha=.25)
    fig.tight_layout()
    fig.savefig(args.out/'ode_check.png', dpi=180)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

