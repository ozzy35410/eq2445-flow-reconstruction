"""Plot one evaluated run; paired bootstrap over images for model-input differences."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.evaluation/'summary.json').read_text())
    with (args.evaluation/'per_image.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('Empty evaluation')
    sigmas = sorted({float(r['sigma']) for r in rows})
    metrics = [name for name in ['psnr', 'dists', 'lpips'] if name in rows[0]]
    results = []
    for sigma in sigmas:
        subset = [r for r in rows if float(r['sigma']) == sigma]
        if len({r['image'] for r in subset}) != len(subset):
            raise ValueError('Repeated image IDs: average replicates per image before bootstrapping')
        for metric in metrics:
            delta = np.array([float(r[metric])-float(r['input_'+metric]) for r in subset])
            if not np.isfinite(delta).all():
                raise ValueError('Nonfinite metric: handle identity/infinite PSNR explicitly')
            rng = np.random.RandomState(2445)
            draws = np.array([rng.choice(delta, size=len(delta), replace=True).mean() for _ in range(2000)])
            lower, upper = np.percentile(draws, [2.5, 97.5])
            results.append(dict(sigma=sigma, metric=metric, n_images=len(delta),
                                model_minus_input=float(delta.mean()), ci95=[float(lower), float(upper)],
                                improvement_direction='positive' if metric=='psnr' else 'negative'))
    output = dict(scope='One checkpoint and one observation/latent seed; image bootstrap, not training-seed uncertainty',
                  checkpoint_sha256=metadata['checkpoint_sha256'], split=metadata['split'], results=results)
    with (args.evaluation/'paired_differences.json').open('x') as stream:
        json.dump(output, stream, indent=2)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(metrics), figsize=(5*len(metrics), 4), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        for field, label in [(metric, 'Flow matching'), ('input_'+metric, 'Noisy input')]:
            means = [np.mean([float(r[field]) for r in rows if float(r['sigma'])==s]) for s in sigmas]
            ax.plot(sigmas, means, 'o-', label=label)
        ax.set(xlabel='Observation sigma (model units)', ylabel=metric.upper(), title=metric.upper())
        ax.legend()
        ax.grid(True, alpha=.25)
    fig.suptitle('%s split — checkpoint step %s' % (metadata['split'], metadata['checkpoint_step']))
    fig.tight_layout()
    fig.savefig(args.evaluation/'quality_vs_noise.png', dpi=180)
    plt.close(fig)
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()

