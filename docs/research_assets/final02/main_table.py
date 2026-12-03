"""F1/D2 on validation: 128 px, EMA, three seeds. Seed mean ± SD of the per-seed dataset means."""
from load import *
SIG = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4)
ROWS = [('m3', 'direct', 'Direct U-Net'),
        ('m1', 'e1_mean1', 'M1 Euler1'), ('m1', 'e2_mean1', 'M1 Euler2'), ('m1', 'e32_mean1', 'M1 Euler32 sample'),
        ('m1', 'e2_mean8', 'M1 Euler2 mean8'), ('m1', 'e32_mean8', 'M1 Euler32 mean8'),
        ('m2j', 'e1_mean1', 'M2j Euler1'), ('m2j', 'e2_mean1', 'M2j Euler2'), ('m2j', 'e32_mean1', 'M2j Euler32'),
        ('m2j', 'e2_mean8', 'M2j Euler2 mean8'), ('m2j', 'z0_e1', 'M2j z0 Euler1'), ('m2j', 'z0_e2', 'M2j z0 Euler2')]
def cell(m, v, s, metric, seeds=SEEDS, scale=1):
    vals = [results(f'eval_{m}_s{seed}_ema')[(v, s)][metric] for seed in seeds]
    vals = [np.inf if x is None else x*scale for x in vals]
    return np.mean(vals), (np.std(vals, ddof=1) if len(vals) > 1 else 0)
for metric, scale, fmt in (('psnr', 1, '{:6.2f}±{:.2f}'), ('dists', 1000, '{:6.1f}±{:.1f}'), ('lpips', 1000, '{:6.1f}±{:.1f}')):
    print(f'\n=== {metric} (x{scale}) — 3 seeds, EMA, 128 px')
    print(' '*22 + ''.join(f'  s={s:<10}' for s in SIG))
    inp = [cell('m1', 'e1_mean1', s, 'input_'+metric, scale=scale) for s in SIG]
    print(f'{"noisy input":22s}' + ''.join('  '+(fmt.format(*c) if np.isfinite(c[0]) else '     inf    ') for c in inp))
    for m, v, name in ROWS:
        print(f'{name:22s}' + ''.join('  '+fmt.format(*cell(m, v, s, metric, scale=scale)) for s in SIG))
    print(f'{"M2 plain Euler1 (1 seed)":22s}' + ''.join('  '+fmt.format(*cell('m2', 'e1_mean1', s, metric, seeds=[2445], scale=scale)) for s in SIG))
    print(f'{"M2 plain Euler2 (1 seed)":22s}' + ''.join('  '+fmt.format(*cell('m2', 'e2_mean1', s, metric, seeds=[2445], scale=scale)) for s in SIG))
