"""F1 test table and the pre-registered contrasts (docs/FINAL03_TEST_PROTOCOL.md). Test split, EMA, 30k."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../final02'))
import load as L
from load import np, SEEDS
TEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../server_files/final03_results/final03/jobs')
VAL = L.R

def res(job, root):
    L.R = root; return L.results(job)
def img(job, root, metric, v, s):
    L.R = root; return L.per_image(job, metric, v, s)

ROWS = [('m3', 'direct', 'Direct', 1), ('m1', 'e2_mean8', 'M1 Euler2 mean8 (point)', 16), ('m1', 'e1_mean1', 'M1 Euler1', 1),
        ('m1', 'e32_mean1', 'M1 Euler32 sample', 32), ('m2j', 'e2_mean8', 'M2j Euler2 mean8 (point)', 16),
        ('m2j', 'e1_mean1', 'M2j Euler1', 1), ('m2j', 'z0_e2', 'M2j z0 Euler2', 2), ('m2j', 'e32_mean1', 'M2j Euler32 sample', 32)]
SIG = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4)

def cell(root, prefix, m, v, s, metric, seeds=SEEDS, suffix='', scale=1):
    vals = [res(f'{prefix}{m}{suffix}_s{seed}' + ('_ema' if prefix == 'eval_' else ''), root)[(v, s)][metric] for seed in seeds]
    vals = [np.inf if x is None else x*scale for x in vals]
    return np.mean(vals), (np.std(vals, ddof=1) if len(vals) > 1 else 0.)

if __name__ == '__main__':
    for metric, sc in (('psnr', 1), ('dists', 1000), ('lpips', 1000)):
        print(f'\n=== TEST {metric} (x{sc}), 128 px, 3 seeds mean ± SD   [validation mean in brackets]')
        print(f'{"":28s}' + ''.join(f'  s={s:<16}' for s in SIG))
        inp = [cell(TEST, 'test_', 'm1', 'e1_mean1', s, 'input_'+metric, scale=sc)[0] for s in SIG]
        print(f'{"noisy input":28s}' + ''.join(f'  {x:7.2f}{"":11s}' for x in inp))
        for m, v, name, nfe in ROWS:
            line = f'{name:24s}{nfe:3d} '
            for s in SIG:
                t = cell(TEST, 'test_', m, v, s, metric, scale=sc); va = cell(VAL, 'eval_', m, v, s, metric, scale=sc)
                line += f'  {t[0]:6.2f}±{t[1]:.2f} [{va[0]:6.2f}]'
            print(line)
        line = f'{"M2 plain Euler1 (1 seed)":24s}  1 '
        for s in SIG:
            line += f'  {cell(TEST, "test_", "m2", "e1_mean1", s, metric, seeds=[2445], scale=sc)[0]:6.2f}      [{cell(VAL, "eval_", "m2", "e1_mean1", s, metric, seeds=[2445], scale=sc)[0]:6.2f}]'
        print(line)
