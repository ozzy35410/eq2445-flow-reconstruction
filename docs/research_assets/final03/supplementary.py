"""Supplementary test rows (single seed 2445): 256 px models and plain Method 2. Difference to Direct at the same size."""
from test_table import *
VARS = [('m3', 'direct'), ('m1', 'e2_mean8'), ('m1', 'e1_mean1'), ('m1', 'e32_mean1'), ('m2j', 'e2_mean8'), ('m2j', 'e1_mean1'),
        ('m2j', 'z0_e2'), ('m2j', 'e32_mean1')]
for metric, sc in (('psnr', 1), ('lpips', 1000), ('dists', 1000)):
    print(f'\n=== 256 px TEST {metric} x{sc} (seed 2445): value [diff to Direct]  | validation diff')
    for m, v in VARS:
        line = f'{m+" "+v:16s}'
        for s in (0.0, 0.1, 0.2, 0.4):
            t = res(f'test_{m}_256px_s2445', TEST)[(v, s)][metric]*sc; td = res('test_m3_256px_s2445', TEST)[('direct', s)][metric]*sc
            vv = res(f'eval_{m}_256px_s2445_ema', VAL)[(v, s)][metric]*sc; vd = res('eval_m3_256px_s2445_ema', VAL)[('direct', s)][metric]*sc
            line += f' | s={s}: {t:6.2f} [{t-td:+6.2f}] v[{vv-vd:+6.2f}]'
        print(line)
print('\n=== plain Method 2 (Euler1) vs Direct, 128 px seed 2445, test PSNR diff [CI]')
for s in (0.05, 0.2, 0.4):
    a = img('test_m3_s2445', TEST, 'psnr', 'direct', s); b = img('test_m2_s2445', TEST, 'psnr', 'e1_mean1', s)
    mu, lo, hi, _ = L.paired(a, b, n=4000); print(f'  s={s}: {mu:+.3f} [{lo:+.3f},{hi:+.3f}]')
