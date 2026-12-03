"""RES: 256 px versus 128 px (seed 2445, EMA). Gaps to Direct in dB at each resolution; D1 calibration."""
from load import *
VARS = [('m3', 'direct'), ('m1', 'e1_mean1'), ('m1', 'e2_mean1'), ('m1', 'e2_mean8'), ('m1', 'e32_mean1'), ('m1', 'e32_mean8'),
        ('m2j', 'e1_mean1'), ('m2j', 'e2_mean8'), ('m2j', 'z0_e2'), ('m2j', 'e32_mean1')]
for metric, sc in (('psnr', 1), ('dists', 1000), ('lpips', 1000)):
    print(f'\n=== {metric} x{sc}: 128 px | 256 px (seed 2445, EMA); in brackets: difference to Direct at that size')
    for m, v in VARS:
        line = f'{METHODS[m]+" "+v:22s}'
        for s in (0.0, 0.1, 0.2, 0.4):
            a = results(f'eval_{m}_s2445_ema')[(v, s)][metric]*sc; ad = results('eval_m3_s2445_ema')[('direct', s)][metric]*sc
            b = results(f'eval_{m}_256px_s2445_ema')[(v, s)][metric]*sc; bd = results('eval_m3_256px_s2445_ema')[('direct', s)][metric]*sc
            line += f' | s={s}: {a:6.2f}[{a-ad:+6.2f}] {b:6.2f}[{b-bd:+6.2f}]'
        print(line)
print('\n=== D1 calibration (validation images, no model): PSNR / DISTS x1000 / LPIPS x1000')
C = results('calibration')
names = sorted({v.split('_', 1)[1] for v, s in C})
for n in names:
    print(f'{n:22s}' + ''.join(f' | {px}: {C[(px+"_"+n, 0.0)]["psnr"] if C[(px+"_"+n, 0.0)]["psnr"] is not None else float("inf"):6.2f} {C[(px+"_"+n, 0.0)]["dists"]*1000:6.1f} {C[(px+"_"+n, 0.0)]["lpips"]*1000:6.1f}' for px in ('64px', '128px', '256px')))
