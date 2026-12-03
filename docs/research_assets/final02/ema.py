"""G2: EMA versus raw weights, seed 2445, paired over the 200 validation images (EMA - raw)."""
from load import *
CASES = {'m1': ['e1_mean1', 'e2_mean1', 'e32_mean1', 'e2_mean8', 'e32_mean8'], 'm3': ['direct'],
         'm2j': ['e1_mean1', 'e2_mean1', 'e2_mean8', 'z0_e2']}
for m, variants in CASES.items():
    print(f'\n=== {METHODS[m]} (EMA - raw; PSNR in dB, DISTS/LPIPS x1000; 95% bootstrap CI)')
    for v in variants:
        for sigma in (0.0, 0.05, 0.1, 0.2, 0.3, 0.4):
            out = []
            for metric, scale in (('psnr', 1), ('dists', 1000), ('lpips', 1000)):
                a = per_image(f'eval_{m}_s2445_raw', metric, v, sigma); b = per_image(f'eval_{m}_s2445_ema', metric, v, sigma)
                mu, lo, hi, n = paired(a, b)
                out.append(f'{metric} {np.mean(list(b.values()))*scale:7.3f} ({mu*scale:+.3f} [{lo*scale:+.3f},{hi*scale:+.3f}])')
            print(f'{v:10s} s={sigma:.2f}  ' + '  '.join(out))
