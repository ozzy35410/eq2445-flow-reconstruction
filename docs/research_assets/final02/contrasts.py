"""Paired contrasts on validation that the test table will check (per seed; 95% bootstrap CI over 200 images)."""
from load import *
C = [('psnr', 1, ('m3', 'direct'), ('m2j', 'e2_mean8')), ('psnr', 1, ('m3', 'direct'), ('m1', 'e2_mean8')),
     ('psnr', 1, ('m3', 'direct'), ('m2j', 'e1_mean1')), ('psnr', 1, ('m2j', 'e2_mean8'), ('m1', 'e2_mean8')),
     ('lpips', 1000, ('m3', 'direct'), ('m2j', 'e32_mean1')), ('lpips', 1000, ('m3', 'direct'), ('m1', 'e32_mean1')),
     ('dists', 1000, ('m3', 'direct'), ('m2j', 'e32_mean1'))]
for metric, sc, (ma, va), (mb, vb) in C:
    for sigma in (0.05, 0.2, 0.4):
        cells = []
        for s in SEEDS:
            a = per_image(f'eval_{ma}_s{s}_ema', metric, va, sigma); b = per_image(f'eval_{mb}_s{s}_ema', metric, vb, sigma)
            mu, lo, hi, n = paired(a, b)
            cells.append(f'{mu*sc:+7.3f} [{lo*sc:+.3f},{hi*sc:+.3f}]')
        print(f'{metric:5s} {mb}:{vb:9s} - {ma}:{va:9s} s={sigma:<4}  ' + '   '.join(cells))
