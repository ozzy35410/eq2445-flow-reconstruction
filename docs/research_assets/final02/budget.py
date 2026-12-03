"""E3: best (N, K) at a fixed number of network calls (NFE = N*K), seed 2445 deep grid, sigma 0.2 and 0."""
from load import *
for m in ('m1', 'm2j'):
    D = results(f'deep_{m}_s2445')
    for sigma in (0.2, 0.0):
        d = results('eval_m3_s2445_ema')[('direct', sigma)]['psnr']
        print(f'\n=== {METHODS[m]} sigma={sigma} (Direct, 1 call: {d:.2f} dB) — best PSNR per NFE budget, and best LPIPS')
        cands = []
        for (v, s), x in D.items():
            if s != sigma or not v.startswith('e'):
                continue
            n, k = v[1:].split('_mean'); n, k = int(n), int(k)
            cands.append((n*k, n, k, x['psnr'], x['lpips']*1000, x['dists']*1000))
        for B in (1, 2, 4, 8, 16, 32, 64):
            ok = [c for c in cands if c[0] <= B]
            bp = max(ok, key=lambda c: c[3]); bl = min(ok, key=lambda c: c[4])
            print(f'  NFE<={B:3d}: PSNR best N={bp[1]:2d} K={bp[2]} {bp[3]:6.2f} dB ({bp[3]-d:+.2f}) | LPIPS best N={bl[1]:2d} K={bl[2]} {bl[4]:6.1f} (PSNR {bl[3]:.2f})')
st = json.load(open(f'{R}/../status.json'))
print('\nevaluation wall time per standard job (h):', {k: round(v['seconds']/3600, 2) for k, v in st['jobs'].items() if k.startswith('eval_') and 's2445' in k})
