"""E1/E2/E5 at 128 px (seed 2445, EMA): N grid, mean/spread decomposition, RK4 reference. All MSE relative to Direct."""
from load import *
NG = [1, 2, 3, 4, 6, 8, 12, 16, 32, 64]
for m in ('m1', 'm2j'):
    D = results(f'deep_{m}_s2445')
    for sigma in (0.0, 0.2):
        dmse = results('eval_m3_s2445_ema')[('direct', sigma)]['raw_mse']
        print(f'\n=== {METHODS[m]} sigma={sigma}: direct raw_mse={dmse:.3e} ({psnr_of(dmse/4):.2f} dB)')
        print('   N  single/dir  bias2/dir  spread/dir spread/bias2  mean8/dir  PSNR1   PSNR8  DISTS1 LPIPS1  solver_err  corrS')
        for N in NG+['rk4']:
            key = ('rk4_32_mean1' if N == 'rk4' else f'e{N}_mean1', sigma)
            if key not in D:
                continue
            x = D[key]
            ind, m8, sv = x['mean_individual_mse'], x['mean_image_mse'], x['sample_variation']
            var = sv*8/7; b2 = m8-sv/7
            p8 = D[(key[0].replace('mean1', 'mean8'), sigma)]['psnr']
            sol = x.get('solver_mse_to_reference') or float('nan')
            print(f'{str(N):>4s} {ind/dmse:10.2f} {b2/dmse:10.2f} {var/dmse:10.2f} {var/max(b2,1e-12):11.2f} {m8/dmse:10.2f} {x["psnr"]:6.2f} {p8:7.2f} '
                  f'{x["dists"]*1000:6.1f} {x["lpips"]*1000:6.1f}  {sol:10.2e} {x.get("spread_error_corr_single") or float("nan"):6.2f}')
