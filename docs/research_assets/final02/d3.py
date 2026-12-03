"""D3: fixed-sample CFM loss along checkpoints, data (2k) and capacity (base 32), plus the light quality check."""
from load import *
import glob, re
def loss_job(j):
    s = summary(j)
    fl = s['field_loss']
    q = results(j)
    return fl, q
print('job                                  strat0.05  strat0.2  strat0.4 | t0_0.2   | e1 PSNR0.2  e2 PSNR0.2  e32 PSNR0.2  e8m4 PSNR0.2 | e2 PSNR0  e32 PSNR0')
for j in sorted(glob.glob(f'{R}/loss_*')):
    j = j.split('/')[-1]
    fl, q = loss_job(j)
    g = lambda v, s: q[(v, s)]['psnr']
    print(f'{j:36s} {fl["0.05"]["stratified_mean"]:9.5f} {fl["0.2"]["stratified_mean"]:9.5f} {fl["0.4"]["stratified_mean"]:9.5f} | {fl["0.2"]["t0_mean"]:.5f} | '
          f'{g("e1_mean1",0.2):10.2f} {g("e2_mean1",0.2):11.2f} {g("e32_mean1",0.2):12.2f} {g("e8_mean4",0.2):13.2f} | {g("e2_mean1",0.0):8.2f} {g("e32_mean1",0.0):9.2f}')
