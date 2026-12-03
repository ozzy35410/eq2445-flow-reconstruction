from load import *
import glob
def spearmanr(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return (np.corrcoef(ra, rb)[0, 1],)
print('Euler1 MSE vs CFM loss at t=0 (sigma 0.2), same weights')
for j in ['loss_m1_s2445_u001000_raw', 'loss_m1_s2445_u030000_raw', 'loss_m1_s2445_u030000_ema', 'loss_m2j_s2445_u030000_raw', 'loss_m1_b32_s2445_u030000_raw']:
    s = summary(j); q = results(j)
    print(f'  {j:32s} euler1 raw MSE {q[("e1_mean1",0.2)]["mean_individual_mse"]:.5f}   t0 loss {s["field_loss"]["0.2"]["t0_mean"]:.5f}')
xs, ys, ys2, names = [], [], [], []
for j in sorted(glob.glob(f'{R}/loss_m1_*')):
    j = j.split('/')[-1]; s = summary(j); q = results(j)
    xs.append(s['field_loss']['0.2']['stratified_mean']); ys.append(q[('e8_mean4', 0.2)]['psnr']); ys2.append(q[('e32_mean1', 0.2)]['psnr'])
print('M1 points (checkpoints, seeds, EMA, 2k, base32): n=%d  Spearman(loss, PSNR e8 mean4 @0.2) = %.2f ; (loss, PSNR e32 sample) = %.2f' % (len(xs), spearmanr(xs, ys)[0], spearmanr(xs, ys2)[0]))
seeds = [summary(f'loss_m1_s{s}_u030000_raw')['field_loss']['0.2']['stratified_mean'] for s in SEEDS]
print('seed spread of loss at 30k (sigma 0.2): mean %.5f sd %.5f (%.2f%%)' % (np.mean(seeds), np.std(seeds, ddof=1), 100*np.std(seeds, ddof=1)/np.mean(seeds)))
base = np.mean(seeds)
for j in ['loss_m1_s2445_u030000_ema', 'loss_m1_d2k_s2445_u020000_raw', 'loss_m1_d2k_s2445_u030000_raw', 'loss_m1_b32_s2445_u030000_raw', 'loss_m1_s2445_u010000_raw']:
    v = summary(j)['field_loss']['0.2']['stratified_mean']; print(f'  {j:34s} {v:.5f}  ({100*(v-base)/base:+.1f}% vs 3-seed 30k raw)')
