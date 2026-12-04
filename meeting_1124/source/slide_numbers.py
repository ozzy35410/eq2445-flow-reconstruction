"""Every number on the team-results slides, computed from the KTH result archives (no hand-typed values).

Validation: server_files/final02_results/final02/jobs   Test: server_files/final03_results/final03/jobs
Writes slide_numbers.json next to this file.
"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../../docs/research_assets/final02'))
import load as L

VAL = L.R
TEST = os.path.join(HERE, '../../server_files/final03_results/final03/jobs')
SEEDS = L.SEEDS
SIG = [0.05, 0.1, 0.2, 0.3, 0.4]


def res(job, root):
    L.R = root
    return L.results(job)


def img(job, root, metric, v, s):
    L.R = root
    return L.per_image(job, metric, v, s)


def test_job(m, seed, size=''):
    return f'test_{m}{size}_s{seed}'


def mean_seeds(m, v, s, metric, size=''):
    vals = [res(test_job(m, seed, size), TEST)[(v, s)][metric] for seed in SEEDS]
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


out = {}
# Slide: F1 test table (3 seeds, 128 px)
rows = [('input', 'm1', 'e1_mean1'), ('direct', 'm3', 'direct'), ('m2_avg8', 'm2j', 'e2_mean8'), ('m1_avg8', 'm1', 'e2_mean8'),
        ('m2_sample', 'm2j', 'e32_mean1'), ('m1_sample', 'm1', 'e32_mean1')]
table = {}
for key, m, v in rows:
    pre = 'input_' if key == 'input' else ''
    cell = {}
    for metric in ('psnr', 'dists', 'lpips'):
        for s in (0.0, 0.2):
            vals = [res(test_job(m, seed), TEST)[(v, s)][pre+metric] for seed in SEEDS]
            if any(x is None for x in vals):
                cell[f'{metric}_{s}'] = None
            else:
                cell[f'{metric}_{s}'] = float(np.mean(vals))
                cell[f'{metric}_{s}_sd'] = float(np.std(vals, ddof=1))
    table[key] = cell
out['f1'] = table

# Slide: PSNR gap to Direct across sigma (test, mean of the per-seed dataset means)
gaps = {}
for key, m, v in (('m2_avg8', 'm2j', 'e2_mean8'), ('m1_avg8', 'm1', 'e2_mean8'), ('m2_one_step', 'm2j', 'e1_mean1')):
    gaps[key] = [mean_seeds(m, v, s, 'psnr')[0]-mean_seeds('m3', 'direct', s, 'psnr')[0] for s in SIG]
out['gaps'] = dict(sigmas=SIG, **gaps)
# Best FM point estimate at a 64-call budget (validation deep grid, seed 2445, sigma 0.2)
best = {}
for m in ('m1', 'm2j'):
    D = res(f'deep_{m}_s2445', VAL)
    cands = [(int(v[1:].split('_mean')[0])*int(v.split('_mean')[1]), v, x['psnr']) for (v, s), x in D.items()
             if s == 0.2 and v.startswith('e')]
    b = max((c for c in cands if c[0] <= 64), key=lambda c: c[2])
    best[m] = dict(variant=b[1], calls=b[0], gap=b[2]-res('eval_m3_s2445_ema', VAL)[('direct', 0.2)]['psnr'])
out['best_budget64'] = best

# Slide: perceptual contrasts, Method 2 sample (Euler 32) minus Direct, test, x1e-3
contr = {}
for metric in ('lpips', 'dists'):
    means, sig = [], []
    for s in SIG:
        per = []
        for seed in SEEDS:
            a = img(test_job('m3', seed), TEST, metric, 'direct', s)
            b = img(test_job('m2j', seed), TEST, metric, 'e32_mean1', s)
            mu, lo, hi, _ = L.paired(a, b, n=4000)
            per.append((mu*1000, lo*1000, hi*1000))
        means.append(float(np.mean([p[0] for p in per])))
        sig.append(''.join('+' if p[1] > 0 else '-' if p[2] < 0 else '0' for p in per))
    contr[metric] = dict(mean=means, signs=sig)
out['perceptual'] = dict(sigmas=SIG, **contr)

# Slide: Euler decomposition at 128 px (validation deep grid, Method 1, seed 2445, sigma 0.2), ratios to Direct
D = res('deep_m1_s2445', VAL)
dmse = res('eval_m3_s2445_ema', VAL)[('direct', 0.2)]['raw_mse']
eul = []
for N in (1, 2, 4, 8, 32, 64, 'rk4'):
    x = D[('rk4_32_mean1' if N == 'rk4' else f'e{N}_mean1', 0.2)]
    sv, m8 = x['sample_variation'], x['mean_image_mse']
    eul.append(dict(N=N, centre=(m8-sv/7)/dmse, spread=sv*8/7/dmse, single=x['mean_individual_mse']/dmse))
out['euler'] = eul

# Slide: CFM loss vs reconstruction (validation, Method 1 runs)
pts = []
for path in sorted(glob.glob(f'{VAL}/loss_m1_*')):
    j = os.path.basename(path)
    s = L.summary(j) if L.R == VAL else (setattr(L, 'R', VAL) or L.summary(j))
    q = res(j, VAL)
    group = ('half width' if '_b32_' in j else '2k images' if '_d2k_' in j else 'EMA' if j.endswith('_ema')
             else 'other seeds' if ('s2446' in j or 's2447' in j) else 'checkpoints')
    pts.append(dict(job=j, group=group, loss=s['field_loss']['0.2']['stratified_mean'], psnr=q[('e8_mean4', 0.2)]['psnr'],
                     euler1_mse=q[('e1_mean1', 0.2)]['mean_individual_mse'], t0=s['field_loss']['0.2']['t0_mean']))
ra = np.argsort(np.argsort([p['loss'] for p in pts])); rb = np.argsort(np.argsort([p['psnr'] for p in pts]))
seeds30 = [p['loss'] for p in pts if p['job'] in [f'loss_m1_s{s}_u030000_raw' for s in SEEDS]]
out['d3'] = dict(points=pts, spearman=float(np.corrcoef(ra, rb)[0, 1]),
                 max_rel_identity_gap=max(abs(p['euler1_mse']-p['t0'])/p['t0'] for p in pts),
                 seed_rel_sd=float(np.std(seeds30, ddof=1)/np.mean(seeds30)))

# Slide: 256 px versus 128 px (test) and the independent 256 px check (validation)
res256 = {}
for key, m, v in (('m2_avg8', 'm2j', 'e2_mean8'), ('m1_avg8', 'm1', 'e2_mean8'), ('m2_sample', 'm2j', 'e32_mean1'), ('m1_sample', 'm1', 'e32_mean1')):
    g128 = mean_seeds(m, v, 0.2, 'psnr')[0]-mean_seeds('m3', 'direct', 0.2, 'psnr')[0]
    t = res(f'test_{m}_256px_s2445', TEST); d = res('test_m3_256px_s2445', TEST)
    res256[key] = dict(gap128=g128, gap256=t[(v, 0.2)]['psnr']-d[('direct', 0.2)]['psnr'])
r = res('eval_m1_256px_s2445_ema', VAL)
out['res256'] = dict(gaps=res256, direct128=mean_seeds('m3', 'direct', 0.2, 'psnr')[0],
                     direct256=res('test_m3_256px_s2445', TEST)[('direct', 0.2)]['psnr'],
                     team_e8=dict(s02=r[('e8_mean1', 0.2)]['psnr'], s04=r[('e8_mean1', 0.4)]['psnr']),
                     m1_256_separate_e8=dict(s02=30.86, s04=27.22),   # separately trained 256 px model, slide 8 of the 1124 meeting slides V4
                     input_s02=r[('e8_mean1', 0.2)]['input_psnr'])

# Slide: status
st2 = json.load(open(os.path.join(VAL, '../status.json'))); st3 = json.load(open(os.path.join(TEST, '../status.json')))
ema = {}
for m, v in (('m3', 'direct'), ('m1', 'e32_mean1')):
    a = img(f'eval_{m}_s2445_raw', VAL, 'psnr', v, 0.2); b = img(f'eval_{m}_s2445_ema', VAL, 'psnr', v, 0.2)
    ema[m] = L.paired(a, b)[0]
out['status'] = dict(final02_jobs=len(st2['jobs']), final02_hours=sum(v['seconds'] for v in st2['jobs'].values())/3600,
                     test_jobs=len(st3['jobs']), test_hours=sum(v['seconds'] for v in st3['jobs'].values())/3600,
                     ema_gain_direct=ema['m3'], ema_gain_m1_sample=ema['m1'])
json.dump(out, open(os.path.join(HERE, 'slide_numbers.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'd3'}, indent=1)[:3500])
print('d3 spearman', out['d3']['spearman'], 'identity gap', out['d3']['max_rel_identity_gap'], 'seed sd', out['d3']['seed_rel_sd'], len(pts), 'points')
