"""Numbers for the final deck, computed from the archived results (no hand-typed values).

Test set:    server_files/final03_results/final03/jobs   (scored once, 21-22 Nov 2026)
Validation:  server_files/final02_results/final02/jobs
Recon01:     server_files/recon01_results.zip            (validation images only)
Other slide values (Euler decomposition, CFM loss points, perceptual contrasts) are reused from
meeting_1124/source/slide_numbers.json, which is computed by slide_numbers.py from the same archives.
Writes final_numbers.json next to this file.
"""
import csv
import io
import json
import os
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '../..'))
sys.path.insert(0, os.path.join(ROOT, 'docs/research_assets/final02'))
import load as L  # noqa: E402

TEST = os.path.join(ROOT, 'server_files/final03_results/final03/jobs')
SEEDS = [2445, 2446, 2447]
SIG = [0.05, 0.1, 0.2, 0.3, 0.4]
rng = np.random.default_rng(0)
out = {}


def results(job):
    L.R = TEST
    return L.results(job)


def mean3(method, variant, sigma, metric='psnr', size=''):
    vals = [results('test_%s%s_s%d' % (method, size, s))[(variant, sigma)][metric] for s in SEEDS]
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


# Test sweep: PSNR (mean of 3 seeds) per sigma
sweep = {'sigmas': [0.0]+SIG}
for key, m, v in (('direct', 'm3', 'direct'), ('m2_avg8', 'm2j', 'e2_mean8'), ('m1_avg8', 'm1', 'e2_mean8'),
                  ('m2_sample', 'm2j', 'e32_mean1'), ('m1_sample', 'm1', 'e32_mean1')):
    sweep[key] = [mean3(m, v, s)[0] for s in [0.0]+SIG]
# noisy input: input_psnr of any model (same images, same noise), sigma = 0 is infinite
sweep['input'] = [None]+[float(np.mean([results('test_m1_s%d' % s)[('e1_mean1', sg)]['input_psnr'] for s in SEEDS])) for sg in SIG]
out['sweep'] = sweep
out['counts'] = dict(test_images=len(L.per_image('test_m3_s2445', 'psnr', 'direct', 0.2)))

# Plain Method 2 (start y, seed 2445 only, supplementary) and Direct seed 2445 at sigma = 0
L.R = TEST
d0 = L.results('test_m3_s2445')[('direct', 0.0)]['psnr']
m2 = {v: L.results('test_m2_s2445')[(v, 0.0)]['psnr'] for v in sorted({k[0] for k in L.results('test_m2_s2445') if k[1] == 0.0})}
out['sigma0_supplement'] = dict(direct_seed2445=d0, plain_method2=m2)

# Recon01 grids
Z = zipfile.ZipFile(os.path.join(ROOT, 'server_files/recon01_results.zip'))


def table(job, name='per_image.csv'):
    return list(csv.DictReader(io.TextIOWrapper(Z.open('recon01/jobs/%s/%s' % (job, name)))))


def grid(job):
    g = {}
    for r in table(job):
        g.setdefault((r['method'], int(r['encoder_steps']), int(r['decoder_steps'])), {})[r['image']] = \
            (float(r['mse']), float(r['mse01_clipped']), float(r['exact8_fraction']))
    return {k: np.array(list(v.values())) for k, v in g.items()}


NS = [1, 2, 4, 8, 16, 32, 64, 128]
recon = {'steps': NS}
for job, tag in (('grid_A_128', 'A128'), ('grid_A_64', 'A64'), ('grid_C_m1_128', 'Cm1')):
    g = grid(job)
    r = {}
    for m in ('euler', 'midpoint'):
        v = [g[m, n, n] for n in NS]
        r[m] = dict(mse=[float(x[:, 0].mean()) for x in v], median=[float(np.median(x[:, 0])) for x in v],
                    psnr=[float((-10*np.log10(x[:, 1])).mean()) for x in v],
                    exact8=[float(x[:, 2].mean()) for x in v])
    r['n'] = len(g['euler', 1, 1])
    r['matrix_midpoint'] = [[float(g['midpoint', e, d][:, 0].mean()) for d in NS] for e in NS]
    r['matrix_euler'] = [[float(g['euler', e, d][:, 0].mean()) for d in NS] for e in NS]
    # share of images whose MSE drops when the step count doubles (equal steps)
    drop = {}
    for m in ('euler', 'midpoint'):
        drop[m] = [float((g[m, b, b][:, 0] < g[m, a, a][:, 0]).mean()) for a, b in zip(NS, NS[1:])]
    r['drop_share'] = drop
    for (e, d, n) in ((8, 128, 64), (128, 8, 64)):
        q = np.log(g['midpoint', e, d][:, 0])-np.log(g['midpoint', n, n][:, 0])
        bs = [np.exp(q[rng.integers(0, len(q), len(q))].mean()) for _ in range(2000)]
        r['unequal_%d_%d_vs_%d' % (e, d, n)] = dict(ratio=float(np.exp(q.mean())), lo=float(np.percentile(bs, 2.5)),
                                                     hi=float(np.percentile(bs, 97.5)), worse_share=float((q > 0).mean()))
    recon[tag] = r
# 8-bit exact images, A128 midpoint 128/128
v = table('grid_A_128')
recon['A128']['exact8_images'] = sum(int(r['exact8_image']) for r in v if r['method'] == 'midpoint' and r['encoder_steps'] == r['decoder_steps'] == '128')
# reversible solver
ex = table('exact_A_128')
recon['reversible'] = {s: dict(mse=float(np.mean([float(r['mse']) for r in ex if r['scheme'] == 'reversible_heun_2state' and r['steps'] == s and r['precision'] == 'fp32'])),
                              mse64=float(np.mean([float(r['mse']) for r in ex if r['scheme'] == 'reversible_heun_2state' and r['steps'] == s and r['precision'] == 'fp64'])),
                              exact8=int(sum(int(r['exact8_image']) for r in ex if r['scheme'] == 'reversible_heun_2state' and r['steps'] == s and r['precision'] == 'fp32')))
                      for s in ('1', '16', '64')}
recon['reversible']['n'] = len([r for r in ex if r['scheme'] == 'reversible_heun_2state' and r['steps'] == '1' and r['precision'] == 'fp32'])
# training-updates ablation, equal steps midpoint
up = {}
for r in table('updates_A_128'):
    up.setdefault((int(r['updates']), r['method'], int(r['steps'])), []).append(float(r['mse']))
recon['updates'] = {'%d' % u: {m: {str(n): float(np.mean(up[u, m, n])) for n in (8, 128)} for m in ('euler', 'midpoint')} for u in (2000, 10000, 30000)}
# untrained network
gu = grid('untrained_128')
recon['untrained_midpoint64'] = float(gu['midpoint', 64, 64][:, 0].mean())
# codes: own-code quantization (C, m1, 128 px), PSNR mean of per-image
bits = {}
for r in table('bits_C_m1_128'):
    bits.setdefault((float(r['sigma']), r['representation'], int(r['bits'])), []).append(-10*np.log10(float(r['mse01_clipped'])+1e-12))
recon['bits'] = {'%g' % s: {rep: {str(b): float(np.mean(bits[s, rep, b])) for b in (4, 6, 8)} for rep in ('code', 'residual', 'x')} for s in SIG}
recon['bits_n'] = len({r['image'] for r in table('bits_C_m1_128')})
bitsA = {}
for r in table('bits_A_128'):
    bitsA.setdefault((r['representation'], int(r['bits'])), []).append(-10*np.log10(float(r['mse01_clipped'])+1e-12))
recon['bits_A'] = {rep: {str(b): float(np.mean(bitsA[rep, b])) for b in (4, 6, 8)} for rep in ('code', 'x')}
# conditional reading B: own code at y = x (m1) and code statistics of the 128-step code (A)
cod = [r for r in table('grid_A_128', 'codes.csv') if r['method'] == 'midpoint' and r['encoder_steps'] == '128']
recon['A128']['code_stats_E128'] = dict(std=float(np.mean([float(r['code_std']) for r in cod])),
                                        kurtosis=float(np.mean([float(r['code_kurtosis']) for r in cod])),
                                        lag1=float(np.mean([float(r['code_lag1']) for r in cod])))
# conditional readings with Method 1, equal steps (B: y = x, sigma = 0; C is in the loop above)
gb = grid('grid_B_m1_128')
recon['Bm1'] = {m: dict(mse=[float(gb[m, n, n][:, 0].mean()) for n in NS]) for m in ('euler', 'midpoint')}
recon['Bm1']['n'] = len(gb['euler', 1, 1])
# 2:1 step ratio against the even split (midpoint, geometric mean per image), all models
two, sixteen = {}, {'midpoint': [], 'euler': []}
for job in ('grid_A_64', 'grid_A_128', 'grid_B_m1_128', 'grid_C_m1_128', 'grid_B_m2j_128', 'grid_C_m2j_128'):
    g = grid(job)
    ratio = lambda m, e, d, n: float(np.exp((np.log(g[m, e, d][:, 0])-np.log(g[m, n, n][:, 0])).mean()))
    two[job] = {m: ratio(m, 64, 128, 64) for m in ('midpoint', 'euler')}
    for m in sixteen:
        sixteen[m] += [ratio(m, e, d, n) for e, d, n in ((8, 128, 64), (128, 8, 64), (4, 64, 32), (64, 4, 32), (2, 32, 16), (32, 2, 16))]
recon['two_to_one'] = two
recon['sixteen_to_one'] = {m: [min(v), max(v)] for m, v in sixteen.items()}
out['recon'] = recon
# Training set size and epochs
man = json.load(open(os.path.join(ROOT, 'server_files/final01_results/final01/datasets/full/manifest.json')))
cfg = json.load(open(os.path.join(ROOT, 'server_files/final02_results/final02/configs/train_m1_s2445.json')))
n_train = sum(r['split'] == 'train' for r in man['images'])
per_update = cfg['batch_size']*cfg['accumulation']
out['training'] = dict(images=n_train, images_per_update=per_update, updates=cfg['max_steps'], epochs=cfg['max_steps']*per_update/n_train,
                       learning_rate=cfg['learning_rate'], ema=cfg['final02']['ema_decay'], size=cfg['image_size'])
# Gap of the averaged flow outputs to Direct over sigma = 0.05 ... 0.4 (test)
out['gap_avg8'] = {k: [min(a-b for a, b in zip(sweep['direct'][1:], sweep[k][1:])), max(a-b for a, b in zip(sweep['direct'][1:], sweep[k][1:]))]
                   for k in ('m1_avg8', 'm2_avg8')}
# Naicheng, 256 px, 30k model, midpoint 128, 200 validation images: recomputed from the raw per-image file
NZ = zipfile.ZipFile(os.path.join(ROOT, 'server_files/EQ2445_2026-11-29_naicheng_results.zip'))
name = 'EQ2445_2026-11-29_naicheng_results/results/repo/contributions/naicheng/2026-11-22_D5_30k_midpoint128_val200/per_image.csv'
nr = [r for r in csv.DictReader(io.TextIOWrapper(NZ.open(name))) if r['bits'] == '4']
by = {c: {r['image']: float(r['total_reconstruction_mse']) for r in nr if r['code'] == c} for c in ('FM_r', 'residual_x_minus_y', 'identity_x')}
out['naicheng256_q4'] = dict(n=len(by['FM_r']), mse={c: float(np.mean(list(v.values()))) for c, v in by.items()},
                             wins_vs_residual=sum(by['FM_r'][i] < by['residual_x_minus_y'][i] for i in by['FM_r']),
                             wins_vs_x=sum(by['FM_r'][i] < by['identity_x'][i] for i in by['FM_r']))
# Method 1 vs the same images, 128 px val, random start vs own code (C) is measured on 10 PNG examples only -> not used here.
# ---- Experiment 2: perceptual metrics and the noise-free case against the number of steps (validation, seed 2445, 8 outputs)
L.R = os.path.join(ROOT, 'server_files/final02_results/final02/jobs')
STEPS = ['e1', 'e2', 'e4', 'e8', 'e12', 'e16', 'e32', 'e64', 'rk4_32']
exp2 = dict(steps=STEPS)
for m in ('m1', 'm2j'):
    r = L.results('deep_%s_s2445' % m)
    one = lambda v, sg, k: r[(v+'_mean1', sg)][k]
    exp2[m] = dict(lpips=[one(v, 0.2, 'lpips') for v in STEPS], dists=[one(v, 0.2, 'dists') for v in STEPS],
                   psnr_sigma0=[one(v, 0.0, 'psnr') for v in STEPS],
                   spread_over_centre_sigma0=[(one(v, 0.0, 'sample_variation')*8/7)/(one(v, 0.0, 'mean_image_mse')-one(v, 0.0, 'sample_variation')/7)
                                              for v in STEPS])
    for met in ('lpips', 'dists'):
        A = L.per_image('deep_%s_s2445' % m, met, 'e12_mean1', 0.2); B = L.per_image('deep_%s_s2445' % m, met, 'rk4_32_mean1', 0.2)
        exp2[m]['e12_to_rk4_'+met] = list(L.paired(A, B)[:3])
exp2['m2j_dists_e8_to_e32_seeds'] = []
for seed in SEEDS:
    A = L.per_image('eval_m2j_s%d_ema' % seed, 'dists', 'e8_mean1', 0.2); B = L.per_image('eval_m2j_s%d_ema' % seed, 'dists', 'e32_mean1', 0.2)
    exp2['m2j_dists_e8_to_e32_seeds'].append(list(L.paired(A, B)[:3]))
out['exp2'] = exp2

# ---- Experiment 5: linear fit at full precision (idea: Naicheng); the 21 points are checkpoints of five trainings
P3 = json.load(open(os.path.join(ROOT, 'meeting_1124/source/slide_numbers.json')))['d3']['points']
lo, ps = np.array([p['loss'] for p in P3]), np.array([p['psnr'] for p in P3])
runs = ['half' if '_b32_' in p['job'] else '2k' if '_d2k_' in p['job'] else p['job'].split('_s')[1][:4] for p in P3]


def fit(x, y):
    b, a = np.polyfit(x, y, 1)
    return dict(slope=float(b), intercept=float(a), r2=float(1-((y-a-b*x)**2).sum()/((y-y.mean())**2).sum()), n=len(x))


near = lo < 0.059
ranks = lambda v: np.array([np.mean(np.where(np.sort(v) == u)[0]) for u in v])
out['rq3'] = dict(all=fit(lo, ps), near=fit(lo[near], ps[near]), near_limit=0.059, points=len(P3), runs=len(set(runs)),
                  spearman=float(np.corrcoef(ranks(lo), ranks(ps))[0, 1]), loss_range=[float(lo.min()), float(lo.max())])

# ---- Backup: Naicheng's fixed-code decoder test (256 px, one validation image, midpoint, sigma 0.2), raw per-image files
base = 'EQ2445_2026-11-29_naicheng_results/results/repo/contributions/naicheng/'
off = list(csv.DictReader(io.TextIOWrapper(NZ.open(base+'2026-11-22_D5_offgrid4096_1/per_image.csv'))))
fc = list(csv.DictReader(io.TextIOWrapper(NZ.open(base+'2026-11-22_D5_fixed_code2048_1/per_image.csv'))))
fixed = {}
for k in ('10000', '30000'):
    o = [r for r in off if r['checkpoint_step'] == k][0]; f2 = [r for r in fc if r['checkpoint_step'] == k][0]
    assert o['fixed_encoder_steps'] == f2['fixed_encoder_steps'] == '512' and o['image'] == f2['image']
    fixed[k] = dict(to_x={**{str(n): float(f2['decoder_%d_recon_mse' % n]) for n in (256, 512)},
                          **{str(n): float(o['decoder_%d_recon_mse' % n]) for n in (1024, 1536, 2048, 3072, 4096)}},
                    to_4096={str(n): float(o['decoder_%d_vs_4096_mse' % n]) for n in (1024, 1536, 2048, 3072)})
    # the two files share D = 1024 and 2048: they must agree
    assert all(float(f2['decoder_%d_recon_mse' % n]) == fixed[k]['to_x'][str(n)] for n in (1024, 2048))
    assert min(fixed[k]['to_x'], key=fixed[k]['to_x'].get) == '512'
out['naicheng_fixed_code'] = fixed
out['source_hashes'] = dict(recon01_zip_sha256=__import__('hashlib').sha256(open(os.path.join(ROOT, 'server_files/recon01_results.zip'), 'rb').read()).hexdigest())
json.dump(out, open(os.path.join(HERE, 'final_numbers.json'), 'w'), indent=1)
for k in ('sweep',):
    print(json.dumps(out[k], indent=1)[:2500])
r = out['recon']
for t in ('A128', 'A64', 'Cm1'):
    print(t, 'n', r[t]['n'], 'euler mse', ['%.3g' % v for v in r[t]['euler']['mse']], 'mid', ['%.3g' % v for v in r[t]['midpoint']['mse']])
    print('   drop share midpoint', r[t]['drop_share']['midpoint'], 'euler', r[t]['drop_share']['euler'])
    print('   ', {k: v for k, v in r[t].items() if k.startswith('unequal')})
print(r['A128']['exact8_images'], r['A128']['code_stats_E128'])
print(r['reversible'], r['updates'], r['untrained_midpoint64'])
print(r['bits'], r['bits_A'], r['bits_n'])
