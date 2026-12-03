"""Pre-registered contrasts 1-5 on the test split (per seed, paired bootstrap 95% CI, 4000 resamples), with validation."""
from test_table import *
C = [(1, 'psnr', 1, ('m3', 'direct'), ('m2j', 'e2_mean8')), (2, 'psnr', 1, ('m3', 'direct'), ('m1', 'e2_mean8')),
     (3, 'lpips', 1000, ('m3', 'direct'), ('m2j', 'e32_mean1')), (4, 'dists', 1000, ('m3', 'direct'), ('m2j', 'e32_mean1'))]
verdicts = {}
for n, metric, sc, (ma, va), (mb, vb) in C:
    print(f'\n=== Contrast {n}: {metric} {mb}:{vb} - {ma}:{va}  (x{sc}); per seed: test mean [95% CI]  | validation mean')
    for s in SIG:
        cells, signs = [], []
        for seed in SEEDS:
            a = img(f'test_{ma}_s{seed}', TEST, metric, va, s); b = img(f'test_{mb}_s{seed}', TEST, metric, vb, s)
            mu, lo, hi, k = L.paired(a, b, n=4000)
            av = img(f'eval_{ma}_s{seed}_ema', VAL, metric, va, s); bv = img(f'eval_{mb}_s{seed}_ema', VAL, metric, vb, s)
            vmu = L.paired(av, bv, n=10)[0]
            cells.append(f'{mu*sc:+7.3f} [{lo*sc:+.3f},{hi*sc:+.3f}] |v {vmu*sc:+.3f}')
            signs.append('+' if lo > 0 else '-' if hi < 0 else '0')
        verdicts[(n, s)] = ''.join(signs)
        print(f'  s={s:<4} ' + '   '.join(cells) + f'   signs {"".join(signs)}')
print('\n=== Contrast 5: PSNR at sigma = 0, ordering Direct > M2j e2_mean8 > M1 e2_mean8, per seed')
for seed in SEEDS:
    d = res(f'test_m3_s{seed}', TEST)[('direct', 0.0)]['psnr']; j = res(f'test_m2j_s{seed}', TEST)[('e2_mean8', 0.0)]['psnr']
    m = res(f'test_m1_s{seed}', TEST)[('e2_mean8', 0.0)]['psnr']
    a = img(f'test_m3_s{seed}', TEST, 'psnr', 'direct', 0.0); b = img(f'test_m2j_s{seed}', TEST, 'psnr', 'e2_mean8', 0.0)
    c = img(f'test_m1_s{seed}', TEST, 'psnr', 'e2_mean8', 0.0)
    print(f'  seed {seed}: Direct {d:.2f} > M2j {j:.2f} > M1 {m:.2f}: {d > j > m}; paired M2j-Direct {L.paired(a, b)[0]:+.2f} [{L.paired(a, b)[1]:+.2f},{L.paired(a, b)[2]:+.2f}], M1-M2j {L.paired(b, c)[0]:+.2f} [{L.paired(b, c)[1]:+.2f},{L.paired(b, c)[2]:+.2f}]')
