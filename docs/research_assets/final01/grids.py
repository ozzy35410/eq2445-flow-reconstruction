from load import *
D = {l: deep(l) for l in LABELS}
for sigma in (0.0, 0.2):
    print(f'\n=== sigma={sigma} grids, PSNR K=1 / K=4 (mean of 3 seeds)')
    for l in ['baseline','zero_mixture','observed_jitter01']:
        for N in (2,4,8):
            line=f'{l[:12]:12s} N={N}'
            for g in ('e','early','late'):
                k1 = stat(D[l][(f'{g}{N}_mean1',sigma)],'psnr')[0]
                k4 = stat(D[l][(f'{g}{N}_mean4',sigma)],'psnr')[0]
                rows=D[l][(f'{g}{N}_mean1',sigma)]
                sv = stat(rows,'sample_variation')[0]; m=stat(rows,'mean_image_mse')[0]
                line += f' | {g:5s} {k1:6.2f}/{k4:6.2f} sv={sv:.5f} m={m:.5f}'
            print(line)
print('\n=== time per batch of 8 outputs (s), NFE')
for N in (1,8,32,128):
    print(N, round(stat(D['baseline'][(f'e{N}_mean1',0.2)],'batch_seconds')[0],3))
