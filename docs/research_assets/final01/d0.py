from load import *
D = {l: deep(l) for l in LABELS}
for sigma in (0.0, 0.05, 0.2, 0.4):
    print(f'\n=== sigma={sigma}  PSNR mean±sd over 3 seeds  (DISTS, LPIPS)')
    variants = ['e1_mean1','e2_mean1','e4_mean1','e8_mean1','e32_mean1','e128_mean1','rk4_64_mean1','e1_mean8','e8_mean8','e32_mean8','rk4_64_mean8','z0_e1','z0_e2','z0_e8','z0_e32','direct']
    print(f"{'variant':14s}" + ''.join(f'{l[:16]:>26s}' for l in LABELS))
    for v in variants:
        line = f'{v:14s}'
        for l in LABELS:
            rows = D[l].get((v, sigma))
            if not rows: line += f"{'-':>26s}"; continue
            m, sd, n = stat(rows, 'psnr'); dm, _, _ = stat(rows, 'dists'); lm, _, _ = stat(rows, 'lpips')
            line += f'{m:7.2f}±{sd:4.2f} ({dm:.3f},{lm:.3f})'
        print(line)
    print('input PSNR', [round(stat(D['baseline'][('e1_mean1', sigma)], 'input_psnr')[0],2) if sigma>0 else 'inf'])
