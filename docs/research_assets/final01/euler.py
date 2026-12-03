from load import *
D = {l: deep(l) for l in LABELS}
NG = [1,2,3,4,6,8,12,16,32,64,128]
for sigma in (0.0, 0.05, 0.2, 0.4):
    dmse = stat(D['direct'][('direct', sigma)], 'raw_mse')[0]
    print(f'\n=== sigma={sigma}: direct raw_mse={dmse:.5f} ({-10*np.log10(dmse/4):.2f} dB)')
    print('label        N   indiv/dir  bias2/dir  var/dir  var/bias2  mean8/dir solver_to_ref  corrS  corrM')
    for l in ['baseline','zero_mixture','observed_jitter01']:
        for N in NG + ['rk4']:
            key = ('rk4_64_mean1' if N=='rk4' else f'e{N}_mean1', sigma)
            if key not in D[l]: continue
            rows = D[l][key]
            ind = stat(rows,'mean_individual_mse')[0]; m8 = stat(rows,'mean_image_mse')[0]; sv = stat(rows,'sample_variation')[0]
            var = sv*8/7; b2 = m8 - sv/7
            sol = stat(rows,'solver_mse_to_reference')[0] if rows[0].get('solver_mse_to_reference') is not None else float('nan')
            cs = stat(rows,'spread_error_corr_single')[0] if rows[0].get('spread_error_corr_single') is not None else float('nan')
            cm = stat(rows,'spread_error_corr_mean')[0] if rows[0].get('spread_error_corr_mean') is not None else float('nan')
            print(f'{l[:12]:12s} {str(N):>4s} {ind/dmse:9.2f} {b2/dmse:9.2f} {var/dmse:8.2f} {var/b2:9.2f} {m8/dmse:9.2f} {sol:12.2e} {cs:6.2f} {cm:6.2f}')
