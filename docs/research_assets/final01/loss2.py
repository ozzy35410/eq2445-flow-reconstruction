from load import *
L={}
for p in sorted(glob.glob(R+'/loss_*/summary.json')):
    d=json.load(open(p)); n=os.path.basename(os.path.dirname(p))[5:]
    L[n]=d
    if 's2445' in n and ('u010000' in n): print(n, d['manifest_sha256'][:10], d['objective'])
def prof(n,s='0.2'):
    p=L[n]['field_loss'][s]['profile']; ks=sorted(p,key=float); return np.array([float(k) for k in ks]), np.array([p[k] for k in ks])
t,b10=prof('baseline_original_s2445_u010000')
pairs=[('baseline_original_s2445_u002000','baseline_original_s2445_u010000'),
       ('baseline_original_s2445_u000200','baseline_original_s2445_u002000'),
       ('zero_mixture_original_s2445_u010000','baseline_original_s2445_u010000'),
       ('baseline_original_s2446_u010000','baseline_original_s2445_u010000'),
       ('observed_jitter01_original_s2445_u002000','observed_jitter01_original_s2445_u010000')]
idx=[0,1,4,8,12,16,20,24,28,30,32]
print('t      '+' '.join(f'{t[i]:.3f}' for i in idx))
for a,b in pairs:
    _,A=prof(a);_,B=prof(b)
    print(f'{a[:28]}-{b[:12]} '+' '.join(f'{A[i]-B[i]:+.4f}' for i in idx), ' sum strat', round((A[1:]-B[1:]).mean(),5))
# fraction of reduction 2k->10k in t<0.5
_,A=prof('baseline_original_s2445_u002000'); _,B=prof('baseline_original_s2445_u010000')
dd=(A-B)[1:]; tt=t[1:]
print('share of 2k->10k improvement at t<0.25:', dd[tt<0.25].sum()/dd.sum(), ' t<0.5:', dd[tt<0.5].sum()/dd.sum())
# sigma dependence of t0 loss vs E1 mse
for n in ['baseline_original_s2445_u010000','zero_mixture_original_s2445_u010000','observed_jitter01_original_s2445_u010000']:
    print(n, {s: round(L[n]['field_loss'][s]['t0_mean'],5) for s in ('0.05','0.2','0.4')})
