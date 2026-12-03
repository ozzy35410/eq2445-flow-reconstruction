from load import *
rows=[]
for p in sorted(glob.glob(R+'/loss_*/summary.json')):
    d=json.load(open(p)); name=os.path.basename(os.path.dirname(p))
    res={(r['variant'],r['sigma']):{k:v['mean'] for k,v in r['scores'].items()} for r in d['results']}
    fl=d['field_loss']
    rows.append((name,d['optimizer_updates'],fl,res))
print(f"{'job':48s} upd  L(.05) L(.2) L(.4)  L0(.2)  | psnr s0.2: e1 e2 e8 e32 e8m4 | s0: e1 e8 e32")
for name,u,fl,res in rows:
    print(f"{name[5:]:48s} {u:5d} {fl['0.05']['stratified_mean']:.4f} {fl['0.2']['stratified_mean']:.4f} {fl['0.4']['stratified_mean']:.4f} {fl['0.2']['t0_mean']:.4f} | "
          + ' '.join(f"{res[(v,0.2)]['psnr']:.2f}" for v in ('e1_mean1','e2_mean1','e8_mean1','e32_mean1','e8_mean4'))
          + ' | ' + ' '.join(f"{res[(v,0.0)]['psnr']:.2f}" for v in ('e1_mean1','e8_mean1','e32_mean1')))
# profile vs t at sigma .2 for 10k models
print('\nprofile t -> loss (sigma=0.2)')
sel=[r for r in rows if r[1]==10000 and 's2445' in r[0]]
ts=list(sel[0][2]['0.2']['profile'].keys())
for t in ts[::4]+[ts[-1]]:
    print(f'{float(t):.3f} '+' '.join(f"{r[2]['0.2']['profile'][t]:.4f}" for r in sel), [r[0][5:30] for r in sel] if t==ts[0] else '')
# correlation loss vs psnr across checkpoints (sigma .2), within label family
import itertools
def corr(a,b):
    a=np.array(a);b=np.array(b); return np.corrcoef(a,b)[0,1]
for v in ('e1_mean1','e2_mean1','e8_mean1','e32_mean1','e8_mean4'):
    L=[r[2]['0.2']['stratified_mean'] for r in rows]; Pp=[r[3][(v,0.2)]['psnr'] for r in rows]
    M=[r[3][(v,0.2)]['mse'] for r in rows]
    print(v,'corr(loss, psnr) all 20 =',round(corr(L,Pp),3),' corr(loss,mse)=',round(corr(L,M),3))
