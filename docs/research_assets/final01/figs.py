from load import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=os.path.dirname(os.path.abspath(__file__))
D = {l: deep(l) for l in LABELS}
NG=[1,2,3,4,6,8,12,16,32,64,128]
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
# F3a: decomposition vs N at sigma .2 (Method 1 baseline, 3 seeds)
fig,axes=plt.subplots(1,3,figsize=(11,3.4))
for ax,(l,sigma,title) in zip(axes,[('baseline',0.2,'Method 1, σ = 0.2'),('observed_jitter01',0.2,'Method 2(j), σ = 0.2'),('zero_mixture',0.0,'Method 1 + clean mixture, σ = 0')]):
    dm=stat(D['direct'][('direct',0.2)],'raw_mse')[0]
    scale = dm if sigma==0.2 else 1
    ind=[];b2=[];var=[]
    for N in NG:
        r=D[l][(f'e{N}_mean1',sigma)]
        m8=stat(r,'mean_image_mse')[0]; sv=stat(r,'sample_variation')[0]
        ind.append(stat(r,'mean_individual_mse')[0]); var.append(sv*8/7); b2.append(m8-sv/7)
    ind,b2,var=[np.array(a)/scale for a in (ind,b2,var)]
    ax.plot(NG,ind,'o-',color='#1f4e79',label='single output error')
    ax.plot(NG,b2,'s-',color='#c55a11',label='error of the sample mean (bias²)')
    ax.plot(NG,var,'^-',color='#548235',label='spread between outputs')
    if sigma==0.2:
        ax.axhline(1,color='k',lw=.8,ls='--'); ax.text(1.05,0.9,'direct U-Net (≈ MMSE)',fontsize=8)
        ax.axhline(2,color='grey',lw=.8,ls=':'); ax.text(1.05,2.05,'2 × MMSE (exact posterior sample)',fontsize=8,color='grey'); ax.set_ylim(0,2.35)
        ax.set_ylabel('MSE / direct-U-Net MSE')
    else:
        ax.set_ylabel('MSE ([−1, 1] units)')
    ax.set_xscale('log',basex=2); ax.set_xticks(NG); ax.set_xticklabels(NG,fontsize=7)
    ax.set_xlabel('Euler steps N'); ax.set_title(title)
    if sigma!=0.2: ax.set_ylim(0,None)
h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,fontsize=8,frameon=False)
fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig(OUT+'/f3_euler_decomposition.png',dpi=180); fig.savefig(OUT+'/f3_euler_decomposition.pdf')
# PSNR + perceptual vs N
fig,axes=plt.subplots(1,3,figsize=(11,3.7))
cols={'baseline':'#1f4e79','zero_mixture':'#7f7f7f','observed_jitter01':'#c55a11'}
names={'baseline':'Method 1','zero_mixture':'Method 1 + clean mix','observed_jitter01':'Method 2(j)'}
for ax,metric in zip(axes,['psnr','dists','lpips']):
    for l in cols:
        for k,ls in ((1,'-'),(8,'--')):
            v=[stat(D[l][(f'e{N}_mean{k}',0.2)],metric)[0] for N in NG]
            ax.plot(NG,v,ls,marker='o',ms=3,color=cols[l],label=f'{names[l]}, K={k}')
    dv=stat(D['direct'][('direct',0.2)],metric)[0]
    ax.axhline(dv,color='k',lw=.8,ls=':',label='direct U-Net')
    ax.set_xscale('log',basex=2); ax.set_xticks(NG); ax.set_xticklabels(NG,fontsize=7); ax.set_xlabel('Euler steps N')
    ax.set_title({'psnr':'PSNR (dB) ↑','dists':'DISTS ↓','lpips':'LPIPS ↓'}[metric]+', σ = 0.2')
h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=4,fontsize=7.5,frameon=False)
fig.tight_layout(rect=(0,0.12,1,1)); fig.savefig(OUT+'/f3_euler_metrics.png',dpi=180)
# D0 bars
fig,ax=plt.subplots(figsize=(7.5,3.2))
items=[('Method 1\nnormal','baseline','e8_mean1','e32_mean8'),('Method 1\nclean mix','zero_mixture','e8_mean1','e32_mean8'),
       ('Method 2(j)','observed_jitter01','e1_mean1','e1_mean8'),('Method 2\n(plain y)','observed','e1_mean1',None),('Method 3\ndirect','direct','direct',None)]
x=np.arange(len(items))
for i,(lab,l,v1,v8) in enumerate(items):
    m,sd,_=stat(D[l][(v1,0.0)],'psnr'); ax.bar(i-0.18,m,0.34,yerr=sd,color='#1f4e79' if l=='zero_mixture' else '#9dc3e6',capsize=2)
    ax.text(i-0.18,m+0.6,f'{m:.1f}',ha='center',fontsize=7.5)
    if v8:
        m,sd,_=stat(D[l][(v8,0.0)],'psnr'); ax.bar(i+0.18,m,0.34,yerr=sd,color='#c55a11' if l=='zero_mixture' else '#f4b183',capsize=2)
        ax.text(i+0.18,m+0.6,f'{m:.1f}',ha='center',fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels([i[0] for i in items],fontsize=8); ax.set_ylim(25,45); ax.set_ylabel('PSNR at σ = 0 (y = x), dB')
ax.set_title('Noise-free ceiling (D0), 64 px, 200 val images, 3 seeds. Light = σ = 0 never seen in training',fontsize=8.5)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color='#9dc3e6',label='single output'),Patch(color='#f4b183',label='mean of 8 outputs')],fontsize=7.5,frameon=False,loc='upper right')
fig.tight_layout(); fig.savefig(OUT+'/d0_ceiling.png',dpi=180)
# D3 loss profile difference
L={}
for p in sorted(glob.glob(R+'/loss_*/summary.json')):
    d=json.load(open(p)); L[os.path.basename(os.path.dirname(p))[5:]]=d['field_loss']['0.2']['profile']
def prof(n):
    p=L[n]; ks=sorted(p,key=float); return np.array([float(k) for k in ks]),np.array([p[k] for k in ks])
fig,axes=plt.subplots(1,2,figsize=(9,3.2))
for n,c,lab in [('baseline_original_s2445_u000200','#bdd7ee','M1, 200 updates'),('baseline_original_s2445_u002000','#6fa8dc','M1, 2k'),('baseline_original_s2445_u010000','#1f4e79','M1, 10k'),('observed_jitter01_original_s2445_u010000','#c55a11','M2(j), 10k')]:
    t,v=prof(n); axes[0].plot(t,v,'-',color=c,label=lab)
axes[0].set_yscale('log'); axes[0].set_xlabel('t'); axes[0].set_ylabel('CFM loss on fixed samples'); axes[0].legend(fontsize=7,frameon=False); axes[0].set_title('Loss profile over t, σ = 0.2 (includes the constant)',fontsize=8.5)
t,b=prof('baseline_original_s2445_u010000')
for n,c,lab in [('baseline_original_s2445_u002000','#6fa8dc','2k − 10k'),('zero_mixture_original_s2445_u010000','#7f7f7f','clean mix − normal (10k)'),('baseline_original_s2446_u010000','#a9d18e','seed 2446 − seed 2445')]:
    _,v=prof(n); axes[1].plot(t,v-b,'o-',ms=2.5,color=c,label=lab)
axes[1].axhline(0,color='k',lw=.6); axes[1].set_yscale('symlog',linthreshy=1e-3); axes[1].set_xlabel('t'); axes[1].set_ylabel('Δ loss = Δ field error')
axes[1].legend(fontsize=7,frameon=False); axes[1].set_title('Differences: the constant cancels (Method 1)',fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT+'/d3_field_error.png',dpi=180)
print('ok')
