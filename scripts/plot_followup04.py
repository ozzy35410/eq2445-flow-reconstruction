"""Standalone scientific figures from independently audited Followup04 records."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',type=Path,default=Path('artifacts/followup04_review/analysis.json'))
    parser.add_argument('--zip',type=Path,default=Path('server_files/followup04.zip'))
    parser.add_argument('--out',type=Path,default=Path('reports/followup04/figures'))
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    data=json.loads(a.analysis.read_text());cases=data['cases']
    labels=['baseline','observed','zero_mixture','observed_jitter01']
    names={'baseline':'Independent z','observed':'Observed y','zero_mixture':'z + clean mixture',
           'observed_jitter01':'y + 0.1z (pilot)','unconditional':'Unconditional'}
    colors=dict(zip(labels,['#2463a6','#d87423','#20845b','#8755ad']));colors['unconditional']='#606b74'
    def save(fig,name):
        for ext in ('png','pdf'):fig.savefig(a.out/(name+'.'+ext),bbox_inches='tight')
        plt.close(fig)
    def case(label,updates=10000,variant='e32',sigma=.2):
        return next(r for r in cases if r['label']==label and r['training_seed']==2445 and r['optimizer_updates']==updates
                    and r['variant']==variant and r['sigma']==sigma and r['family']=='generation' and not r['job'].startswith('noise_'))
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for row,sigma in enumerate((.05,.2)):
        for col,metric in enumerate(('psnr','dists','lpips')):
            ax=axes[row,col]
            for label in labels:
                ax.plot([200,2000,10000],[case(label,t,sigma=sigma)[metric] for t in (200,2000,10000)],
                        'o-',color=colors[label],label=names[label])
            ax.axhline(case('baseline',sigma=sigma)['input_'+metric],color='#78818c',ls=':',lw=1,label='Noisy input')
            ax.set_xscale('log');ax.set_xticks([200,2000,10000]);ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.set_title('sigma %g | %s %s'%(sigma,metric.upper(),'up' if metric=='psnr' else 'down'))
            ax.grid(alpha=.15);ax.set_xlabel('Optimizer updates')
    handles,leg=axes[0,0].get_legend_handles_labels();fig.legend(handles,leg,loc='lower center',ncol=5,bbox_to_anchor=(.5,.01))
    fig.suptitle('Training progress at fixed Euler 32; 200 validation images, seed 2445')
    fig.tight_layout(rect=(0,.07,1,.95));save(fig,'training_progress')

    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for row,sigma in enumerate((.05,.2)):
        for col,metric in enumerate(('psnr','dists','lpips')):
            ax=axes[row,col]
            for x,label in enumerate(labels):
                item=next(r for r in data['training_seed_summary'] if r['label']==label and r['optimizer_updates']==10000 and r['variant']=='e8' and r['sigma']==sigma)
                score=item['scores'][metric]
                ax.bar(x,score['mean'],color=colors[label],alpha=.8)
                if score.get('seed_sd') is not None:ax.errorbar(x,score['mean'],yerr=score['seed_sd'],fmt='none',color='#243340',capsize=4)
            ax.set_xticks(range(4));ax.set_xticklabels(['z\n(n=3)','y\n(n=3)','z + clean\n(n=3)','y + 0.1z\n(n=1)'])
            ax.set_title('sigma %g | %s %s'%(sigma,metric.upper(),'up' if metric=='psnr' else 'down'));ax.grid(axis='y',alpha=.15)
    fig.suptitle('Euler 8 at 10k updates: training-seed mean and SD; pilot has no seed SD')
    fig.tight_layout(rect=(0,0,1,.95));save(fig,'training_seed_comparison')

    code=[r for r in cases if r['job'].startswith('code_')]
    def cc(label,variant):return next(r for r in code if r['label']==label and r['variant']==variant)
    fig,axes=plt.subplots(1,3,figsize=(15,4.8))
    for label in labels+['unconditional']:
        axes[0].plot([8,12,16],[cc(label,'q%d_r6'%b)['psnr'] for b in (8,12,16)],'o-',color=colors[label],label=names[label])
        eps=[1e-4,1e-3,1e-2]
        axes[1].plot(eps,[cc(label,'noise_%g_s0'%e)['rms_amplification'] for e in eps],'o-',color=colors[label])
    axes[0].set(xlabel='Simulated code bits (fixed range +/-6)',ylabel='Roundtrip PSNR (dB)',xticks=[8,12,16])
    axes[1].set(xscale='log',yscale='log',xlabel='Added code noise scale',ylabel='RMS output change / RMS code change')
    for i,label in enumerate(['baseline','observed','observed_jitter01']):
        axes[2].bar(np.array([0,1,2])+(i-1)*.25,[cc(label,v)['psnr'] for v in ('float','q8_r6','q8_maxabs')],width=.25,color=colors[label],label=names[label])
    axes[2].set(xticks=[0,1,2],xticklabels=['Float','8-bit\nfixed +/-6','8-bit\nmax-absolute'],ylabel='Roundtrip PSNR (dB)')
    for ax in axes:ax.grid(alpha=.15)
    handles,leg=axes[0].get_legend_handles_labels();fig.legend(handles,leg,loc='lower center',ncol=5,bbox_to_anchor=(.5,.005))
    fig.suptitle('Analysis/synthesis code diagnostics: 40 balanced images, midpoint 100 each way')
    fig.tight_layout(rect=(0,.12,1,.93));save(fig,'code_sensitivity')

    numerical=[r for r in cases if r['family']=='numerical' and r['sigma']==.2]
    nfe={'e400':400,'e401':401,'e400_jitter':400,'e1600':1600,'e3200':3200,'m1600':3200,'rk4_1600':6400}
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    axes[0].set(xscale='log',yscale='log',xlim=(350,4500),ylim=(5e-12,2e-6))
    for variant,marker,color in [('e400','o','#2463a6'),('e401','s','#d87423'),('e400_jitter','^','#8755ad'),('e1600','o','#2463a6'),('e3200','o','#2463a6'),('m1600','D','#20845b')]:
        r=next(r for r in numerical if r['variant']==variant)
        axes[0].scatter(nfe[variant],r['numerical_reference_mse'],marker=marker,color=color,s=55)
        if variant not in ('e401','e400_jitter'):
            title='E400 / E401 / jitter' if variant=='e400' else variant
            axes[0].annotate(title,(nfe[variant],r['numerical_reference_mse']),xytext=(5,5),textcoords='offset points',fontsize=8)
    axes[0].set(xscale='log',yscale='log',xlabel='Velocity evaluations (NFE)',ylabel='Raw-state MSE to finite RK4-1600',title='Numerical agreement improves')
    psnr={r['variant']:r['psnr'] for r in numerical}
    for e in data['comparisons']:
        if e['kind']=='numerical_matched_subset':
            delta=next(r['delta'] for r in e['results'] if r['sigma']==.2 and r['metric']=='psnr')
            psnr[e['left']]=psnr['rk4_1600']+delta
    x=[8,32,400,401,1600,3200];ys=[psnr[v] for v in ['e8','e32','e400','e401','e1600','e3200']]
    axes[1].plot(x,ys,'o-',color=colors['baseline'],label='Euler')
    axes[1].plot([8,32,3200],[psnr[v] for v in ['m4','m16','m1600']],'D--',color=colors['zero_mixture'],label='Midpoint')
    axes[1].scatter([6400],[psnr['rk4_1600']],marker='*',s=120,color='#d87423',label='RK4-1600')
    axes[1].set(xscale='log',xlabel='Velocity evaluations (NFE)',ylabel='PSNR to clean image (dB)',title='Photo score does not improve');axes[1].legend()
    for ax in axes:ax.grid(alpha=.15)
    fig.suptitle('Same 20 validation images, sigma .2, baseline seed 2445; finite reference')
    fig.tight_layout(rect=(0,0,1,.93));save(fig,'numerical_convergence')

    fixed=['n03000684/n03000684_10248.JPEG','n03417042/n03417042_10108.JPEG'];selections=[]
    with zipfile.ZipFile(a.zip) as z:
        prefix='followup04/evaluations/'
        def panel(job,variant,image,sigma):
            items=json.loads(z.read(prefix+job+'/example_selection.json'))
            entry=next(e for e in items if e['image']==image and e['variant']==variant and e['sigma']==sigma)
            selections.append(dict(job=job,**entry))
            return np.asarray(Image.open(BytesIO(z.read(prefix+job+'/'+entry['path']))).convert('RGB'))
        fig,axes=plt.subplots(2,6,figsize=(14,5))
        headers=['Reference','Observed','z: 200 updates','z: 2,000 updates','z: 10,000 updates','z + clean: 10,000']
        for row,image in enumerate(fixed):
            p=panel('progress_baseline_s2445_u000200','e32',image,.05)
            views=[p[:,:64],p[:,64:128],p[:,128:]]
            views += [panel('progress_baseline_s2445_u%06d'%t,'e32',image,.05)[:,128:] for t in (2000,10000)]
            views.append(panel('progress_zero_mixture_s2445_u010000','e32',image,.05)[:,128:])
            for col,v in enumerate(views):axes[row,col].imshow(v,interpolation='nearest');axes[row,col].axis('off')
        for ax,title in zip(axes[0],headers):ax.set_title(title,fontsize=10)
        fig.suptitle('Low-noise examples: sigma .05, fixed Euler 32, same images as the meeting deck')
        fig.tight_layout(rect=(0,.04,1,.94));fig.text(.5,.015,'64x64 stored pixels enlarged. PNGs are illustrative; scores use float images. Fixed selection, not best cases.',ha='center',fontsize=9)
        save(fig,'low_noise_examples')
        fig,axes=plt.subplots(2,8,figsize=(16,4.7))
        headers=['Reference','y code: float','y code: 8-bit','y code: 12-bit','y code: 16-bit','y code: 8-bit\nmax-absolute','y+0.1z code:\n8-bit','z code: 8-bit']
        for row,image in enumerate(fixed):
            p=panel('code_observed','float',image,.2)
            views=[p[:,:64],p[:,128:]]
            views += [panel('code_observed',v,image,.2)[:,128:] for v in ('q8_r6','q12_r6','q16_r6','q8_maxabs')]
            views += [panel('code_'+label,'q8_r6',image,.2)[:,128:] for label in ('observed_jitter01','baseline')]
            for col,v in enumerate(views):axes[row,col].imshow(v,interpolation='nearest');axes[row,col].axis('off')
        for ax,title in zip(axes[0],headers):ax.set_title(title,fontsize=9)
        fig.suptitle('The encoder sees the original; small code rounding can disrupt observed-start synthesis')
        fig.tight_layout(rect=(0,.04,1,.91));fig.text(.5,.015,'Midpoint 100 each way, sigma .2. Fixed +/-6 range except max-absolute. Conditional decoders also receive y.',ha='center',fontsize=9)
        save(fig,'code_examples')
    (a.out.parent/'figure_selection.json').write_text(json.dumps(selections,indent=2)+'\n')
    print('Saved six standalone PNG/PDF figures to',a.out)


if __name__=='__main__':main()
