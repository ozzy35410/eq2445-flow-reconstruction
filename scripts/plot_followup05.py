"""Scientific figures from the audited Followup05 measurements, not screenshots."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis',type=Path,default=Path('artifacts/followup05_review/analysis.json'))
    p.add_argument('--zip',type=Path,default=Path('server_files/followup05_results.zip'))
    p.add_argument('--out',type=Path,default=Path('reports/followup05/figures'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    data=json.loads(a.analysis.read_text());cases=data['cases']
    labels=['baseline','zero_mixture','observed_jitter01','direct']
    colors=dict(baseline='#2463a6',zero_mixture='#20845b',observed_jitter01='#8755ad',direct='#c45225',observed='#8d8d8d')
    titles=dict(baseline='FM z / Euler 8',zero_mixture='FM z + clean / Euler 8',observed_jitter01='FM y+0.1z / Euler 8',direct='Direct / 1 call',observed='FM y')
    def save(fig,name):
        for ext in ('png','pdf'):fig.savefig(a.out/(name+'.'+ext),bbox_inches='tight')
        plt.close(fig)
    def variant(label):return 'direct' if label=='direct' else 'e8'
    def case(label,updates=10000,sigma=.2,method=None,dataset='original',size=64):
        return next(r for r in cases if r['label']==label and r['dataset']==dataset and r['image_size']==size and r['training_seed']==2445
            and r['optimizer_updates']==updates and r['sigma']==sigma and r['variant']==(method or variant(label)) and r['family']=='generation')
    def summary(label,sigma,metric):
        row=next(s for s in data['training_seed_summary'] if s['label']==label and s['dataset']=='original' and s['image_size']==64
            and s['optimizer_updates']==10000 and s['family']=='generation' and s['sigma']==sigma and s['variant']==variant(label))
        return row['scores'][metric]
    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    for ax,metric in zip(axes,['psnr','dists','lpips']):
        for label in labels:
            sigmas=[.05,.2,.4];stats=[summary(label,s,metric) for s in sigmas]
            ax.errorbar(sigmas,[s['mean'] for s in stats],yerr=[s['seed_sd'] for s in stats],fmt='o-',capsize=3,color=colors[label],label=titles[label])
        ax.set(title=metric.upper()+(' up' if metric=='psnr' else ' down'),xlabel='Observation sigma',xticks=[.05,.2,.4]);ax.grid(alpha=.15)
    handles,names=axes[0].get_legend_handles_labels();fig.legend(handles,names,loc='lower center',ncol=2,bbox_to_anchor=(.5,.01))
    fig.suptitle('10k updates, original 2k training images, 64x64: mean and SD across 3 training seeds')
    fig.tight_layout(rect=(0,.18,1,.94));save(fig,'quality_across_noise')

    fig,axes=plt.subplots(1,3,figsize=(13,4.3))
    for ax,metric in zip(axes,['psnr','dists','lpips']):
        for label in ['baseline','observed_jitter01','direct']:
            method='direct' if label=='direct' else 'e32'
            ax.plot([200,2000,10000],[case(label,t,method=method)[metric] for t in [200,2000,10000]],'o-',color=colors[label],
                label=titles[label].replace('Euler 8','Euler 32'))
        ax.set_xscale('log');ax.set_xticks([200,2000,10000]);ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set(title=metric.upper()+(' up' if metric=='psnr' else ' down'),xlabel='Optimizer updates');ax.grid(alpha=.15)
    handles,names=axes[0].get_legend_handles_labels();fig.legend(handles,names,loc='lower center',ncol=3,bbox_to_anchor=(.5,.01))
    fig.suptitle('Training progress, seed 2445, sigma .2: direct baseline vs fixed Euler-32 FM')
    fig.tight_layout(rect=(0,.1,1,.93));save(fig,'training_progress')

    fig,axes=plt.subplots(1,2,figsize=(12,4.7));lat=data['latency']
    selected=[next(r for r in lat if r['label']==label and r['variant']==v) for label,v in [('baseline','e8'),('baseline','e32'),('direct','direct')]]
    axes[0].bar(range(3),[s['mean_ms'] for s in selected],color=[colors['baseline'],colors['baseline'],colors['direct']])
    axes[0].set(xticks=range(3),xticklabels=['FM z\nEuler 8','FM z\nEuler 32','Direct\n1 call'],ylabel='Mean sampling time (ms)')
    for i,s in enumerate(selected):axes[0].annotate('%.2f ms'%s['mean_ms'],(i,s['mean_ms']),xytext=(0,5),textcoords='offset points',ha='center')
    axes[0].set_ylim(0,max(r['mean_ms'] for r in selected)*1.2)
    for label in ['baseline','observed','zero_mixture','observed_jitter01','direct']:
        for method in (['direct'] if label=='direct' else ['e8','e32']):
            row=next(r for r in lat if r['label']==label and r['variant']==method)
            axes[1].scatter(row['mean_ms'],case(label,method=method)['psnr'],color=colors[label],marker='D' if method=='e32' else 'o',s=65,
                label=titles[label].split(' / ')[0] if method in ('e8','direct') else None)
    axes[1].set(xscale='log',xlabel='Mean sampling time (ms, log scale)',ylabel='PSNR at sigma .2 (dB)')
    axes[1].legend(fontsize=8);axes[1].text(.02,.02,'Circle: Euler 8 or direct; diamond: Euler 32',transform=axes[1].transAxes,fontsize=8)
    for ax in axes:ax.grid(alpha=.15)
    fig.suptitle('Matched FP32 benchmark: seed 2445, 20 images x 5 interleaved repeats, same MIG GPU')
    fig.tight_layout(rect=(0,0,1,.93));save(fig,'quality_and_latency')

    fig,axes=plt.subplots(1,3,figsize=(14,4.6))
    methods=[('baseline','e8'),('baseline','e32'),('direct','direct')]
    for col,metric in enumerate(['psnr','dists','lpips']):
        ax=axes[col]
        for index,(label,v) in enumerate(methods):
            effect=next(e for e in data['comparisons'] if e['kind']=='training_data' and e['optimizer_updates']==10000 and e['left']==label+':'+v+':6000')
            rows=[next(r for r in effect['results'] if r['sigma']==s and r['metric']==metric) for s in [.05,.2,.4]]
            y=np.array([r['delta'] for r in rows]);low=np.array([r['ci95'][0] for r in rows]);high=np.array([r['ci95'][1] for r in rows])
            ax.errorbar(np.array([0,1,2])+(index-1)*.15,y,yerr=np.array([y-low,high-y]),fmt=['o','D','s'][index],capsize=4,
                color=[colors['baseline'],'#729bbf',colors['direct']][index],label=('FM '+v) if label=='baseline' else 'Direct')
        ax.axhline(0,color='#666666',lw=.8);ax.set(xticks=[0,1,2],xticklabels=['.05','.2','.4'],xlabel='Sigma',title=metric.upper()+(' up: positive better' if metric=='psnr' else ' down: negative better'))
        ax.grid(alpha=.15)
    handles,names=axes[0].get_legend_handles_labels();fig.legend(handles,names,loc='lower center',ncol=3,bbox_to_anchor=(.5,.01))
    fig.suptitle('6k minus 2k training images, same 10k-update budget: paired 95% image-bootstrap intervals')
    fig.tight_layout(rect=(0,.1,1,.93));save(fig,'training_data_effect')

    resources=[next(r for r in data['audit']['training_resources'] if r['dataset']=='source320' and r['image_size']==size) for size in [64,128,256]]
    fig,axes=plt.subplots(1,3,figsize=(13,4.3))
    vals=[[r['mean_update_seconds'] for r in resources],[r['peak_allocated_mib'] for r in resources],[r['loop_seconds']/60 for r in resources]]
    for ax,yy,title in zip(axes,vals,['Mean seconds / optimizer update','Peak PyTorch allocation (MiB)','Loop minutes / 2k updates']):
        ax.bar([0,1,2],yy,color=['#729bbf','#2463a6','#163b67']);ax.set(xticks=[0,1,2],xticklabels=['64','128','256'],xlabel='Native image size',title=title)
        ax.grid(axis='y',alpha=.15)
        for i,y in enumerate(yy):ax.annotate('%.3g'%y,(i,y),xytext=(0,4),textcoords='offset points',ha='center')
        ax.set_ylim(0,max(yy)*1.18)
    fig.suptitle('Same 320-pixel source, 2k training identities, seed 2445; effective batch 32')
    fig.tight_layout(rect=(0,0,1,.93));save(fig,'resolution_resources')

    code=[r for r in cases if r['family']=='code_sensitivity']
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for label in ['baseline','observed']:
        yy=[next(r for r in code if r['label']==label and r['variant']=='q%d_r6'%b)['psnr'] for b in [8,12,16]]
        axes[0].plot([8,12,16],yy,'o--',color=colors[label],label=label+' (one seed)')
    stats=[next(r for r in data['training_seed_summary'] if r['family']=='code_sensitivity' and r['label']=='observed_jitter01' and r['variant']=='q%d_r6'%b) for b in [8,12,16]]
    axes[0].errorbar([8,12,16],[r['scores']['psnr']['mean'] for r in stats],yerr=[r['scores']['psnr']['seed_sd'] for r in stats],fmt='o-',capsize=4,color=colors['observed_jitter01'],label='y+0.1z (3-seed mean/SD)')
    axes[0].set(xticks=[8,12,16],xlabel='Simulated code precision (fixed +/-6)',ylabel='Roundtrip PSNR (dB)');axes[0].legend(fontsize=8)
    amp=[];sd=[]
    for label in ['baseline','observed','observed_jitter01']:
        yy=[r['rms_amplification'] for r in code if r['label']==label and r['variant']=='noise_0.001_s0'];amp.append(float(np.mean(yy)));sd.append(float(np.std(yy,ddof=1)) if len(yy)>1 else 0.)
    axes[1].bar([0,1,2],amp,yerr=sd,capsize=4,color=[colors['baseline'],colors['observed'],colors['observed_jitter01']]);axes[1].set(yscale='log',xticks=[0,1,2],xticklabels=['z (n=1)','y (n=1)','y+0.1z (n=3)'],ylabel='Mean RMS output / code change')
    for i,y in enumerate(amp):axes[1].annotate('%.3g'%y,(i,y),xytext=(0,5),textcoords='offset points',ha='center')
    axes[1].set_ylim(.04,80)
    for ax in axes:ax.grid(alpha=.15)
    fig.suptitle('Code-sensitivity replication: 40 balanced images, midpoint 100 each way, sigma .2')
    fig.tight_layout(rect=(0,0,1,.93));save(fig,'code_replication')

    fixed=['n03000684/n03000684_10248.JPEG','n03417042/n03417042_10108.JPEG'];selections=[]
    with zipfile.ZipFile(a.zip) as z:
        job200='eval_baseline_source320_128_s2445_u000200';job2k='eval_baseline_source320_128_s2445_u002000'
        def panel(job,image):
            folder='evaluations/'+job+'/'
            entries=json.loads(z.read(folder+'example_selection.json'));entry=next(e for e in entries if e['image']==image and e['sigma']==.2 and e['variant']=='e8')
            selections.append(dict(job=job,**entry));return np.asarray(Image.open(BytesIO(z.read(folder+entry['path']))).convert('RGB'))
        fig,axes=plt.subplots(2,4,figsize=(10,6))
        for row,image in enumerate(fixed):
            early=panel(job200,image);later=panel(job2k,image)
            for col,img in enumerate([early[:,:128],early[:,128:256],early[:,256:],later[:,256:]]):axes[row,col].imshow(img,interpolation='nearest');axes[row,col].axis('off')
        for ax,title in zip(axes[0],['Reference','Observed','200 updates','2,000 updates']):ax.set_title(title)
        fig.suptitle('Available native-128 examples, sigma .2, Euler 8: fixed meeting-deck identities')
        fig.tight_layout(rect=(0,.03,1,.94));fig.text(.5,.005,'Final direct and 256-pixel examples were omitted by the original ZIP budget; this panel shows only native 128.',ha='center',fontsize=8)
        save(fig,'native128_examples')
    (a.out.parent/'figure_selection.json').write_text(json.dumps(selections,indent=2)+'\n')
    print('Saved seven standalone PNG/PDF figures to',a.out)


if __name__=='__main__':main()
