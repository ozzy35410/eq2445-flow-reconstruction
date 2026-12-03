"""Figures from independently audited Followup06 values; no model inference."""
import csv
from io import BytesIO
import json
import math
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT/'artifacts/followup06_review'
META=INPUT/'received_metadata'
OUT=ROOT/'reports/followup06'
FIG=OUT/'figures'
NAVY='#19324d';TEAL='#008f86';ORANGE='#db8b32';GREY='#6c7884'


def main():
    result=json.loads((INPUT/'analysis.json').read_text());cases=result['cases'];seeded=result['seed_summary']
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,
        'axes.labelcolor':NAVY,'text.color':NAVY,'axes.spines.top':False,'axes.spines.right':False})
    selection={}
    def save(fig,name,scope):
        fig.savefig(FIG/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
        selection[name]=scope
    def group(family,label,variant,sigma=.2,updates=10000,n=None):
        rows=[c for c in seeded if c['family']==family and c['label']==label and c['variant']==variant and c['sigma']==sigma and c['updates']==updates and (n is None or c['n_images']==n)]
        assert len(rows)==1,(family,label,variant,sigma,updates)
        return rows[0]
    def one(job,variant,sigma=.2):
        return next(c for c in cases if c['job']==job and c['variant']==variant and c['sigma']==sigma)
    def table(job):
        with (META/'jobs'/job/'per_image.csv').open() as stream:return list(csv.DictReader(stream))
    # Raw risk identity: a mean estimated from K samples contains its own Monte Carlo variation.
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    variants=('e1_mean1','e8_mean4','e32_mean4');means=[];variance=[]
    for variant in variants:
        rows=[r for r in result['risk_decomposition'] if r['label']=='baseline' and r['variant']==variant]
        means.append(np.mean([r['estimated_mean_risk'] for r in rows])*1000)
        variance.append(np.mean([r['estimated_output_variance'] for r in rows])*1000)
    axes[0].bar(np.arange(3),means,color=NAVY,label='Estimated model-mean error')
    axes[0].bar(np.arange(3),variance,bottom=means,color=TEAL,label='Estimated output variance')
    axes[0].set_xticks(np.arange(3));axes[0].set_xticklabels(['Euler 1','Euler 8','Euler 32'])
    axes[0].set(ylabel='Raw MSE in model units × 1000',title='Mean error stays close; sample variance changes')
    d=np.mean([r['direct_raw_mse'] for r in result['risk_decomposition'] if r['label']=='baseline'])
    axes[0].axhline(d*1000,color=ORANGE,linestyle='--',label='Direct point estimate');axes[0].legend(fontsize=9)
    for label,color in [('baseline',NAVY),('observed_jitter01',TEAL)]:
        points=[group('sampling',label,'e8_mean%d'%k,n=40) for k in (1,4,16)]
        axes[1].errorbar([1,4,16],[p['scores']['psnr']['mean'] for p in points],
            yerr=[p['scores']['psnr']['seed_sd'] for p in points],marker='o',capsize=3,color=color,label=label)
    direct=group('sampling','direct','direct',n=40)['scores']['psnr']['mean']
    axes[1].axhline(direct,color=ORANGE,linestyle='--',label='Direct: one call')
    axes[1].set(xlabel='Number of FM draws averaged',ylabel='PSNR (dB)',title='Averaging improves point fidelity (40 images)')
    axes[1].set_xticks([1,4,16]);axes[1].legend(fontsize=9);fig.tight_layout()
    save(fig,'mean_variance_and_averaging',dict(left='200 images, 3 seeds, K=4, raw MC-corrected mean-risk estimate',right='40 balanced images, 3 seeds, Euler8, K=1/4/16; seed SD; K×8 calls',sigma=.2))
    # Full-validation checkpoint comparison; model costs remain explicit.
    methods=[('baseline','e8_mean1','z / E8 / K1',8),('baseline','e8_mean4','z / E8 / K4',32),
        ('observed_jitter01','e1_mean1','y+.1z / E1',1),('mean_start','e1_mean1','D(y)+.1z / E1',2),
        ('mean_start','e8_mean4','D(y)+.1z / E8 / K4',36),('reflow','e1_mean1','Reflow / E1',1),('direct','direct','Direct',1)]
    fig,axes=plt.subplots(1,3,figsize=(15,5.5))
    for ax,metric in zip(axes,('psnr','dists','lpips')):
        points=[group('confirmation',label,var,n=200) for label,var,_,_ in methods]
        values=[p['scores'][metric]['mean'] for p in points];sd=[p['scores'][metric]['seed_sd'] for p in points]
        ax.bar(np.arange(len(methods)),values,yerr=sd,capsize=3,color=[NAVY,TEAL,TEAL,ORANGE,ORANGE,GREY,NAVY])
        ax.set_xticks(np.arange(len(methods)));ax.set_xticklabels([name+'\n%d calls'%cost for _,_,name,cost in methods],rotation=45,ha='right',fontsize=9)
        ax.set_title(metric.upper()+(' ↑' if metric=='psnr' else ' ↓'))
    fig.suptitle('Full validation: same 200 images, three training seeds, sigma=.2',fontsize=14)
    fig.tight_layout(rect=[0,0,1,.94])
    save(fig,'full_validation_comparison',dict(n_images=200,seeds=[2445,2446,2447],sigma=.2,
        costs='Logical image-network calls as implemented. D(y) source adds a second network and pretrained work. Whiskers are training-seed SD.'))
    # Equal bit depth does not imply equal compressed size.
    fig,axes=plt.subplots(1,2,figsize=(12,4.8));jobs=['code_observed','code_jitter','code_baseline'];labels=['y start','y+.1z start','z start']
    for j,(coord,color) in enumerate([('raw',NAVY),('centred',TEAL),('normalised',ORANGE)]):
        rows=[one(job,'t0.0_%s_q8'%coord) for job in jobs]
        axes[0].bar(np.arange(3)+(j-1)*.25,[r['psnr'] for r in rows],.25,color=color,label=coord)
        axes[1].bar(np.arange(3)+(j-1)*.25,[r['incremental_bpp'] for r in rows],.25,color=color,label=coord)
    for i,job in enumerate(jobs):
        axes[0].plot([i-.36,i+.36],[one(job,'t0.0_float')['psnr']]*2,color=GREY,linestyle='--')
    for ax in axes:
        ax.set_xticks(np.arange(3));ax.set_xticklabels(labels);ax.legend(fontsize=9)
    axes[0].set(ylabel='Roundtrip PSNR (dB)',title='Code coordinates matter; dashed = float floor')
    axes[1].set(ylabel='Incremental compressed packet bits/pixel',title='Same 8-bit quantiser, different measured rates')
    fig.tight_layout();save(fig,'code_coordinates_and_rate',dict(images=20,seed=2445,sigma=.2,solver='midpoint32 each way',
        encoder='clean original available',side_information='Right panel excludes y/model; total-with-y rates are separately recorded. No equal-rate claim.'))
    # Sensitivity in absolute coordinates versus sensitivity to a relative residual-code error.
    fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    rows=[one(job,'code_perturb_absolute') for job in jobs]
    axes[0].bar(np.arange(3),[r['rms_amplification'] for r in rows],color=[NAVY,TEAL,ORANGE]);axes[0].set_yscale('log')
    rows=[one(job,'code_perturb_relative') for job in jobs]
    axes[1].bar(np.arange(3),[math.sqrt(r['output_change_mse']) for r in rows],color=[NAVY,TEAL,ORANGE]);axes[1].set_yscale('log')
    for ax in axes:ax.set_xticks(np.arange(3));ax.set_xticklabels(labels)
    axes[0].set(ylabel='RMS output/code amplification',title='Absolute code perturbation')
    axes[1].set(ylabel='RMS output change',title='Perturbation = .001 × residual-code RMS')
    fig.tight_layout();save(fig,'normalised_code_sensitivity',dict(images=20,seed=2445,sigma=.2,
        warning='Mean of per-image changes/sensitivities, finite sampled directions; not a global Jacobian norm.'))
    # Known conditional distribution: plot its actual shape, not just a fidelity score.
    toy=result['toy'];drawpath=META/'jobs/toy_posteriors/illustrative_draws.npz';x=np.linspace(-1.4,1.4,600)
    density=.5*np.exp(-.5*(x+.56)**2/.032)/math.sqrt(2*math.pi*.032)+.5*np.exp(-.5*(x-.56)**2/.032)/math.sqrt(2*math.pi*.032)
    fig,axes=plt.subplots(2,4,figsize=(14,6),sharex=True)
    with np.load(drawpath,allow_pickle=False) as data:
        for row,seed in enumerate((2445,2446)):
            for col,(kind,title) in enumerate([('direct','Direct point estimate'),('observed','Deterministic y start'),('latent','Independent z start'),('tau0.3','y+.3z start')]):
                ax=axes[row,col];vals=data['%s_s%d_e%d'%(kind,seed,1 if kind=='direct' else 64)]
                if np.var(vals)<1e-12:ax.axvline(float(vals.mean()),color=ORANGE,linewidth=3,label='Single output / delta')
                else:ax.hist(vals,bins=np.linspace(-1.4,1.4,42),density=True,alpha=.55,color=TEAL,label='1024 learned draws')
                ax.plot(x,density,color=NAVY,label='Exact posterior');ax.set_title(title+'\nseed '+str(seed),fontsize=11);ax.set_ylim(0,2.5)
                if row==1:ax.set_xlabel('X | Y=0, sigma=.4')
                if col==0:ax.set_ylabel('Density')
                if row==0 and col==2:ax.legend(fontsize=8)
    fig.text(.5,.015,'Point estimates are shown as vertical lines.',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.05,1,1]);save(fig,'known_posterior_modes',dict(problem='Scalar equal two-Gaussian prior with Gaussian likelihood',y=0,sigma=.4,
        seeds=[2445,2446],image_posterior_claim=False,samples_per_fixed_condition=1024))
    # Missing region: full-image PSNR and hole MSE differ; include both.
    fig,axes=plt.subplots(1,2,figsize=(11,4.5));methods=[('inpaint_flow','e8_mean1','FM single'),('inpaint_flow','e8_mean16','FM mean16'),('inpaint_direct','direct','Direct')]
    for ax,metric,title in zip(axes,('psnr','masked_mse'),('Whole-image fidelity','Error only in the missing 16×16 region')):
        points=[group('generation',label,var,0.,10000,40) for label,var,_ in methods]
        ax.bar(np.arange(3),[p['scores'][metric]['mean'] for p in points],yerr=[p['scores'][metric]['seed_sd'] for p in points],capsize=3,color=[NAVY,TEAL,ORANGE])
        ax.set_xticks(np.arange(3));ax.set_xticklabels([m[2] for m in methods]);ax.set_title(title);ax.set_ylabel('PSNR (dB)' if metric=='psnr' else 'Raw hole MSE, model units')
    fig.tight_layout();save(fig,'inpainting_fidelity',dict(images=40,seeds=[2445,2446,2447],projection='Raw outputs, without endpoint projection',
        calls=[8,128,1],coverage_warning='Reported coverage is whole-image, not missing-region calibration.'))
    # OOD interventions on a fixed model; do not rank different observation operators together.
    fig,axes=plt.subplots(1,2,figsize=(12,5));rows=[one('condition_baseline',variant) for variant in ('zero_early','zero_middle','zero_late','blur_early','blur_middle','blur_late')]
    ref=one('condition_baseline','matched')['psnr']
    axes[0].bar(np.arange(len(rows)),[r['psnr']-ref for r in rows],color=[NAVY]*3+[TEAL]*3)
    axes[0].set_xticks(np.arange(len(rows)));axes[0].set_xticklabels([r['variant'].replace('_','\n') for r in rows]);axes[0].set(ylabel='PSNR change (dB)',title='Later condition removal is more damaging here')
    variants=['fp32','fixed_weight_q12','fixed_weight_q8','fixed_weight_q4','state_bf16_each_step'];rows=[one('precision_baseline',v) for v in variants]
    axes[1].bar(np.arange(len(rows)),[r['psnr'] for r in rows],color=[NAVY,TEAL,TEAL,ORANGE,GREY])
    axes[1].set_xticks(np.arange(len(rows)));axes[1].set_xticklabels(['FP32','12-bit\nweights','8-bit\nweights','4-bit\nweights','BF16 state\neach step'])
    axes[1].set(ylabel='PSNR (dB)',title='Precision interventions, fixed Euler32')
    fig.tight_layout();save(fig,'condition_and_precision',dict(left='40 images, seed2445, Euler8; condition interventions are OOD',right='20 images, seed2445; fake weight quantisation, not integer kernels',sigma=.2))
    # Reflow straightness is not sufficient for a good one-step sampler.
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.3));labels=['Original FM','Reflow'];methods=['e1_mean1','e8_mean1','e32_mean1']
    for label,color in [('baseline',NAVY),('reflow',TEAL)]:
        points=[group('confirmation',label,m,n=200) for m in methods]
        axes[0].errorbar([1,8,32],[p['scores']['psnr']['mean'] for p in points],yerr=[p['scores']['psnr']['seed_sd'] for p in points],marker='o',capsize=3,color=color,label=label)
    axes[0].set(xlabel='Euler steps',ylabel='PSNR (dB)',title='Reflow did not deliver a strong one-step result');axes[0].legend()
    values=[group('confirmation',label,'e32_mean1',n=200)['scores']['path_length_ratio']['mean']-1 for label in ('baseline','reflow')]
    axes[1].bar(np.arange(2),values,color=[NAVY,TEAL]);axes[1].set_xticks(np.arange(2));axes[1].set_xticklabels(labels)
    axes[1].set(ylabel='Path-length ratio minus one',title='Reflow trajectories are geometrically straighter')
    fig.tight_layout();save(fig,'reflow_straightness_and_quality',dict(images=200,seeds=[2445,2446,2447],sigma=.2,
        teacher='Frozen baseline seed2445 Euler32, 4000 fixed train-only pairs',caution='Geometry does not measure constancy of velocity over time; finite student/teacher bias remain.'))
    # Source family, same IID task and balanced validation set.
    fig,axes=plt.subplots(1,3,figsize=(13,4.2));arms=[('tau003','tau=.03'),('tau030','tau=.30'),('tau_sigma05','tau=.5 sigma')]
    for arm,label in arms:
        for ax,metric in zip(axes,('psnr','dists','lpips')):
            points=[group('generation',arm,'e8_mean1',s,10000,40) for s in (.05,.2,.4)]
            ax.errorbar([.05,.2,.4],[p['scores'][metric]['mean'] for p in points],yerr=[p['scores'][metric]['seed_sd'] for p in points],marker='o',capsize=3,label=label)
            ax.set(xlabel='Observation sigma',ylabel=metric.upper());ax.grid(alpha=.15)
    axes[0].legend(fontsize=9);fig.tight_layout();save(fig,'source_width_across_noise',dict(images=40,seeds=[2445,2446,2447],steps='Euler8',scope='Source comparison within the same IID observation task.'))
    # Learning curves must keep the 200-update subset fixed at all checkpoints.
    progress=json.loads((OUT/'training_progress_common20.json').read_text())['cases']
    panels=[(['tau003','tau030','tau_sigma05'],'IID: source width'),
        (['mean_start','endpoint_mass'],'IID: warm source / boundary loss'),
        (['time_condition','static_condition'],'IID: transformed condition'),
        (['reflow'],'IID: reflow student'),
        (['inpaint_flow','inpaint_direct'],'Central-hole inpainting'),
        (['coloured_noise'],'Coloured-noise restoration')]
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ax,(labels,title) in zip(axes.flat,panels):
        for label in labels:
            means=[];sd=[]
            for updates in (200,2000,10000):
                vals=[r['psnr'] for r in progress if r['label']==label and r['updates']==updates]
                assert len(vals)==3
                means.append(np.mean(vals));sd.append(np.std(vals,ddof=1))
            ax.errorbar([200,2000,10000],means,yerr=sd,marker='o',capsize=3,label=label)
        ax.set_xscale('log');ax.set_xticks([200,2000,10000]);ax.set_xticklabels(['200','2k','10k'])
        ax.set(title=title,xlabel='Optimizer updates',ylabel='PSNR (dB)');ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.suptitle('Training progress: identical 20 validation images at every checkpoint',fontsize=15)
    fig.tight_layout(rect=[0,0,1,.95]);save(fig,'training_progress_common20',dict(images=20,seeds=[2445,2446,2447],
        source='training_progress_common20.json',sigma='IID/coloured .2; inpainting 0',sampler='Euler8 single draw; direct one call',
        warning='Tasks have different observations; panel heights are not a cross-task quality ranking. Error bars are training-seed SD.'))
    # Matched noise-shift comparison: subset both models to the very same images.
    common=set(json.loads((OUT/'training_progress_common20.json').read_text())['image_ids'])
    matrix=[]
    for job in ('condition_baseline','condition_coloured_noise_s2445_u010000'):
        line=[]
        for variant in ('observation_iid','observation_coloured'):
            rows=[r for r in table(job) if r['image'] in common and r['variant']==variant and float(r['sigma'])==.2]
            assert len(rows)==20
            line.append(np.mean([float(r['psnr']) for r in rows]))
        matrix.append(line)
    fig,ax=plt.subplots(figsize=(7,4));im=ax.imshow(matrix,cmap='viridis',vmin=20,vmax=28)
    for y in range(2):
        for x in range(2):ax.text(x,y,'%.3f dB'%matrix[y][x],ha='center',va='center',color='white',fontsize=15)
    ax.set_xticks([0,1]);ax.set_xticklabels(['IID observation','Coloured observation'])
    ax.set_yticks([0,1]);ax.set_yticklabels(['IID-trained FM','Coloured-trained FM'])
    ax.set_title('Noise adaptation helps its own operator; transfer can fail')
    fig.colorbar(im,ax=ax,label='PSNR (dB)');fig.tight_layout()
    save(fig,'noise_shift_transfer',dict(images=20,seed=2445,sigma=.2,sampler='Euler8 single draw',
        scope='Both baseline and coloured model filtered to identical first 20 balanced identities. One matched training-seed contrast.'))
    fig,axes=plt.subplots(1,3,figsize=(14,5))
    controls=[one('metric_controls',v,0.) for v in ('noise_005','noise_020','shift_one_pixel','blur','blur_twice','jpeg_20','jpeg_60','jpeg_95')]
    for ax,metric in zip(axes,('psnr','dists','lpips')):
        ax.bar(np.arange(len(controls)),[r[metric] for r in controls],color=[NAVY,NAVY,TEAL,TEAL,TEAL,ORANGE,ORANGE,ORANGE])
        ax.set_xticks(np.arange(len(controls)));ax.set_xticklabels([r['variant'].replace('_','\n') for r in controls],fontsize=8)
        ax.set_title(metric.upper()+(' ↑' if metric=='psnr' else ' ↓'))
    fig.suptitle('Controlled distortions: metric rankings differ',fontsize=15)
    fig.tight_layout(rect=[0,0,1,.94]);save(fig,'metric_controls',dict(images=40,scope='Fixed image distortions, no model training; identity omitted because PSNR is infinite.',
        warning='Metric response is not a human visibility threshold or a posterior calibration test.'))
    # Galleries use saved predictions; metadata records each selection and its real resolution.
    with zipfile.ZipFile(ROOT/'server_files/followup06_results.zip') as z:
        def panel(job,image_stem,sigma,variant):
            name='jobs/'+job+'/examples/'+image_stem+'_sigma_'+str(sigma)+'_'+variant+'.png'
            with Image.open(BytesIO(z.read(name))) as im:a=np.array(im.convert('RGB'))
            return np.split(a,3,axis=1),name
        person='n03000684_10248'
        fig,axes=plt.subplots(2,5,figsize=(12,5.5));chosen=[]
        for row,job in enumerate(('code_observed','code_jitter')):
            parts,name=panel(job,person,.05,'t0.0_raw_q8');images=[parts[0],parts[1],parts[2]];names=[name]
            for var in ('t0.0_centred_q8','t0.0_normalised_q8'):
                pth,source=panel(job,person,.05,var);images.append(pth[2]);names.append(source)
            titles=['Reference','Observed y','Absolute code, 8 bit','Centred code, 8 bit','Scaled centred code, 8 bit']
            for ax,im,title in zip(axes[row],images,titles):ax.imshow(im,interpolation='nearest');ax.set_title(title,fontsize=10);ax.axis('off')
            axes[row,0].text(-.1,.5,'y start' if row==0 else 'y+.1z start',transform=axes[row,0].transAxes,rotation=90,va='center',ha='right')
            chosen+=names
        fig.suptitle('Code coordinates change finite-precision reconstruction (sigma=.05)',fontsize=14)
        fig.text(.5,.015,'Same fixed meeting representative. Native 64×64 enlarged; encoder sees original, decoder uses y. Midpoint32 each direction.',ha='center',fontsize=9)
        fig.tight_layout(rect=[.03,.05,1,.93]);save(fig,'code_coordinate_examples',dict(files=chosen,sigma=.05,selection='Fixed meeting chainsaw/person image, available archived examples; not selected by score.'))
        # Normal-noise gallery comes from original raw caches because the ZIP image cap omitted sigma=.2 PNGs for these jobs.
        fig,axes=plt.subplots(2,6,figsize=(14,5.5));cache_sources=[]
        for row,job in enumerate(('sampling_baseline','sampling_observed_jitter01')):
            path=META/'jobs'/job/'audit_cache.npz'
            with np.load(path,allow_pickle=False) as data:
                clean=data['clean'][0];obs=data['observed'][0];draws=data['draws'];sigma=float(data['sigma']);image=data['image'].item()
            assert sigma==.2 and len(draws)==16
            images=[clean,obs,draws[0],draws[1],draws[:4].mean(0),draws.mean(0)]
            titles=['Reference','Observed y','Draw 0','Draw 1','Mean of 4','Mean of 16']
            for ax,im,title in zip(axes[row],images,titles):
                ax.imshow(((im.clip(-1,1)+1)/2).transpose(1,2,0),interpolation='nearest');ax.set_title(title,fontsize=11);ax.axis('off')
            axes[row,0].text(-.1,.5,'z / Euler8' if row==0 else 'y+.1z / Euler8',transform=axes[row,0].transAxes,rotation=90,va='center',ha='right')
            cache_sources.append(dict(job=job,image=image,source=str(path.relative_to(ROOT)),sigma=sigma))
        fig.suptitle('Same observation, different latent draws and their averages',fontsize=14)
        fig.text(.5,.015,'First balanced validation case from saved raw caches. Native 64×64; display clipping only. No inference rerun.',ha='center',fontsize=9)
        fig.tight_layout(rect=[.03,.05,1,.93]);save(fig,'sampling_examples',dict(sources=cache_sources,selection='Predetermined first balanced case, not score selected.'))
        fig,axes=plt.subplots(1,6,figsize=(14,3.4));job='eval_inpaint_flow_s2445_u010000';chosen=[]
        parts,name=panel(job,person,0.,'e8_mean16');images=[parts[0],parts[1]];chosen.append(name)
        for variant in ('e8_draw1','e8_draw2','e8_mean16'):
            pth,source=panel(job,person,0.,variant);images.append(pth[2]);chosen.append(source)
        pth,source=panel('eval_inpaint_direct_s2445_u010000',person,0.,'direct');images.append(pth[2]);chosen.append(source)
        for ax,im,title in zip(axes,images,['Reference','Missing 16×16','FM draw 1','FM draw 2','FM mean16','Direct']):
            ax.imshow(im,interpolation='nearest');ax.set_title(title,fontsize=11);ax.axis('off')
        fig.suptitle('Inpainting: variability and a point reconstruction are different outputs',fontsize=14)
        fig.text(.5,.025,'Fixed meeting representative, seed2445, 10k updates. Raw outputs; no endpoint projection. Native 64×64 enlarged.',ha='center',fontsize=9)
        fig.tight_layout(rect=[0,.1,1,.9]);save(fig,'inpainting_examples',dict(files=chosen,selection='Fixed meeting representative, not selected by score',warning='One image does not validate posterior plausibility/calibration.'))
    (OUT/'figure_selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    print('Saved',len(selection),'PNG/PDF figure pairs to',FIG)


if __name__=='__main__':main()
