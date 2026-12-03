"""Interim question coverage, figures and fair compact result collection."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics
import zipfile
import numpy as np
from .protocol import QUESTIONS


def build_report(root,plots=True):
    root=Path(root); plan=json.loads((root/'plan.json').read_text()); status=json.loads((root/'status.json').read_text())
    cases=[]; raw={}; toy=None; analytic=None
    for job in plan['jobs']:
        if status['jobs'].get(job['id'],{}).get('state')!='completed': continue
        folder=Path(job['output']); meta=json.loads((folder/'summary.json').read_text())
        if job['kind']=='toy': toy=meta
        if job['kind']=='analytic': analytic=meta
        model=plan['models'].get(job['spec'].get('model'),{})
        for case in meta.get('results',[]):
            cases.append(dict(job=job['id'],family=job['spec'].get('family',job['kind']),label=model.get('label','metric_control'),
                training_seed=model.get('seed'),updates=model.get('optimizer_updates'),**case))
        csvpath=folder/'per_image.csv'
        if csvpath.exists() and plots:
            with csvpath.open() as stream: raw[job['id']]=list(csv.DictReader(stream))
    coverage={q:dict(question=text,completed=[j for j in plan['question_coverage'][q] if status['jobs'].get(j,{}).get('state')=='completed'],
        failed=[j for j in plan['question_coverage'][q] if status['jobs'].get(j,{}).get('state') in ('failed','blocked')],
        planned=len(plan['question_coverage'][q])) for q,text in QUESTIONS.items()}
    effects=[]
    rng=np.random.RandomState(2445)
    def compare(job,left,right):
        rows=raw[job]; a={(r['image'],r['sigma']):r for r in rows if r['variant']==left}; b={(r['image'],r['sigma']):r for r in rows if r['variant']==right}
        if not a or set(a)!=set(b): return
        for sigma in sorted({k[1] for k in a},key=float):
            keys=sorted(k for k in a if k[1]==sigma)
            for metric in ('psnr','dists','lpips','raw_mse'):
                if not a[keys[0]].get(metric) or not b[keys[0]].get(metric): continue
                values=np.array([float(a[k][metric])-float(b[k][metric]) for k in keys])
                if not np.isfinite(values).all(): continue
                boot=values[rng.randint(0,len(values),(2000,len(values)))].mean(axis=1)
                effects.append(dict(job=job,left=left,right=right,sigma=float(sigma),metric=metric,n_images=len(keys),
                    mean_difference=float(values.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                    scope='Image bootstrap, fixed model/observation/latent set; exploratory contrasts, no multiplicity adjustment'))
    for name,rows in raw.items():
        variants={r['variant'] for r in rows}
        for left,right in [('e8_mean4','e8_mean1'),('e8_mean16','e8_mean1'),('e32_mean16','e8_mean16'),
                           ('e1_mean1','e8_mean1'),('t0.0_centred_q8','t0.0_raw_q8'),
                           ('t0.0_normalised_q8','t0.0_raw_q8')]:
            if left in variants and right in variants: compare(name,left,right)
    resources=[]
    for folder in sorted({Path(j['spec']['folder']) for j in plan['jobs'] if j['kind']=='train'}):
        log=folder/'train.jsonl'
        if not log.is_file(): continue
        entries=[]; invalid=0
        for line in log.read_text().splitlines():
            try: entries.append(json.loads(line))
            except ValueError: invalid+=1
        if entries:
            resources.append(dict(folder=str(folder),logged_optimizer_iterations=len(entries),maximum_step=max(r['step'] for r in entries),
                logged_loop_seconds=sum(r['seconds'] for r in entries),mean_update_seconds=statistics.mean(r['seconds'] for r in entries),
                peak_torch_allocated_bytes=max(r['peak_vram_bytes'] for r in entries),incomplete_log_lines=invalid,
                note='Replayed updates after interruption are included in physical log count; maximum_step is logical progress.'))
    report=dict(state=status['state'],coverage=coverage,cases=cases,paired_effects=effects,paired_effects_pending=not plots,training_resources=resources,
        completed_jobs=sum(v['state']=='completed' for v in status['jobs'].values()),planned_jobs=len(plan['jobs']),
        meeting='Friday is an interim discussion, not a project deadline',
        caution='Coverage means the listed work produced evidence; it does not mean the scientific question has been conclusively answered.',
        final_test_used=False)
    (root/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    lines=['# Followup06 interim research report','',
        '**%d/%d jobs complete.** State: `%s`.'%(report['completed_jobs'],report['planned_jobs'],report['state']),
        '',report['meeting']+'.','',report['caution'],'',
        '| Question | Completed jobs | Planned jobs | Failed/blocked |','|---|---:|---:|---:|']
    for q,row in coverage.items(): lines.append('| %s — %s | %d | %d | %d |'%(q,row['question'],len(row['completed']),row['planned'],len(row['failed'])))
    lines+=['','All image measurements are validation-only. Training seeds and repeated latent samples are distinct axes.',
        'Use `report.json`, job CSVs and source/config hashes for interpretation. Raw-MSE decomposition precedes clipping.',
        'Code roundtrips encode the original and require the condition; inpainting projection is explicitly labelled.',
        'Synthetic calibration does not certify natural-image uncertainty. Failed jobs remain visible in status.json.','']
    (root/'REPORT.md').write_text('\n'.join(lines))
    flat=[]
    for c in cases:
        row={k:v for k,v in c.items() if k!='scores'}
        for metric,item in c['scores'].items(): row[metric+'_mean']=item['mean']
        flat.append(row)
    if flat:
        with (root/'cases.csv').open('w',newline='') as stream:
            columns=sorted(set().union(*(set(r) for r in flat))); writer=csv.DictWriter(stream,fieldnames=columns); writer.writeheader(); writer.writerows(flat)
    if plots: render_figures(root,cases,toy,analytic)
    return report


def render_figures(root,cases,toy,analytic):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=Path(root)/'figures'; folder.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout(); fig.savefig(folder/(name+'.png'),dpi=180); fig.savefig(folder/(name+'.pdf')); plt.close(fig)
    selected=[c for c in cases if c['family']=='sampling' and c['sigma']==.2 and c['label']=='baseline' and c['training_seed']==2445]
    if selected:
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for method in ('e1','e8','e32','m16'):
            rows=[c for c in selected if c['variant'].startswith(method+'_mean')]
            rows.sort(key=lambda c:int(c['variant'].split('mean')[1]))
            if not rows: continue
            axes[0].plot([int(c['variant'].split('mean')[1]) for c in rows],[c['scores']['psnr']['mean'] for c in rows],'-o',label=method)
            axes[1].plot([int(c['variant'].split('mean')[1]) for c in rows],[c['scores']['sample_variation']['mean'] for c in rows],'-o',label=method)
        axes[0].set(xlabel='Samples averaged',ylabel='PSNR (dB)',title='Point fidelity'); axes[1].set(xlabel='Samples averaged',ylabel='Raw variance',title='Variance measured from the same 16 draws')
        for ax in axes: ax.legend(); ax.grid(alpha=.2)
        save(fig,'sample_mean_and_solver')
    codes=[c for c in cases if c['family']=='code' and c['variant'] in ('t0.0_raw_q8','t0.0_centred_q8','t0.0_normalised_q8')]
    if codes:
        labels=sorted({c['label'] for c in codes}); fig,ax=plt.subplots(figsize=(12,5))
        for i,variant in enumerate(('t0.0_raw_q8','t0.0_centred_q8','t0.0_normalised_q8')):
            values=[]
            for label in labels:
                v=[c['scores']['psnr']['mean'] for c in codes if c['label']==label and c['variant']==variant]
                values.append(float(np.mean(v)) if v and None not in v else np.nan)
            ax.bar(np.arange(len(labels))+(i-1)*.25,values,.25,label=variant.split('_',1)[1])
        ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels(labels,rotation=30,ha='right'); ax.set(ylabel='Roundtrip PSNR (dB)',title='8-bit scalar code coordinates; encoder sees original'); ax.legend()
        save(fig,'code_coordinates')
    finals=[c for c in cases if c['family']=='generation' and c['updates']==10000 and c['sigma']==.2 and c['variant']=='e8_mean1']
    if finals:
        labels=sorted({c['label'] for c in finals}); means=[]; sds=[]
        for label in labels:
            vals=[c['scores']['psnr']['mean'] for c in finals if c['label']==label]
            means.append(np.mean(vals)); sds.append(np.std(vals,ddof=1) if len(vals)>1 else 0.)
        fig,ax=plt.subplots(figsize=(12,5)); ax.bar(np.arange(len(labels)),means,yerr=sds,capsize=3)
        ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels(labels,rotation=30,ha='right')
        ax.set(ylabel='Validation PSNR (dB)',title='10k updates, Euler 8, sigma .2; bars = available-seed mean, whiskers = seed SD')
        save(fig,'new_path_comparison')
    if toy:
        fig,axes=plt.subplots(1,2,figsize=(12,4)); subset=[r for r in toy['cases'] if r['y']==0. and r['sigma']==.4 and (r['steps'] in (0,64) or r['kind']=='direct')]
        labels=sorted({r['kind'] for r in subset})
        for ax,key,title in zip(axes,['cdf_sup_error','variance'],['Known posterior: CDF error','Known posterior: generated variance']):
            ax.bar(np.arange(len(labels)),[np.mean([r[key] for r in subset if r['kind']==label]) for label in labels]); ax.set_title(title)
            ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels(labels,rotation=40,ha='right')
        save(fig,'known_posterior')
        draws_path=Path(root)/'jobs/toy_posteriors/illustrative_draws.npz'
        if draws_path.exists():
            from .analysis import mixture_posterior
            w,m,v=mixture_posterior(0.,.4); x=np.linspace(-1.5,1.5,500)
            density=sum(wi*np.exp(-.5*(x-mi)**2/v)/np.sqrt(2*np.pi*v) for wi,mi in zip(w,m))
            fig,axes=plt.subplots(1,3,figsize=(12,4))
            with np.load(draws_path,allow_pickle=False) as samples:
                for ax,kind in zip(axes,('latent','observed','tau0.1')):
                    key=kind+'_s2445_e64'
                    if key in samples: ax.hist(samples[key],bins=np.linspace(-1.5,1.5,50),density=True,alpha=.55,label='learned draws')
                    ax.plot(x,density,color='black',label='exact posterior'); ax.set_title(kind+' source'); ax.set_xlabel('X | Y=0, sigma=.4')
                    ax.legend()
            save(fig,'conditional_generation_example')
    if analytic:
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for sigma in (.05,.2,.4):
            rows=[r for r in analytic['rows'] if r['sigma']==sigma]
            axes[0].plot([r['steps'] for r in rows],[r['expected_single_sample_mse'] for r in rows],'-o',label=str(sigma))
            axes[1].plot([r['steps'] for r in rows],[r['output_variance'] for r in rows],'-o',label=str(sigma))
        for ax in axes: ax.set_xscale('log'); ax.set_xlabel('Euler steps'); ax.legend(title='sigma'); ax.grid(alpha=.2)
        axes[0].set_title('Analytical expected MSE'); axes[1].set_title('Analytical output variance'); save(fig,'exact_gaussian_reference')
    controls=[c for c in cases if c['family']=='metrics']
    if controls:
        fig,axes=plt.subplots(1,2,figsize=(12,4)); names=[c['variant'] for c in controls]
        for ax,metric in zip(axes,('dists','lpips')):
            ax.bar(np.arange(len(names)),[c['scores'][metric]['mean'] for c in controls]); ax.set_title(metric.upper()+' on controlled distortions')
            ax.set_xticks(np.arange(len(names))); ax.set_xticklabels(names,rotation=40,ha='right')
        save(fig,'metric_controls')
    conditions=[c for c in cases if c['job']=='condition_baseline' and c['sigma']==.2]
    if conditions:
        reference=next(c['scores']['psnr']['mean'] for c in conditions if c['variant']=='matched')
        fig,ax=plt.subplots(figsize=(12,5)); ax.bar(np.arange(len(conditions)),[c['scores']['psnr']['mean']-reference for c in conditions])
        ax.set_xticks(np.arange(len(conditions))); ax.set_xticklabels([c['variant'] for c in conditions],rotation=45,ha='right')
        ax.set(ylabel='PSNR change from matched inference (dB)',title='Condition/noise interventions; some inputs are outside training distribution')
        save(fig,'condition_interventions')
    precision=[c for c in cases if c['job']=='precision_baseline' and c['variant'].startswith('state_t')]
    if precision:
        fig,ax=plt.subplots(figsize=(8,4))
        for eps in (.001,.01):
            selected=[c for c in precision if c['variant'].endswith('eps%s'%eps)]
            selected.sort(key=lambda c:float(c['variant'].split('_t')[1].split('_eps')[0]))
            ax.plot([float(c['variant'].split('_t')[1].split('_eps')[0]) for c in selected],
                [c['scores']['output_change_mse']['mean'] for c in selected],'-o',label='relative epsilon '+str(eps))
        ax.set_yscale('log'); ax.set(xlabel='Perturbation time',ylabel='Raw output-change MSE',title='Time-local state sensitivity'); ax.legend(); save(fig,'time_local_precision')


def package(root,max_image_mb=128):
    root=Path(root).resolve(); status=json.loads((root/'status.json').read_text()); plan=json.loads((root/'plan.json').read_text())
    paths={p for pattern in ('plan.json','status.json','report.json','REPORT.md','cases.csv','console.log','report_error.txt',
        'preflight/*.json','figures/*.png','figures/*.pdf','source/**/*.py','source/*.json','source/**/*.md','configs/*.json',
        'training/*/*.json','training/*/*.jsonl','teacher_cache/index.json') for p in root.glob(pattern) if p.is_file()}
    groups=[]
    for job in plan['jobs']:
        folder=Path(job['output'])
        if status['jobs'].get(job['id'],{}).get('state')!='completed': continue
        for pattern in ('*.json','*.csv','*.npz'):
            paths.update(folder.glob(pattern))
        paths.update(folder.glob('packets/*.bin'))
        groups.append(sorted(folder.glob('examples/*.png')))
    # Round-robin protects breadth; one large early family cannot consume every example slot.
    omitted=[]; used=0
    for index in range(max([len(g) for g in groups] or [0])):
        for group in groups:
            if index>=len(group): continue
            path=group[index]; size=path.stat().st_size
            if used+size<=max_image_mb*1024**2: paths.add(path); used+=size
            else: omitted.append(path.relative_to(root).as_posix())
    archive=root.with_name(root.name+'_results.zip'); temporary=archive.with_suffix('.tmp'); inventory=[]
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(paths):
            if p.is_symlink() or root not in p.resolve().parents: raise ValueError('Unsafe result path')
            payload=p.read_bytes(); name=p.relative_to(root).as_posix()
            inventory.append(dict(path=name,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())); z.writestr(name,payload)
        z.writestr('bundle_manifest.json',json.dumps(dict(files=inventory,omitted_examples=omitted,example_selection='round-robin across completed jobs'),indent=2))
        z.writestr('README_RESULTS.txt','Read REPORT.md and status.json. Friday is an interim checkpoint. Partial results are intentional and labelled. Weights, teacher tensors and original photos stay on KTH.\n')
    temporary.replace(archive)
    return archive
