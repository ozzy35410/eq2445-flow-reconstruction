"""Summarize a validation campaign and package one compact diagnostics ZIP."""
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile


METRICS = ('psnr','dists','lpips')


def selected_examples(job):
    """Fixed two images/class plus five largest regressions per perceptual metric."""
    folder=Path(job['output'])
    if not (folder/'per_image.csv').is_file(): return {}
    with (folder/'per_image.csv').open() as stream: rows=list(csv.DictReader(stream))
    image_order=list(dict.fromkeys(row['image'] for row in rows))
    index={name:i for i,name in enumerate(image_order)}
    sigmas=sorted({float(row['sigma']) for row in rows})
    selected={}
    def add(row,reason):
        sigma=float(row['sigma']);name='%04d_sigma_%s.png'%(index[row['image']],sigma)
        path=folder/'examples'/name
        if path.is_file():
            item=selected.setdefault(path,dict(image=row['image'],sigma=sigma,reasons=[]))
            if reason not in item['reasons']: item['reasons'].append(reason)
    for sigma in sigmas:
        subset=[row for row in rows if float(row['sigma'])==sigma]
        classes=defaultdict(list)
        for row in subset:classes[Path(row['image']).parts[0]].append(row)
        for group in classes.values():
            for row in group[:2]:add(row,'first_two_by_fixed_image_order_per_class')
        for metric in ('dists','lpips'):
            if subset and metric in subset[0]:
                for row in sorted(subset,key=lambda r:float(r[metric])-float(r['input_'+metric]),reverse=True)[:5]:
                    add(row,'five_largest_'+metric+'_changes_vs_input')
    return selected


def summarize_case(job,meta,rows,sigma):
    import numpy as np
    subset=[row for row in rows if float(row['sigma'])==sigma]
    result=dict(job=job['id'],model=job['model'],training_seed=job['training_seed'],
                training_steps=meta['checkpoint_step'],checkpoint_sha256=meta['checkpoint_sha256'],
                sigma=sigma,method=job['method'],steps=job['steps'],latent_seed=job['latent_seed'],
                observation_seed=job['observation_seed'],n_images=len(subset),
                nfe=statistics.mean(float(r['nfe']) for r in subset),
                sampling_seconds=statistics.mean(float(r['sampling_seconds']) for r in subset),
                cfm_target_mse=statistics.mean(float(r['cfm_target_mse']) for r in subset))
    for metric in METRICS:
        model=np.array([float(r[metric]) for r in subset]);baseline=np.array([float(r['input_'+metric]) for r in subset])
        delta=model-baseline
        if not np.isfinite(delta).all():raise ValueError('Non-finite metric in '+job['id'])
        rng=np.random.RandomState(2445)
        means=rng.choice(delta,size=(2000,len(delta)),replace=True).mean(axis=1)
        lower,upper=np.percentile(means,[2.5,97.5])
        result.update({metric:float(model.mean()),'input_'+metric:float(baseline.mean()),
                       'delta_'+metric:float(delta.mean()),'ci95_low_'+metric:float(lower),
                       'ci95_high_'+metric:float(upper),
                       'improved_'+metric:int(np.sum(delta>0 if metric=='psnr' else delta<0))})
    return result


def seed_summary(cases):
    groups=defaultdict(list)
    for row in cases:
        if row['method']=='euler' and row['steps']==32 and row['latent_seed']==0 and row.get('observation_seed',0)==0:
            groups[(row['training_steps'],row['sigma'])].append(row)
    output=[]
    for (training_steps,sigma),rows in sorted(groups.items()):
        if len({r['training_seed'] for r in rows})!=len(rows):
            raise ValueError('Duplicate training seed in the same comparison')
        item=dict(training_steps=training_steps,sigma=sigma,n_training_seeds=len(rows),images_per_seed=rows[0]['n_images'])
        for metric in METRICS:
            values=[r[metric] for r in rows]
            item[metric+'_mean']=statistics.mean(values)
            item[metric+'_seed_sd']=statistics.stdev(values) if len(values)>1 else None
        output.append(item)
    return output


def build_report(root):
    root=Path(root);plan=json.loads((root/'plan.json').read_text());state=json.loads((root/'campaign_status.json').read_text())
    reference_model=next((j['model'] for j in plan['jobs'] if j['id']=='base_noise'),None)
    cases=[];latent=defaultdict(lambda:defaultdict(list));input_scores={};base_rows=[]
    for job in plan['jobs']:
        if job['kind']!='evaluate' or state['jobs'].get(job['id'],{}).get('state')!='completed':continue
        folder=Path(job['output']);meta=json.loads((folder/'summary.json').read_text())
        with (folder/'per_image.csv').open() as stream:rows=list(csv.DictReader(stream))
        if job['id']=='base_noise':base_rows=rows
        for row in rows:
            key=(row['image'],float(row['sigma']),int(row['observation_seed']))
            values=tuple(float(row['input_'+metric]) for metric in METRICS)
            if key in input_scores and any(not math.isclose(a,b,abs_tol=1e-5,rel_tol=0) for a,b in zip(values,input_scores[key])):
                raise ValueError('Paired input scores changed between campaign jobs')
            input_scores[key]=values
        for sigma in job['sigmas']:cases.append(summarize_case(job,meta,rows,sigma))
        if job['model']==reference_model and job['method']=='euler' and job['steps']==32 and job['observation_seed']==0:
            for row in rows:
                if float(row['sigma'])==.2:
                    for metric in METRICS:latent[row['image']][metric].append(float(row[metric]))
    report=dict(state=state['state'],completed_cases=len(cases),cases=cases,training_seed_summary=seed_summary(cases),
                scope='Validation only. Image-level paired intervals condition on model and observation/latent seeds. Training-seed SD is reported separately; repeats are not pooled as independent images.')
    if base_rows:
        # A reference can contain several sigmas per image. Match the complete
        # sampling condition rather than overwriting earlier sigma rows.
        def reference_key(row):
            return (row['image'],float(row['sigma']),int(row['observation_seed']),
                    int(row['latent_seed']),row['method'],int(row['steps']))
        with (root/'baseline_reference/per_image.csv').open() as stream:reference=list(csv.DictReader(stream))
        previous={reference_key(r):r for r in reference}
        if len(previous)!=len(reference):raise ValueError('Duplicate baseline reference conditions')
        overlap=[r for r in base_rows if float(r['sigma'])==.2]
        report['baseline_reproduction']={metric:dict(
            mean_change=statistics.mean(float(r[metric])-float(previous[reference_key(r)][metric]) for r in overlap),
            max_absolute_change=max(abs(float(r[metric])-float(previous[reference_key(r)][metric])) for r in overlap)
        ) for metric in ('psnr','dists')}
    report['training']={}
    for job in plan['jobs']:
        if job['kind']=='train' and (Path(job['output'])/'train.jsonl').is_file():
            logs=[json.loads(s) for s in (Path(job['output'])/'train.jsonl').read_text().splitlines() if s.strip()]
            if logs:
                report['training'][job['model']]=dict(first_logged_step=logs[0]['step'],last_logged_step=logs[-1]['step'],
                    logged_updates=len(logs),unique_logged_steps=len({r['step'] for r in logs}),
                    repeated_logged_steps=len(logs)-len({r['step'] for r in logs}),
                    loop_seconds=sum(r['seconds'] for r in logs),last_100_mean_cfm_loss=statistics.mean(r['loss'] for r in logs[-100:]),
                    peak_pytorch_allocated_mib=max(r['peak_vram_bytes'] for r in logs)/1024**2)
    if latent:
        report['latent_metric_variability']=dict(images=len(latent),
            repetitions_per_image=sorted({len(values['psnr']) for values in latent.values()}),
            note='Variation of metric scores, not a direct pixel-diversity measurement',
            mean_within_image_sd={metric:statistics.mean(statistics.stdev(v[metric]) if len(v[metric])>1 else 0. for v in latent.values()) for metric in METRICS})
    (root/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    if cases:
        with (root/'cases.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(cases[0]));writer.writeheader();writer.writerows(cases)
        plot_reports(root,cases)
    finished=sum(j.get('state')=='completed' for j in state['jobs'].values())
    (root/'README_RESULTS.txt').write_text(
        'EQ2445 validation campaign\nState: %s\nCompleted jobs: %d/%d\nCompleted metric cases: %d\n'
        'Read report.json and cases.csv, plus campaign_status.json for failures.\n'
        'This package excludes model checkpoints and raw datasets.\n'
        'Examples use fixed class representatives plus explicitly selected perceptual regressions.\n'
        'Final test split has not been used.\n'%(state['state'],finished,len(plan['jobs']),len(cases)))
    return report


def plot_reports(root,cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    noise=[r for r in cases if r['method']=='euler' and r['steps']==32 and r['latent_seed']==0 and r['observation_seed']==0]
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,metric in zip(axes,METRICS):
        for model in sorted({r['model'] for r in noise}):
            rows=sorted([r for r in noise if r['model']==model],key=lambda r:r['sigma'])
            ax.plot([r['sigma'] for r in rows],[r[metric] for r in rows],'o-',label=model)
        base=sorted([r for r in noise if r['job']=='base_noise'],key=lambda r:r['sigma'])
        if base:ax.plot([r['sigma'] for r in base],[r['input_'+metric] for r in base],'k--',label='noisy input')
        ax.set(xlabel='Observation sigma',ylabel=metric.upper());ax.grid(True,alpha=.2)
    axes[0].legend(fontsize=7);fig.suptitle('Noise and training comparisons; validation only')
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(root/'noise_comparison.png',dpi=180);plt.close(fig)
    reference_model=next((r['model'] for r in cases if r['job']=='base_noise'),None)
    solver=[r for r in cases if r['model']==reference_model and r['sigma']==.2 and r['latent_seed']==0 and r['observation_seed']==0]
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,metric in zip(axes,METRICS):
        for method in ('euler','midpoint'):
            rows=sorted([r for r in solver if r['method']==method],key=lambda r:r['nfe'])
            if rows:ax.plot([r['nfe'] for r in rows],[r[metric] for r in rows],'o-',label=method)
        ax.set(xlabel='Actual vector-field evaluations (NFE)',ylabel=metric.upper());ax.grid(True,alpha=.2);ax.legend()
    fig.suptitle('Matched NFE comparisons: fixed checkpoint and observations')
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(root/'solver_comparison.png',dpi=180);plt.close(fig)


def package_results(root,archive,max_mb=100):
    root,archive=Path(root).resolve(),Path(archive).resolve()
    files=set();selection=[]
    patterns=['plan.json','campaign_status.json','dependencies.json','preflight.json','console.log',
              'report.json','report_error.txt','README_RESULTS.txt','cases.csv','*_comparison.png',
              'configs/*.json','source/**/*.py',
              'baseline_reference/*.json','baseline_reference/*.csv',
              'training/*/config.json','training/*/manifest.json','training/*/train.jsonl','training/*/environment_step_*.json',
              'evaluations/*/summary.json','evaluations/*/per_image.csv']
    for pattern in patterns:files.update(p for p in root.glob(pattern) if p.is_file())
    plan=json.loads((root/'plan.json').read_text())
    state=json.loads((root/'campaign_status.json').read_text());warnings=[]
    for job in plan['jobs']:
        if job['kind']=='evaluate' and state['jobs'].get(job['id'],{}).get('state')=='completed':
            try:examples=selected_examples(job)
            except (ValueError,TypeError,KeyError,OSError,csv.Error) as exc:
                warnings.append(dict(job=job['id'],error=str(exc)));continue
            for path,info in examples.items():
                files.add(path);selection.append(dict(job=job['id'],path=path.relative_to(root).as_posix(),**info))
    for path in files:
        if path.is_symlink() or root not in path.resolve().parents:
            raise ValueError('Refusing campaign file outside output root')
    if sum(p.stat().st_size for p in files)>max_mb*1024**2:
        raise ValueError('Campaign result package exceeds size budget')
    temporary=archive.with_suffix('.zip.tmp');inventory=[]
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as stream:
        for path in sorted(files):
            payload=path.read_bytes();name=path.relative_to(root).as_posix();stream.writestr(name,payload)
            inventory.append(dict(path=name,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest()))
        stream.writestr('example_selection.json',json.dumps(selection,indent=2))
        if warnings:stream.writestr('packaging_warnings.json',json.dumps(warnings,indent=2))
        stream.writestr('bundle_manifest.json',json.dumps(dict(files=inventory,note='No checkpoints/raw dataset. Full metrics retained; example-image selection is documented separately.'),indent=2))
    temporary.replace(archive)
    return archive
