"""Grouped effects and a compact results ZIP; no pooling of training seeds."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile


def paired(left,right,ignore_variant=False):
    import numpy as np
    def key(r):return (r['image'],float(r['sigma']),None if ignore_variant else r['variant'],int(r['observation_seed']),int(r['latent_seed']))
    a={key(r):r for r in left};b={key(r):r for r in right}
    if len(a)!=len(left) or len(b)!=len(right):raise ValueError('Duplicated paired conditions')
    groups=defaultdict(list)
    for k in sorted(set(a)&set(b)):groups[(k[1],k[2])].append(k)
    result=[]
    for (sigma,variant),keys in groups.items():
        for metric in ('psnr','dists','lpips'):
            x=np.array([float(a[k][metric]) for k in keys]);y=np.array([float(b[k][metric]) for k in keys])
            record=dict(sigma=sigma,variant=variant,metric=metric,n_images=len(keys))
            if not np.isfinite(x).all() or not np.isfinite(y).all():record['note']='Infinite identity PSNR; inspect MSE.'
            else:
                delta=x-y;rng=np.random.RandomState(2445)
                means=rng.choice(delta,size=(3000,len(delta)),replace=True).mean(axis=1)
                record.update(model_minus_reference=float(delta.mean()),ci95=list(map(float,np.percentile(means,[2.5,97.5]))),
                              improved=int(np.sum(delta>0 if metric=='psnr' else delta<0)))
            result.append(record)
    return result


def build_report(root):
    root=Path(root);plan=json.loads((root/'plan.json').read_text());status=json.loads((root/'status.json').read_text())
    cases=[];data={};progress={};prefix=[]
    for job in plan['jobs']:
        if status['jobs'].get(job['id'],{}).get('state')!='completed':continue
        if job['kind']=='compare_prefix':
            prefix.append(dict(job=job['id'],**json.loads((root/'prefix'/(job['id']+'.json')).read_text())));continue
        if job['kind']!='evaluate':continue
        folder=Path(job['output']);meta=json.loads((folder/'summary.json').read_text())
        with (folder/'per_image.csv').open() as stream:rows=list(csv.DictReader(stream))
        model=plan['models'][job['model']];data[job['id']]=(job,rows,meta)
        for r in meta['results']:
            cases.append(dict(job=job['id'],label=model['label'],training_seed=model['seed'],optimizer_updates=model['optimizer_updates'],
                              checkpoint_origin=model['origin'],family=job['spec']['family'],**r))
        if job['spec']['family']=='generation' and not job['id'].startswith('noise_repeats_'):
            progress[(model['label'],model['seed'],model['optimizer_updates'])]=rows
    comparisons=[]
    for label in ('baseline','observed','zero_mixture','observed_jitter01'):
        for seed in (2445,2446,2447):
            for early,later in ((200,2000),(2000,10000),(200,10000)):
                a,b=(label,seed,later),(label,seed,early)
                if a in progress and b in progress:comparisons.append(dict(kind='training_progress',label=label,seed=seed,
                    updates_left=later,updates_right=early,paired=paired(progress[a],progress[b])))
    for label in ('observed','zero_mixture','observed_jitter01'):
        for seed in (2445,2446,2447):
            a,b=(label,seed,10000),('baseline',seed,10000)
            if a in progress and b in progress:comparisons.append(dict(kind='model_comparison',left=label,right='baseline',seed=seed,paired=paired(progress[a],progress[b])))
    for name,(job,rows,meta) in data.items():
        if job['spec']['family']=='code_sensitivity':
            baseline=[r for r in rows if r['variant']=='float']
            for variant in sorted({r['variant'] for r in rows}-{'float'}):
                comparisons.append(dict(kind='code_intervention',job=name,variant=variant,
                    paired=paired([r for r in rows if r['variant']==variant],baseline,True)))
        elif name.startswith('noise_repeats_'):
            for variant in sorted({r['variant'] for r in rows}):
                selected=[r for r in rows if r['variant']==variant]
                baseline=[dict(r,**{metric:r['input_'+metric] for metric in ('psnr','dists','lpips')}) for r in selected]
                comparisons.append(dict(kind='repeated_noise_vs_own_input',job=name,variant=variant,paired=paired(selected,baseline)))
    groups=defaultdict(list)
    for row in cases:
        if row['family']=='generation' and row['variant'] in ('e8','e32') and not row['job'].startswith('noise_repeats_'):
            groups[(row['label'],row['optimizer_updates'],row['variant'],row['sigma'])].append(row)
    seeds=[]
    for (label,updates,variant,sigma),rows in sorted(groups.items()):
        if len({r['training_seed'] for r in rows})!=len(rows):raise ValueError('Duplicated seed mean')
        item=dict(label=label,optimizer_updates=updates,variant=variant,sigma=sigma,training_seeds=[r['training_seed'] for r in rows],scores={})
        for metric in ('psnr','dists','lpips'):
            values=[r['scores'][metric]['mean'] for r in rows]
            if any(v is None for v in values):item['scores'][metric]=dict(mean=None)
            else:item['scores'][metric]=dict(mean=statistics.mean(values),seed_sd=statistics.stdev(values) if len(values)>1 else None)
        seeds.append(item)
    warnings=[p['job']+': replayed weights differ beyond the declared tolerance; do not claim an exact archived training trajectory.' for p in prefix if not p['weights_close']]
    report=dict(state=status['state'],meaning_of_200='optimizer updates, not integration steps',cases=cases,warnings=warnings,
        prefix_checks=prefix,comparisons=comparisons,training_seed_summary=seeds,
        scope='Validation only. Image bootstrap fixes the model and noise. Seed SD is separate; repeats are not new independent images.',
        numerical_reference='RK4 1600 is finite-budget and not a guaranteed exact solution.',
        code_accounting='Float quantization simulation. Roundtrip encoder sees the original; conditional decoding also needs y. No codec or integer-kernel speed claim.')
    (root/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def package(root,max_mb=95):
    root=Path(root).resolve();archive=root.with_name(root.name+'_results.zip')
    patterns=['plan.json','status.json','report.json','report_error.txt','console.log','preflight/*.json',
              'configs/*.json','prefix/*.json','source/**/*.py','source/*.json',
              'training/*/config.json','training/*/manifest.json','training/*/train.jsonl','training/*/environment_step_*.json',
              'evaluations/*/summary.json','evaluations/*/per_image.csv','evaluations/*/example_selection.json']
    paths={p for pattern in patterns for p in root.glob(pattern) if p.is_file()}
    total=sum(p.stat().st_size for p in paths);omitted=[]
    for p in sorted(root.glob('evaluations/*/examples/*.png')):
        if total+p.stat().st_size>max_mb*1024**2:omitted.append(p.relative_to(root).as_posix());continue
        paths.add(p);total+=p.stat().st_size
    records=[]
    for p in sorted(paths):
        if p.is_symlink() or root not in p.resolve().parents:raise ValueError('Bundle path escapes output')
        records.append(dict(path=p.relative_to(root).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(paths):z.write(p,p.relative_to(root).as_posix())
        z.writestr('bundle_manifest.json',json.dumps(dict(files=records,omitted_example_images=omitted),indent=2))
        z.writestr('README_RESULTS.txt','Followup04: 200 means optimizer updates. Read status.json before interpreting partial results. Checkpoints and large tensor caches are excluded.\n')
    return archive
