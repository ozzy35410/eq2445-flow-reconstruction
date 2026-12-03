"""Paired effects, separate training-seed variation and compact diagnostic handoff."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics
import zipfile
from followup04.report import paired


def build_report(root):
    root=Path(root);plan=json.loads((root/'plan.json').read_text());state=json.loads((root/'status.json').read_text())
    cases=[];records={};provenance=[]
    for job in plan['jobs']:
        if job['kind'] not in ('reuse','evaluate') or state['jobs'].get(job['id'],{}).get('state')!='completed':continue
        folder=Path(job['output']);meta=json.loads((folder/'summary.json').read_text());model=plan['models'][job['model']]
        with (folder/'per_image.csv').open() as f:rows=list(csv.DictReader(f))
        records[job['id']]=(job,model,rows)
        provenance.append(dict(job=job['id'],model=model['id'],origin=model['origin'],checkpoint_sha256=meta['checkpoint_sha256'],
            manifest_sha256=meta['manifest_sha256'],evaluation_source_sha256=meta['evaluation_source_sha256']))
        for item in meta['results']:
            cases.append(dict(job=job['id'],label=model['label'],training_seed=model['seed'],optimizer_updates=model['optimizer_updates'],
                dataset=model['dataset'],image_size=model['image_size'],family=job['spec']['family'],origin=model['origin'],**item))
    lookup={}
    for job,model,rows in records.values():
        if job['spec']['family']=='generation':
            key=(model['label'],model['dataset'],model['image_size'],model['seed'],model['optimizer_updates'])
            if key in lookup:raise ValueError('Duplicated model evaluation')
            lookup[key]=rows
    comparisons=[]
    def select(rows,v):return [r for r in rows if r['variant']==v]
    def add(kind,left,right,a,b,**meta):
        comparisons.append(dict(kind=kind,left=left,right=right,**meta,paired=paired(a,b,ignore_variant=True)))
    for key,rows in lookup.items():
        label,dataset,size,seed,updates=key
        for variant in sorted({r['variant'] for r in rows}):
            selected=select(rows,variant)
            inputs=[dict(r,**{m:r['input_'+m] for m in ('psnr','dists','lpips')}) for r in selected]
            add('vs_input',str(key)+':'+variant,'own_observed_input',selected,inputs)
        if label in ('direct','observed_jitter01') and dataset=='original':
            references=['baseline','zero_mixture','observed']+(['observed_jitter01'] if label=='direct' else [])
            for reference in references:
                other=lookup.get((reference,dataset,size,seed,updates))
                if other:
                    for variant in ('e8','e32'):
                        left_variant='direct' if label=='direct' else variant
                        add('model',label+':'+left_variant,reference+':'+variant,select(rows,left_variant),select(other,variant),training_seed=seed,optimizer_updates=updates)
        earlier=[n for n in (200,2000) if n<updates]
        for n in earlier:
            previous=lookup.get((label,dataset,size,seed,n))
            if previous:
                for variant in sorted({r['variant'] for r in rows}&{r['variant'] for r in previous}):
                    add('training_progress',str(key)+':'+variant,str(n),select(rows,variant),select(previous,variant))
        if dataset=='expanded':
            previous=lookup.get((label,'original',size,seed,updates))
            if previous:
                for variant in sorted({r['variant'] for r in rows}&{r['variant'] for r in previous}):
                    add('training_data',label+':6000:'+variant,label+':2000:'+variant,select(rows,variant),select(previous,variant),optimizer_updates=updates)
    for job,model,rows in records.values():
        if job['spec']['family']=='code_sensitivity':
            base=select(rows,'float')
            for variant in sorted({r['variant'] for r in rows}-{'float'}):add('code_intervention',job['id']+':'+variant,'float',select(rows,variant),base,training_seed=model['seed'])
    grouped=defaultdict(list)
    for row in cases:grouped[(row['label'],row['dataset'],row['image_size'],row['family'],row['optimizer_updates'],row['variant'],row['sigma'])].append(row)
    seeds=[]
    for key,items in sorted(grouped.items()):
        if len({r['training_seed'] for r in items})!=len(items):raise ValueError('Repeated training seed mean')
        label,dataset,size,family,updates,variant,sigma=key
        record=dict(label=label,dataset=dataset,image_size=size,family=family,optimizer_updates=updates,variant=variant,sigma=sigma,
                    training_seeds=sorted(r['training_seed'] for r in items),scores={})
        for metric in ('psnr','dists','lpips','rms_amplification','code_error_mse'):
            if not all(metric in r['scores'] for r in items):continue
            values=[r['scores'][metric]['mean'] for r in items]
            record['scores'][metric]=dict(mean=None if None in values else statistics.mean(values),
                seed_sd=statistics.stdev(values) if len(values)>1 and None not in values else None)
        seeds.append(record)
    resources=[]
    for folder in sorted({j['output'] for j in plan['jobs'] if j['kind']=='train'}):
        path=Path(folder);log=path/'train.jsonl'
        if not log.is_file():continue
        iterations=[json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        if not iterations:continue
        cfg=json.loads((path/'config.json').read_text())
        resources.append(dict(folder=folder,image_size=cfg['image_size'],seed=cfg['seed'],
            microbatch=cfg['batch_size'],accumulation=cfg['accumulation'],effective_batch=cfg['batch_size']*cfg['accumulation'],
            logged_optimizer_iterations=len(iterations),maximum_logged_step=max(r['step'] for r in iterations),
            logged_loop_seconds=sum(r['seconds'] for r in iterations),mean_iteration_seconds=statistics.mean(r['seconds'] for r in iterations),
            peak_torch_allocated_bytes=max(r['peak_vram_bytes'] for r in iterations),
            note='Log includes recomputed iterations if work after a saved checkpoint was interrupted; allocation excludes non-PyTorch GPU usage.'))
    report=dict(state=state['state'],cases=cases,comparisons=comparisons,training_seed_summary=seeds,provenance=provenance,training_resources=resources,
        scope='Validation only; 200 optimizer updates distinct from ODE steps. Image bootstrap fixes model/noise; training seeds summarized separately.',
        direct_baseline='Same ConditionalUNet parameter count, fixed time zero, residual target x-y, one network call. Equal updates/effective batch; not a claim of optimal denoiser architecture.',
        data_control='2000 vs 6000 training images on the same 160-pixel source, same validation pixels and fixed optimizer budget.',
        resolution_control='Common 320-pixel source and photo identities, one seed, 200/2000 updates. Native metrics grouped by image size; noise is iid at each native resolution. Cross-resolution scores are not a single ranking.',
        code_control='Encoder sees the original and conditional decoder needs y. Float rounding simulation; no compression or integer-kernel claim.',
        final_test_used=False)
    if (root/'benchmark/latency.json').is_file():report['latency']=json.loads((root/'benchmark/latency.json').read_text())
    (root/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');return report


def package(root,max_mb=80):
    root=Path(root).resolve();archive=root.with_name(root.name+'_results.zip')
    patterns=['plan.json','status.json','report.json','report_error.txt','console.log','preflight/*.json','datasets/**/*.json',
        'configs/*.json','benchmark/*.json','source/**/*.py','source/**/*.sh','source/*.json',
        'training/*/config.json','training/*/manifest.json','training/*/train.jsonl','training/*/environment_step_*.json',
        'evaluations/*/summary.json','evaluations/*/per_image.csv','evaluations/*/example_selection.json','evaluations/*/reuse_receipt.json']
    paths={p for pattern in patterns for p in root.glob(pattern) if p.is_file()};total=sum(p.stat().st_size for p in paths);omitted=[]
    for p in sorted(root.glob('evaluations/*/examples/*.png')):
        if total+p.stat().st_size>max_mb*1024**2:omitted.append(p.relative_to(root).as_posix());continue
        paths.add(p);total+=p.stat().st_size
    inventory=[]
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(paths):
            if p.is_symlink() or root not in p.resolve().parents:raise ValueError('Results path escapes the campaign')
            name=p.relative_to(root).as_posix();inventory.append(dict(path=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()));z.write(p,name)
        z.writestr('bundle_manifest.json',json.dumps(dict(files=inventory,omitted_example_images=omitted),indent=2))
        z.writestr('README_RESULTS.txt','Read status.json first. This is a resumable multi-stage validation campaign. Weights, source photos and dataset downloads stay on KTH.\n')
    return archive
