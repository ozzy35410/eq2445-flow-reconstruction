"""Paired effects, numerical consistency and a small, allowlisted result bundle."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import zipfile


def condition_key(row):
    return (row['image'], float(row['sigma']), float(row['model_sigma']),
            int(row['observation_seed']), int(row['latent_seed']), row['distortion'])


def paired_changes(left, right, draws=3000):
    import numpy as np
    a = {condition_key(r): r for r in left}
    b = {condition_key(r): r for r in right}
    if len(a)!=len(left) or len(b)!=len(right):
        raise ValueError('Duplicate full observation condition')
    keys = sorted(set(a)&set(b))
    result = []
    for sigma in sorted({k[1] for k in keys}):
        subset = [k for k in keys if k[1]==sigma]
        for metric in ('mse', 'psnr', 'dists', 'lpips'):
            if not all(metric in a[k] and metric in b[k] for k in subset):
                continue
            values = np.array([float(a[k][metric])-float(b[k][metric]) for k in subset])
            item = dict(sigma=sigma, metric=metric, n_images=len(subset), difference='left minus right')
            if not np.isfinite(values).all():
                item['note']='No finite PSNR difference for exact identity; inspect MSE and perceptual metrics.'
            else:
                rng = np.random.RandomState(2445)
                samples = rng.choice(values, size=(draws,len(values)), replace=True).mean(axis=1)
                item.update(mean=float(values.mean()), ci95=list(map(float,np.percentile(samples,[2.5,97.5]))),
                            improved=int(np.sum(values>0 if metric=='psnr' else values<0)))
            result.append(item)
    return result


def build_report(root):
    import numpy as np
    root = Path(root)
    plan = json.loads((root/'plan.json').read_text())
    status = json.loads((root/'campaign_status.json').read_text())
    completed = {}
    cases = []
    for job in plan['jobs']:
        if job['kind']!='evaluate' or status['jobs'].get(job['id'],{}).get('state')!='completed':
            continue
        folder=Path(job['output'])
        with (folder/'per_image.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        meta=json.loads((folder/'summary.json').read_text())
        completed[job['id']] = (job, rows, meta)
        cases.append(dict(job=job['id'],checkpoint_step=meta['checkpoint_step'],case=meta['case'],
                          mode=meta['mode'],results=meta['results'],out_of_distribution=meta['out_of_distribution']))
    comparisons=[]
    pairs=[('solver_euler_8','solver_euler_32'),('solver_euler_200','solver_euler_32'),
           ('solver_midpoint_100','solver_euler_200'),('solver_midpoint_200','solver_euler_400'),
           ('short_low_noise','solver_euler_32'),('warm_start_diagnostic','solver_euler_32'),
           ('blank_condition_diagnostic','solver_euler_32'),
           ('observed_10000_noise','solver_euler_32'),('zero_mixture_10000_noise','solver_euler_32'),
           ('observed_10000_noise','clean_sigma0'),('zero_mixture_10000_noise','clean_sigma0')]
    for method,count in [('euler',8),('euler',32),('euler',200),('midpoint',100)]:
        pairs.append(('bf16_%s_%d'%(method,count),'solver_%s_%d'%(method,count)))
    for bits in (8,12,16):
        pairs += [('weight_%dbit'%bits,'solver_euler_32'),('code_%dbit'%bits,'roundtrip_midpoint_100')]
    for left,right in pairs:
        if left in completed and right in completed:
            comparisons.append(dict(left=left,right=right,paired=paired_changes(completed[left][1],completed[right][1])))
    numerical=[]
    reference=completed.get('solver_euler_400')
    if reference is not None:
        ref=np.load(Path(reference[0]['output'])/'outputs_float32.npy',mmap_mode='r',allow_pickle=False)
        ref_index={condition_key(row):i for i,row in enumerate(reference[1])}
        for name,(job,rows,meta) in completed.items():
            path=Path(job['output'])/'outputs_float32.npy'
            if name=='solver_euler_400' or not path.exists():
                continue
            values=np.load(path,mmap_mode='r',allow_pickle=False)
            changes=defaultdict(list)
            for i,row in enumerate(rows):
                key=condition_key(row)
                if key in ref_index:
                    changes[float(row['sigma'])].append(float(np.mean((values[i].astype(np.float64)-ref[ref_index[key]])**2)))
            numerical.extend(dict(job=name,reference='solver_euler_400',sigma=sigma,
                                  raw_state_mse=float(np.mean(v)),n_images=len(v)) for sigma,v in changes.items())
    report=dict(state=status['state'],cases=cases,comparisons=comparisons,numerical_consistency=numerical,
                scope='Validation only; paired image bootstrap with fixed model/observation/latent. No training-seed uncertainty or universal perceptual threshold is inferred.',
                numerical_reference='FP32 Euler 400 is a finite-budget consistency reference, not the exact learned ODE solution.',
                roundtrip_warning='Analysis consumes the original image and encodes image-specific information. Small roundtrip error alone proves neither denoising, Gaussian latents nor compression.',
                quantization_warning='Simulated float quantization only; nominal bits exclude headers/entropy coding and shared model cost. Conditional decoding also requires its condition.')
    (root/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def package_results(root):
    root=Path(root).resolve()
    archive=root.with_name(root.name+'_results.zip')
    paths=set()
    patterns=['plan.json','campaign_status.json','report.json','report_error.txt','console.log',
              'dependencies.json','preflight.json','configs/*.json','source/**/*.py',
              'training/*/config.json','training/*/manifest.json','training/*/train.jsonl','training/*/environment_step_*.json',
              'evaluations/*/summary.json','evaluations/*/per_image.csv']
    for pattern in patterns:
        paths.update(p for p in root.glob(pattern) if p.is_file())
    selection=[]
    completed_folders=None
    if (root/'plan.json').is_file() and (root/'campaign_status.json').is_file():
        plan=json.loads((root/'plan.json').read_text())
        status=json.loads((root/'campaign_status.json').read_text())
        completed_folders={Path(j['output']).resolve() for j in plan.get('jobs',[])
                           if j['kind']=='evaluate' and status['jobs'].get(j['id'],{}).get('state')=='completed'}
    for folder in sorted((root/'evaluations').glob('*')):
        if completed_folders is not None and folder.resolve() not in completed_folders:
            continue
        if not (folder/'summary.json').is_file() or not (folder/'per_image.csv').is_file():
            continue
        meta=json.loads((folder/'summary.json').read_text())
        index={image:i for i,image in enumerate(meta['images'])}
        groups=defaultdict(list)
        with (folder/'per_image.csv').open() as stream:
            for row in csv.DictReader(stream):
                groups[(row['sigma'],row['distortion'])].append(row)
        for _,rows in groups.items():
            chosen={}
            seen=set()
            for row in rows:
                group=Path(row['image']).parent.as_posix()
                if group not in seen:
                    chosen[row['image']]='first_in_fixed_order_per_class';seen.add(group)
            for metric in ('dists','lpips'):
                if metric in rows[0]:
                    for row in sorted(rows,key=lambda r:float(r[metric])-float(r['input_'+metric]),reverse=True)[:2]:
                        chosen.setdefault(row['image'],'largest_'+metric+'_regression_vs_input')
            for row in rows:
                if row['image'] in chosen:
                    image=folder/'examples'/('%04d_sigma_%s_%s.png'%(index[row['image']],row['sigma'],row['distortion']))
                    if image.is_file():
                        paths.add(image)
                        selection.append(dict(path=image.relative_to(root).as_posix(),image=row['image'],reason=chosen[row['image']]))
    inventory=[]
    if sum(p.stat().st_size for p in paths)>100*1024**2:
        raise ValueError('Result bundle exceeds 100 MiB; raw float arrays and checkpoints are excluded')
    for p in sorted(paths):
        if p.is_symlink() or root not in p.resolve().parents:
            raise ValueError('Result path escapes campaign root')
        inventory.append(dict(path=p.relative_to(root).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as stream:
        for p in sorted(paths):
            stream.write(p,p.relative_to(root).as_posix())
        stream.writestr('bundle_manifest.json',json.dumps(dict(files=inventory),indent=2))
        stream.writestr('example_selection.json',json.dumps(selection,indent=2))
    return archive
