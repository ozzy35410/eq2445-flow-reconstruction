"""Pure experiment planning and provenance; imports no training framework."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
from followup04.protocol import CORE_HASH,RESEARCH_HASH,file_hash,variant,code_variants

ROOT=Path(__file__).resolve().parents[1]
FOLLOWUP04_HASH='90bdad950f9dd8e0a7832c03222773f3b83995b934eb14137f4101a5becb7c0c'
DATA_URL='https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz'
SOURCE_PAGE='https://github.com/fastai/imagenette'


def implementation_hash():
    digest=hashlib.sha256()
    for folder in ('eq2445','research','followup04','followup05'):
        for path in sorted((ROOT/folder).glob('*.py')):
            digest.update((folder+'/'+path.name).encode());digest.update(path.read_bytes())
    return digest.hexdigest()


def verify_installation(root=ROOT):
    root=Path(root).resolve();manifest=json.loads((root/'FOLLOWUP05_UPDATE_MANIFEST.json').read_text())
    names=[r['path'] for r in manifest['files']]
    if len(names)!=len(set(names)):raise ValueError('Duplicated installation paths')
    for row in manifest['files']:
        rel=Path(row['path']);path=root/rel
        if rel.is_absolute() or '..' in rel.parts or path.is_symlink() or root not in path.resolve().parents:
            raise ValueError('Invalid installation path')
        if not path.is_file() or file_hash(path)!=row['sha256']:raise ValueError('Incomplete/changed update: '+row['path'])
    for name in ('tests/test_research.py','tests/test_followup04.py','tests/test_followup05.py','scripts/run_tests.py'):
        if name not in names:raise ValueError('Required tests missing from the update')
    return dict(files_verified=len(names),manifest_sha256=file_hash(root/'FOLLOWUP05_UPDATE_MANIFEST.json'))


def validation_signature(manifest,size):
    rows=sorted((dict(path=r['path'],sha256=r['sha256']) for r in manifest['images'] if r['split']=='val'),key=lambda r:r['path'])
    return hashlib.sha256(json.dumps(dict(size=size,records=rows),sort_keys=True).encode()).hexdigest()


def aggregate(rows):
    grouped=defaultdict(list)
    for row in rows:grouped[(row['variant'],float(row['sigma']))].append(row)
    result=[]
    columns=('psnr','dists','lpips','mse','raw_output_mse','input_psnr','input_dists','input_lpips',
             'sampling_seconds','output_clipped_fraction')
    for (name,sigma),items in sorted(grouped.items()):
        entry=dict(variant=name,sigma=sigma,n_images=len(items),scores={})
        for col in columns:
            if col not in items[0]:continue
            values=[float(r[col]) for r in items]
            if any(not math.isfinite(v) for v in values):
                if col not in ('psnr','input_psnr') or any(math.isnan(v) or v==-math.inf for v in values):raise ValueError('Nonfinite metric')
                entry['scores'][col]=dict(mean=None,positive_infinity_count=sum(v==math.inf for v in values))
            else:entry['scores'][col]=dict(mean=statistics.mean(values),std=statistics.stdev(values) if len(values)>1 else 0.)
        result.append(entry)
    return result


def build_plan(project,out,base,previous):
    project,out=Path(project),Path(out);models={};jobs=[]
    datasets=dict(original=dict(root=base['data_root'],manifest=base['manifest'],train=2000,minimum_side=None),
        expanded=dict(root=base['data_root'],manifest=str(out/'datasets/expanded/manifest.json'),train=6000,minimum_side=None),
        source320=dict(root=str(project/'data/imagenette2-320/train'),manifest=str(out/'datasets/source320/manifest.json'),train=2000,minimum_side=256))
    def register(name,label,seed,updates,checkpoint,source,config=None,dataset='original',size=64,origin='new'):
        item=dict(id=name,label=label,seed=seed,optimizer_updates=updates,checkpoint=str(checkpoint),source=source,
                  dataset=dataset,image_size=size,origin=origin)
        if config is not None:item['config']=config
        models[name]=item;return name
    reuse_ids=[]
    # Archive validated measurements as jobs, retaining the checkpoint lineage.
    for old in previous['jobs']:
        name=old['id']
        selected=(name.startswith('replication_') and name.endswith('u010000') or
                  name.startswith('progress_baseline_s2445_') or
                  name.startswith('progress_observed_s2445_u010000') or
                  name.startswith('progress_zero_mixture_s2445_u010000') or
                  name.startswith('progress_observed_jitter01_s2445_') or
                  name in ('code_baseline','code_observed','code_observed_jitter01'))
        if old['kind']!='evaluate' or not selected:continue
        old_model=previous['models'][old['model']];model_id='archive_'+old_model['id']
        register(model_id,old_model['label'],old_model['seed'],old_model['optimizer_updates'],old_model['checkpoint'],
                 old_model['expected_model_source'],origin='archived')
        if old_model['expected_model_source']=='followup04':models[model_id]['source']=FOLLOWUP04_HASH
        job_id='reuse_'+name;reuse_ids.append(job_id)
        jobs.append(dict(id=job_id,kind='reuse',stage='core',model=model_id,previous_job=name,
                         output=str(out/'evaluations'/job_id),depends_on=[],spec=old['spec']))
    def train_chain(label,seed,dataset='original',size=64,targets=(200,2000,10000),jitter=False,task='direct'):
        folder=out/'training'/('%s_%s_%d_s%d'%(label,dataset,size,seed));last=None
        ids=[]
        for target in targets:
            cfg=dict(base,seed=seed,image_size=size,max_steps=target,data_root=datasets[dataset]['root'],
                     manifest=datasets[dataset]['manifest'],checkpoint_every=250,keep_every=2000)
            source=FOLLOWUP04_HASH if jitter else 'followup05'
            if jitter:cfg.update(research=dict(mode='conditional_observed',zero_probability=0.),followup04=dict(source_jitter=.1))
            else:
                cfg['followup05']=dict(task=task,dataset=dataset,training_samples=datasets[dataset]['train'])
                cfg['batch_size'],cfg['accumulation']={64:(8,4),128:(4,8),256:(1,32)}[size]
            name='%s_%s_%d_s%d_u%06d'%(label,dataset,size,seed,target)
            register(name,label,seed,target,folder/('step_%06d.pt'%target),source,cfg,dataset,size)
            deps=([last] if last else [])+([] if dataset=='original' else ['prepare_'+dataset])
            stage={'original':'core','expanded':'data','source320':'resolution'}[dataset]
            job_id='train_'+name
            jobs.append(dict(id=job_id,kind='train',stage=stage,model=name,target=target,config=cfg,
                             output=str(folder),checkpoint=models[name]['checkpoint'],module='followup04.train' if jitter else 'followup05.train',depends_on=deps))
            last=job_id;ids.append(name)
        return ids
    def evaluate(model_id,backend='followup05.evaluate',family='generation'):
        model=models[model_id];name='eval_'+model_id+('_code' if family=='code_sensitivity' else '')
        is_direct=model.get('config',{}).get('followup05',{}).get('task')=='direct'
        vs=[dict(id='direct',method='direct',ode_steps=0,observation_seed=0,latent_seed=0)] if is_direct else [variant('e8',ode_steps=8),variant('e32')]
        if family=='code_sensitivity':
            selected={'float','clip_r6','q8_r6','q12_r6','q16_r6','q8_maxabs','noise_0.001_s0','noise_0.001_s1'}
            vs=[v for v in code_variants() if v['id'] in selected]
        limit=40 if family=='code_sensitivity' or model['dataset']=='source320' else 200
        spec=dict(family=family,variants=vs,sigmas=[.2] if family=='code_sensitivity' else [0.,.05,.2,.4],
                  limit=limit,balanced=limit==40,diagnostic_solver=dict(method='midpoint',ode_steps=100))
        jobs.append(dict(id=name,kind='evaluate',stage={'original':'core','expanded':'data','source320':'resolution'}[model['dataset']],
                         model=model_id,module=backend,output=str(out/'evaluations'/name),spec=spec,depends_on=['train_'+model_id]))
    for seed in (2446,2447):
        chain=train_chain('observed_jitter01',seed,jitter=True)
        for m in chain:evaluate(m,'followup04.evaluate')
        evaluate(chain[-1],'followup04.evaluate','code_sensitivity')
    for seed in (2445,2446,2447):
        for model in train_chain('direct',seed):evaluate(model)
    direct=next(m['id'] for m in models.values() if m['label']=='direct' and m['seed']==2445 and m['optimizer_updates']==10000)
    benchmark_models=[next(m['id'] for m in models.values() if m['label']==label and m['seed']==2445 and m['optimizer_updates']==10000 and m['origin']=='archived')
                      for label in ('baseline','observed','zero_mixture','observed_jitter01')]+[direct]
    jobs.append(dict(id='matched_latency',kind='benchmark',stage='core',models=benchmark_models,
                     output=str(out/'benchmark'),depends_on=['train_'+direct]+reuse_ids))
    for dataset in ('expanded','source320'):
        jobs.append(dict(id='prepare_'+dataset,kind='prepare',stage='data' if dataset=='expanded' else 'resolution',dataset=dataset,
                         output=str(Path(datasets[dataset]['manifest']).parent),depends_on=[]))
        if dataset=='expanded':
            for label,task in [('baseline','latent_flow'),('direct','direct')]:
                for model in train_chain(label,2445,dataset=dataset,task=task):evaluate(model)
        else:
            for size in (64,128,256):
                for model in train_chain('baseline',2445,dataset=dataset,size=size,targets=(200,2000),task='latent_flow'):evaluate(model)
    # Finish each training chain before its evaluations, with core work first.
    ordered=[]
    for stage in ('core','data','resolution'):
        part=[j for j in jobs if j['stage']==stage]
        ordered += [j for j in part if j['kind'] in ('reuse','prepare')]
        ordered += [j for j in part if j['kind']=='train']
        ordered += [j for j in part if j['kind'] in ('evaluate','benchmark')]
    assert len({j['id'] for j in ordered})==len(ordered)
    seen=set()
    for job in ordered:
        assert set(job['depends_on']).issubset(seen),(job['id'],job['depends_on'])
        seen.add(job['id'])
    return dict(version=1,models=models,jobs=ordered,datasets=datasets,reserved_test_used=False,
        training_updates_meaning='optimizer steps; effective batch 32',stage_order=['core','data','resolution'],
        resolution_scope='One-seed 200/2000-update pilot on a common 320-pixel source; native metrics grouped by resolution.')
