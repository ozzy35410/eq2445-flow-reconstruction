"""One resumable GPU campaign: replication, direct baseline, data and resolution."""
import argparse
import csv
from datetime import datetime,timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time
from eq2445.data import read_manifest
from research.protocol import research_hash
from followup04.protocol import implementation_hash as previous_hash
from followup04.campaign import validate_evaluation as validate_previous_evaluation
from scripts.run_campaign import checkpoint_info,run_command,write_json,BudgetReached,preserve_partial,source_hash
from .protocol import ROOT,CORE_HASH,RESEARCH_HASH,FOLLOWUP04_HASH,implementation_hash,verify_installation,build_plan,file_hash,validation_signature
from .report import build_report,package


def dataset_manifest(plan,key):
    return read_manifest(plan['datasets'][key]['manifest'])


def validate_dataset(job,plan):
    key=job['dataset'];folder=Path(job['output']);manifest=dataset_manifest(plan,key)
    receipt=json.loads((folder/'receipt.json').read_text());original=dataset_manifest(plan,'original')
    if (receipt['source_sha256']!=implementation_hash() or receipt['original_manifest_sha256']!=plan['original_manifest_sha256'] or
        receipt['manifest_sha256']!=file_hash(folder/'manifest.json') or receipt['kind']!=key or receipt['final_test_scored'] is not False):
        raise ValueError('Dataset receipt identity changed')
    old={r['path']:r for r in original['images']};new={r['path']:r for r in manifest['images']}
    if not set(old).issubset(new):raise ValueError('Original identities were dropped')
    for name,row in old.items():
        if row['split']!=new[name]['split'] or row['group']!=new[name]['group']:raise ValueError('Held-out identities/groups changed')
        if key=='expanded' and row!=new[name]:raise ValueError('Original records changed during training expansion')
    for split in ('val','test'):
        if {r['path'] for r in manifest['images'] if r['split']==split}!={r['path'] for r in original['images'] if r['split']==split}:
            raise ValueError('Held-out split changed')
    if sum(r['split']=='train' for r in manifest['images'])!=plan['datasets'][key]['train']:raise ValueError('Training count changed')
    if key=='expanded' and validation_signature(manifest,64)!=validation_signature(original,64):raise ValueError('Validation pixels changed')
    if key=='source320' and (set(new)!=set(old) or receipt['minimum_selected_side']<256):raise ValueError('Invalid high-resolution source')
    return dict(manifest_sha256=file_hash(folder/'manifest.json'),receipt_sha256=file_hash(folder/'receipt.json'))


def validate_model(model,plan,config=None):
    info=checkpoint_info(model['checkpoint']);cfg=info['config']
    expected=implementation_hash() if model['source']=='followup05' else model['source']
    if (info['source_sha256']!=expected or info['step']!=model['optimizer_updates'] or cfg['seed']!=model['seed'] or
        cfg['image_size']!=model['image_size'] or info['manifest_sha256']!=file_hash(plan['datasets'][model['dataset']]['manifest'])):
        raise ValueError('Checkpoint identity changed: '+model['id'])
    if cfg['base_channels']!=plan['base_configuration']['base_channels']:raise ValueError('Network capacity changed')
    if model['label']=='observed_jitter01':
        if cfg.get('followup04')!={'source_jitter':.1} or cfg.get('research')!={'mode':'conditional_observed','zero_probability':0.}:
            raise ValueError('Wrong jitter objective')
    elif model['source']=='followup05':
        task='direct' if model['label']=='direct' else 'latent_flow'
        expected_spec=dict(task=task,dataset=model['dataset'],training_samples=plan['datasets'][model['dataset']]['train'])
        if cfg.get('followup05')!=expected_spec or 'research' in cfg or 'followup04' in cfg:raise ValueError('Wrong direct/flow training objective')
    else:
        expected_spec={'baseline':None,'observed':dict(mode='conditional_observed',zero_probability=0.),
                       'zero_mixture':dict(mode='conditional_latent',zero_probability=.1)}[model['label']]
        if cfg.get('research')!=expected_spec:raise ValueError('Wrong archived objective')
    if config is not None and {k:v for k,v in cfg.items() if k!='max_seconds'}!={k:v for k,v in config.items() if k!='max_seconds'}:
        raise ValueError('Training configuration changed')
    return dict(checkpoint_sha256=file_hash(model['checkpoint']))


def validate_evaluation(job,plan):
    folder=Path(job['output']);meta=json.loads((folder/'summary.json').read_text());model=plan['models'][job['model']]
    expected_model=implementation_hash() if model['source']=='followup05' else model['source']
    expected_eval=FOLLOWUP04_HASH if job['module']=='followup04.evaluate' else implementation_hash()
    if (meta['spec']!=job['spec'] or meta['checkpoint_sha256']!=file_hash(model['checkpoint']) or
        meta['optimizer_updates']!=model['optimizer_updates'] or meta['training_seed']!=model['seed'] or
        meta['model_source_sha256']!=expected_model or meta['evaluation_source_sha256']!=expected_eval or
        meta['manifest_sha256']!=file_hash(plan['datasets'][model['dataset']]['manifest']) or
        meta['image_size']!=model['image_size'] or meta['split']!='val' or meta['metrics']!='psnr_dists_lpips_alex'):
        raise ValueError('Evaluation identity changed: '+job['id'])
    images=meta['images'];allowed=plan['validation_images']
    if len(images)!=len(set(images)) or len(images)!=job['spec']['limit'] or not set(images).issubset(allowed):raise ValueError('Validation identities changed')
    if job['module']=='followup05.evaluate':
        if meta['validation_signature']!=validation_signature(dataset_manifest(plan,model['dataset']),model['image_size']):raise ValueError('Validation pixels changed')
    with (folder/'per_image.csv').open() as f:rows=list(csv.DictReader(f))
    variants={v['id']:v for v in job['spec']['variants']}
    wanted={(i,float(s),v) for i in images for s in job['spec']['sigmas'] for v in variants}
    keys=[(r['image'],float(r['sigma']),r['variant']) for r in rows]
    if len(keys)!=len(wanted) or set(keys)!=wanted:raise ValueError('Incomplete/duplicated evaluation grid')
    for r in rows:
        v=variants[r['variant']]
        if int(r['optimizer_updates'])!=model['optimizer_updates'] or int(r['training_seed'])!=model['seed']:raise ValueError('Training-update axis changed')
        if int(r['observation_seed'])!=v.get('observation_seed',0) or int(r['latent_seed'])!=v.get('latent_seed',0):raise ValueError('Noise pairing changed')
        solver=job['spec']['diagnostic_solver'] if job['spec']['family']=='code_sensitivity' else v
        calls=1 if solver['method']=='direct' else solver['ode_steps']*{'euler':1,'midpoint':2}[solver['method']]
        encoded=calls if job['spec']['family']=='code_sensitivity' and r['variant']==job['spec']['variants'][0]['id'] else 0
        if r['method']!=solver['method'] or int(r['ode_steps'])!=solver['ode_steps']:raise ValueError('Solver changed')
        if (int(r['nfe_decode']),int(r['nfe_encode']),int(r['nfe_total']))!=(calls,encoded,calls+encoded):raise ValueError('Network evaluation budget changed')
        for metric in ('mse','raw_output_mse','dists','lpips','input_dists','input_lpips'):
            if not math.isfinite(float(r[metric])):raise ValueError('Nonfinite metric')
        for metric in ('psnr','input_psnr'):
            value=float(r[metric])
            if math.isnan(value) or value==-math.inf:raise ValueError('Invalid identity PSNR')
    return dict(summary_sha256=file_hash(folder/'summary.json'),csv_sha256=file_hash(folder/'per_image.csv'))


def validate_reuse(job,plan,previous):
    old=next(j for j in previous['jobs'] if j['id']==job['previous_job'])
    old_status=json.loads((Path(plan['previous_root'])/'status.json').read_text())
    if old_status['jobs'][old['id']]['state']!='completed':raise ValueError('Archived job not completed')
    outputs=validate_previous_evaluation(old,previous['models'][old['model']],previous)
    if outputs!=old_status['jobs'][old['id']]['outputs']:raise ValueError('Archived measurements changed')
    folder=Path(job['output'])
    for name,key in [('summary.json','summary_sha256'),('per_image.csv','csv_sha256')]:
        if file_hash(folder/name)!=outputs[key]:raise ValueError('Copied archive measurement changed')
    receipt=json.loads((folder/'reuse_receipt.json').read_text())
    if receipt!=dict(previous_job=old['id'],previous_output=old['output'],outputs=outputs):raise ValueError('Reuse lineage changed')
    return dict(outputs,reuse_receipt_sha256=file_hash(folder/'reuse_receipt.json'))


def validate_job(job,plan,root,previous):
    if job['kind']=='prepare':return validate_dataset(job,plan)
    if job['kind']=='train':return validate_model(plan['models'][job['model']],plan,job['config'])
    if job['kind']=='evaluate':return validate_evaluation(job,plan)
    if job['kind']=='reuse':return validate_reuse(job,plan,previous)
    path=Path(job['output'])/'latency.json';result=json.loads(path.read_text())
    expected={m:plan['models'][m]['checkpoint'] for m in job['models']}
    if result['source_sha256']!=implementation_hash() or result['spec']!=dict(checkpoints=expected):raise ValueError('Benchmark provenance changed')
    wanted={(m,v) for m in job['models'] for v in (('direct',) if plan['models'][m]['label']=='direct' else ('e8','e32'))}
    if len(result['groups'])!=len(wanted) or {(r['model'],r['variant']) for r in result['groups']}!=wanted:raise ValueError('Incomplete benchmark groups')
    for row in result['groups']:
        if row['checkpoint_sha256']!=file_hash(expected[row['model']]) or row['n']!=100 or not math.isfinite(row['mean_seconds']) or row['mean_seconds']<=0:raise ValueError('Invalid benchmark')
    keys=[(r['model'],r['variant'],r['image'],r['repeat']) for r in result['rows']]
    if len(keys)!=len(wanted)*100 or len(keys)!=len(set(keys)):raise ValueError('Duplicated/incomplete latency observations')
    for r in result['rows']:
        if (r['model'],r['variant']) not in wanted or r['image'] not in plan['validation_images'] or r['repeat'] not in range(5):raise ValueError('Benchmark identities changed')
        if r['nfe']!={'direct':1,'e8':8,'e32':32}[r['variant']] or not math.isfinite(r['seconds']) or r['seconds']<=0:raise ValueError('Benchmark call count/timing changed')
    image_sets=[]
    for m,v in wanted:
        rows=[r for r in result['rows'] if r['model']==m and r['variant']==v];images={r['image'] for r in rows}
        if len(rows)!=100 or len(images)!=20:raise ValueError('Incomplete latency repetitions')
        if any({r['repeat'] for r in rows if r['image']==image}!=set(range(5)) for image in images):raise ValueError('Missing timing repeat')
        image_sets.append(images)
    if any(images!=image_sets[0] for images in image_sets):raise ValueError('Latency methods use different images')
    return dict(latency_sha256=file_hash(path))


def execute(job,plan,root,previous,log,deadline):
    if job['kind']=='train':
        folder=Path(job['output']);latest=folder/'latest.pt';snapshot=Path(job['checkpoint'])
        config=root/'configs'/(job['id']+'.json');write_json(config,job['config'])
        while not snapshot.exists():
            before=0
            if latest.exists():
                before=checkpoint_info(latest)['step']
                if before>job['target']:raise ValueError('Earlier snapshot missing; a later model cannot replace it')
                if before==job['target']:shutil.copy2(latest,snapshot);break
            elif folder.exists():preserve_partial(folder,root,job['id'])
            command=[sys.executable,'-u','-m',job['module'],'--config',str(config),'--out',str(folder)]
            if latest.exists():command+=['--resume',str(latest)]
            run_command(command,log,deadline)
            if checkpoint_info(latest)['step']<=before:raise ValueError('Training did not advance')
        return validate_job(job,plan,root,previous)
    folder=Path(job['output'])
    if folder.exists():preserve_partial(folder,root,job['id'])
    if job['kind']=='reuse':
        old=next(j for j in previous['jobs'] if j['id']==job['previous_job']);source=Path(old['output'])
        outputs=validate_previous_evaluation(old,previous['models'][old['model']],previous)
        old_status=json.loads((Path(plan['previous_root'])/'status.json').read_text())
        if outputs!=old_status['jobs'][old['id']]['outputs']:raise ValueError('Archived source changed')
        folder.mkdir(parents=True)
        for name in ('summary.json','per_image.csv','example_selection.json'):
            if (source/name).is_symlink():raise ValueError('Unexpected reuse symlink')
            shutil.copy2(source/name,folder/name)
        if (source/'examples').is_dir():
            for path in (source/'examples').iterdir():
                if path.is_symlink():raise ValueError('Unexpected archived example symlink')
            shutil.copytree(source/'examples',folder/'examples')
        write_json(folder/'reuse_receipt.json',dict(previous_job=old['id'],previous_output=old['output'],outputs=outputs))
    elif job['kind']=='prepare':
        key=job['dataset'];command=[sys.executable,'-u','-m','followup05.data','--kind',key,
            '--root',plan['datasets']['original']['root'],'--original-manifest',plan['datasets']['original']['manifest'],
            '--output',str(folder/'manifest.json'),'--receipt',str(folder/'receipt.json')]
        if key=='source320':command+=['--source320-root',plan['datasets'][key]['root'],'--downloads',str(ROOT/'data/downloads')]
        run_command(command,log,deadline)
    else:
        config=root/'configs'/(job['id']+'.json')
        if job['kind']=='benchmark':
            write_json(config,dict(checkpoints={m:plan['models'][m]['checkpoint'] for m in job['models']}))
            command=[sys.executable,'-u','-m','followup05.benchmark','--spec',str(config),'--out',str(folder)]
        else:
            write_json(config,job['spec']);model=plan['models'][job['model']]
            command=[sys.executable,'-u','-m',job['module'],'--checkpoint',model['checkpoint'],'--spec',str(config),'--out',str(folder)]
        run_command(command,log,deadline)
    return validate_job(job,plan,root,previous)


def run_jobs(plan,state,root,previous,log,deadline):
    for i,job in enumerate(plan['jobs'],1):
        if time.monotonic()>=deadline:raise BudgetReached('Per-invocation budget reached')
        recorded=state['jobs'].get(job['id'],{})
        if recorded.get('state')=='completed':
            try:
                if validate_job(job,plan,root,previous)!=recorded['outputs']:raise ValueError('Completed output was altered: '+job['id'])
            except Exception as exc:
                state['jobs'][job['id']]=dict(state='invalid',error=str(exc));write_json(root/'status.json',state);raise
            continue
        missing=[d for d in job['depends_on'] if state['jobs'].get(d,{}).get('state')!='completed']
        if missing:
            state['jobs'][job['id']]=dict(state='blocked',dependencies=missing);write_json(root/'status.json',state);continue
        print('[%d/%d] %s'%(i,len(plan['jobs']),job['id']),flush=True)
        state['jobs'][job['id']]=dict(state='running');write_json(root/'status.json',state);tick=time.monotonic()
        try:
            outputs=execute(job,plan,root,previous,log,deadline)
            state['jobs'][job['id']]=dict(state='completed',outputs=outputs,seconds=time.monotonic()-tick)
        except (BudgetReached,KeyboardInterrupt):
            state['jobs'][job['id']]=dict(state='pending');raise
        except Exception as exc:
            state['jobs'][job['id']]=dict(state='failed',error=str(exc));print('Failed:',job['id'],str(exc),flush=True)
        write_json(root/'status.json',state)
    state['state']='completed' if all(state['jobs'].get(j['id'],{}).get('state')=='completed' for j in plan['jobs']) else 'partial_failure'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('runs/followup05'))
    p.add_argument('--max-minutes',type=float,default=240.);p.add_argument('--resume',action='store_true');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    if not math.isfinite(a.max_minutes) or a.max_minutes<=0:p.error('Runtime budget must be positive')
    if source_hash()!=CORE_HASH or research_hash()!=RESEARCH_HASH or previous_hash()!=FOLLOWUP04_HASH:raise ValueError('Frozen model implementations changed')
    root=a.out.resolve();previous_root=ROOT/'runs/followup04'
    if a.dry_run:
        from followup04.protocol import build_plan as old_plan
        base=json.loads((ROOT/'configs/baseline64.json').read_text());previous=old_plan(ROOT,previous_root,base,True)
        print(json.dumps(build_plan(ROOT,root,base,previous),indent=2));return 0
    installation=verify_installation();previous=json.loads((previous_root/'plan.json').read_text());old_state=json.loads((previous_root/'status.json').read_text())
    if (old_state['state']!='completed' or previous['evaluation_source_sha256']!=FOLLOWUP04_HASH or
        any(j['state']!='completed' for j in old_state['jobs'].values())):raise ValueError('Use the completed Followup04 campaign')
    base=checkpoint_info(ROOT/'runs/imagenette_2000_02/train/latest.pt')['config']
    manifest=read_manifest(base['manifest'])
    if file_hash(base['manifest'])!=previous['manifest_sha256']:raise ValueError('Original dataset manifest changed')
    if {split:sum(r['split']==split for r in manifest['images']) for split in ('train','val','test')}!={'train':2000,'val':200,'test':200}:raise ValueError('Unexpected original split counts')
    plan=build_plan(ROOT,root,base,previous)
    plan.update(previous_root=str(previous_root),previous_plan_sha256=file_hash(previous_root/'plan.json'),
        previous_status_sha256=file_hash(previous_root/'status.json'),base_configuration=base,installation=installation,
        evaluation_source_sha256=implementation_hash(),original_manifest_sha256=file_hash(base['manifest']),
        validation_images=[r['path'] for r in manifest['images'] if r['split']=='val'])
    references={}
    for name,model in plan['models'].items():
        if model['origin']=='archived':references[name]=validate_model(model,plan)
    plan['references']=references
    if a.resume:
        if json.loads((root/'plan.json').read_text())!=plan:raise ValueError('Resume requires unchanged source, archive inputs, installation and configuration')
        state=json.loads((root/'status.json').read_text())
    else:
        if root.with_name(root.name+'_results.zip').exists():raise FileExistsError('Choose a fresh campaign output')
        root.mkdir(parents=True,exist_ok=False);(root/'configs').mkdir();(root/'preflight').mkdir()
        write_json(root/'plan.json',plan);state=dict(state='running',jobs={},started_utc=datetime.now(timezone.utc).isoformat())
        for folder in ('eq2445','research','followup04','followup05','scripts','tests'):
            shutil.copytree(ROOT/folder,root/'source'/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copy2(ROOT/'FOLLOWUP05_UPDATE_MANIFEST.json',root/'source/FOLLOWUP05_UPDATE_MANIFEST.json')
    lock=(root/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
    deadline=time.monotonic()+a.max_minutes*60
    def stop(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop);state['state']='running';write_json(root/'status.json',state)
    try:
        with (root/'console.log').open('a',buffering=1) as log:
            for module,extra in [('scripts.check_dependencies',['--output',str(root/'preflight/dependencies.json')]),
                ('scripts.run_tests',['--require-runtime','--require-module','test_research','--require-module','test_followup04','--require-module','test_followup05','--output',str(root/'preflight/tests.json')]),
                ('scripts.preflight',['--metrics','--lpips','--output',str(root/'preflight/gpu.json')])]:
                run_command([sys.executable,'-u','-m',module]+extra,log,deadline)
            packages=json.loads((root/'preflight/dependencies.json').read_text())['packages']
            if state.get('dependency_packages',packages)!=packages:raise ValueError('Dependencies changed during campaign')
            state['dependency_packages']=packages
            run_jobs(plan,state,root,previous,log,deadline)
    except BudgetReached:state['state']='budget_reached'
    except KeyboardInterrupt:state['state']='interrupted'
    except Exception as exc:state.update(state='failed',error=str(exc))
    finally:
        state['updated_utc']=datetime.now(timezone.utc).isoformat();write_json(root/'status.json',state)
        try:build_report(root);(root/'report_error.txt').unlink(missing_ok=True)
        except Exception as exc:(root/'report_error.txt').write_text(str(exc))
        archive=package(root);print('State:',state['state'],'Share this ZIP:',archive,flush=True);lock.close()
    return 0 if state['state']=='completed' else 1


if __name__=='__main__':sys.exit(main())
