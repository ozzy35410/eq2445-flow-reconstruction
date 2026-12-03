"""One bounded, resumable campaign; old 2k/10k checkpoints stay untouched."""
import argparse
from datetime import datetime,timezone
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time
from scripts.run_campaign import checkpoint_info,run_command,BudgetReached,write_json,preserve_partial,source_hash
from research.protocol import research_hash
from .protocol import ROOT,CORE_HASH,RESEARCH_HASH,build_plan,implementation_hash,file_hash,verify_installation
from .report import build_report,package


def expected_source(model):
    return implementation_hash() if model['expected_model_source']=='followup04' else model['expected_model_source']


def validate_model(model,manifest_hash,config=None):
    info=checkpoint_info(model['checkpoint'])
    if (info['step']!=model['optimizer_updates'] or info['source_sha256']!=expected_source(model) or
        info['manifest_sha256']!=manifest_hash or info['config']['seed']!=model['seed'] or info['config']['image_size']!=64):
        raise ValueError('Model identity changed: '+model['id'])
    objectives={'baseline':None,'observed':dict(mode='conditional_observed',zero_probability=0.),
                'zero_mixture':dict(mode='conditional_latent',zero_probability=.1),
                'unconditional':dict(mode='unconditional_latent',zero_probability=0.),
                'observed_jitter01':dict(mode='conditional_observed',zero_probability=0.)}
    if info['config'].get('research')!=objectives[model['label']]:raise ValueError('Wrong trained objective: '+model['id'])
    expected_jitter={'source_jitter':.1} if model['label']=='observed_jitter01' else None
    if info['config'].get('followup04')!=expected_jitter:raise ValueError('Wrong initial jitter configuration')
    if config is not None:
        if {k:v for k,v in info['config'].items() if k!='max_seconds'}!={k:v for k,v in config.items() if k!='max_seconds'}:
            raise ValueError('Training configuration changed: '+model['id'])
    return dict(checkpoint_sha256=file_hash(model['checkpoint']))


def validate_evaluation(job,model,plan):
    folder=Path(job['output']);meta=json.loads((folder/'summary.json').read_text())
    if (meta['spec']!=job['spec'] or meta['optimizer_updates']!=model['optimizer_updates'] or meta['training_seed']!=model['seed'] or
        meta['checkpoint_sha256']!=file_hash(model['checkpoint']) or meta['model_source_sha256']!=expected_source(model) or
        meta['evaluation_source_sha256']!=plan['evaluation_source_sha256'] or meta['manifest_sha256']!=plan['manifest_sha256'] or
        meta['split']!='val' or meta['metrics']!='psnr_dists_lpips_alex' or meta['image_size']!=64):
        raise ValueError('Evaluation identity mismatch: '+job['id'])
    images=meta['images']
    if len(set(images))!=job['spec']['limit'] or not set(images).issubset(plan['validation_images']):raise ValueError('Validation identities changed')
    variants={v['id']:v for v in job['spec']['variants']}
    with (folder/'per_image.csv').open() as stream:rows=list(csv.DictReader(stream))
    keys=[(r['image'],float(r['sigma']),r['variant']) for r in rows]
    expected={(i,float(s),v) for i in images for s in job['spec']['sigmas'] for v in variants}
    if len(keys)!=len(expected) or set(keys)!=expected:raise ValueError('Incomplete/duplicated evaluation grid')
    for row in rows:
        v=variants[row['variant']]
        if int(row['optimizer_updates'])!=model['optimizer_updates'] or int(row['training_seed'])!=model['seed']:raise ValueError('Training-update axis changed')
        if int(row['observation_seed'])!=v.get('observation_seed',0) or int(row['latent_seed'])!=v.get('latent_seed',0):raise ValueError('Noise pairing changed')
        settings=job['spec']['diagnostic_solver'] if job['spec']['family']=='code_sensitivity' else v
        expected_calls=settings['ode_steps']*{'euler':1,'midpoint':2,'rk4':4}[settings['method']]
        if int(row['nfe_decode'])!=expected_calls or int(row['ode_steps'])!=settings['ode_steps']:raise ValueError('ODE budget changed')
        encoding=expected_calls if job['spec']['family']=='code_sensitivity' and row['variant']==job['spec']['variants'][0]['id'] else 0
        if int(row['nfe_encode'])!=encoding:raise ValueError('Analysis NFE changed')
        if int(row['nfe_total'])!=int(row['nfe_encode'])+int(row['nfe_decode']):raise ValueError('Total NFE changed')
        for metric in ('dists','lpips','input_dists','input_lpips','mse','raw_output_mse'):
            if not math.isfinite(float(row[metric])):raise ValueError('Nonfinite metric')
        for metric in ('psnr','input_psnr'):
            value=float(row[metric])
            if math.isnan(value) or value==-math.inf:raise ValueError('Invalid identity PSNR')
    return dict(summary_sha256=file_hash(folder/'summary.json'),csv_sha256=file_hash(folder/'per_image.csv'))


def validate_job(job,plan,root):
    model=plan['models'][job['model']]
    if job['kind']=='train':return validate_model(dict(model,checkpoint=job['checkpoint']),plan['manifest_sha256'],job['config'])
    if job['kind']=='compare_prefix':
        return dict(receipt_sha256=file_hash(root/'prefix'/(job['id']+'.json')),
                    replay_sha256=file_hash(model['checkpoint']),reference_sha256=file_hash(job['reference']))
    return validate_evaluation(job,model,plan)


def execute(job,plan,root,log,deadline):
    model=plan['models'][job['model']]
    if job['kind']=='train':
        config_path=root/'configs'/(job['id']+'.json');write_json(config_path,job['config'])
        folder=Path(job['output']);latest=folder/'latest.pt';snapshot=Path(job['checkpoint'])
        while not snapshot.exists():
            previous=0
            if latest.exists():
                info=checkpoint_info(latest);previous=info['step']
                if previous>job['target']:raise ValueError('Missing earlier snapshot; cannot reconstruct it from a later checkpoint')
                if previous==job['target']:
                    shutil.copy2(latest,snapshot);break
            elif folder.exists():preserve_partial(folder,root,job['id'])
            command=[sys.executable,'-u','-m',job['module'],'--config',str(config_path),'--out',str(folder)]
            if latest.exists():command+=['--resume',str(latest)]
            run_command(command,log,deadline)
            if checkpoint_info(latest)['step']<=previous:raise ValueError('Training did not advance')
        return validate_job(job,plan,root)
    if job['kind']=='compare_prefix':
        receipt=root/'prefix'/(job['id']+'.json')
        run_command([sys.executable,'-u','-m','followup04.compare_prefix','--replay',model['checkpoint'],
                     '--reference',job['reference'],'--out',str(receipt)],log,deadline)
        return validate_job(job,plan,root)
    folder=Path(job['output'])
    if folder.exists():preserve_partial(folder,root,job['id'])
    config_path=root/'configs'/(job['id']+'.json');write_json(config_path,job['spec'])
    run_command([sys.executable,'-u','-m','followup04.evaluate','--checkpoint',model['checkpoint'],
                 '--spec',str(config_path),'--out',str(folder)],log,deadline)
    return validate_job(job,plan,root)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('runs/followup04'))
    parser.add_argument('--max-minutes',type=float,default=180.)
    parser.add_argument('--resume',action='store_true');parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if not math.isfinite(args.max_minutes) or args.max_minutes<=0:parser.error('Invalid runtime budget')
    if source_hash()!=CORE_HASH or research_hash()!=RESEARCH_HASH:raise ValueError('Frozen model implementations changed')
    root=args.out.resolve();short=ROOT/'runs/imagenette_2000_02/train/latest.pt'
    if args.dry_run:base=json.loads((ROOT/'configs/baseline64.json').read_text())
    else:
        installation=verify_installation();base=checkpoint_info(short)['config']
    reuse=(short.parent/'step_000200.pt').is_file()
    plan=build_plan(ROOT,root,base,reuse)
    if args.dry_run:
        print(json.dumps(plan,indent=2));return 0
    previous=ROOT/'runs/postmeeting03'
    previous_status=json.loads((previous/'campaign_status.json').read_text())
    previous_plan=json.loads((previous/'plan.json').read_text())
    if previous_status['state']!='completed' or previous_plan['research_source_sha256']!=RESEARCH_HASH:
        raise ValueError('Use the completed postmeeting03 campaign')
    manifest=Path(base['manifest']);manifest_hash=file_hash(manifest)
    if manifest_hash!=previous_plan['manifest_sha256']:raise ValueError('Archived data manifest changed')
    validation=[r['path'] for r in json.loads(manifest.read_text())['images'] if r['split']=='val']
    if len(set(validation))!=200:raise ValueError('Expected the fixed 200 validation identities')
    references={}
    for name,model in plan['models'].items():
        if model['origin']=='archived':
            references[name]=validate_model(model,manifest_hash)
    for job in plan['jobs']:
        if job['kind']=='compare_prefix':
            references[job['id']]=dict(reference_sha256=file_hash(job['reference']))
    plan.update(evaluation_source_sha256=implementation_hash(),manifest_sha256=manifest_hash,validation_images=validation,
                references=references,installation=installation,previous_plan_sha256=file_hash(previous/'plan.json'))
    if args.resume:
        if json.loads((root/'plan.json').read_text())!=plan:raise ValueError('Resume requires unchanged code, references, installation and settings')
        state=json.loads((root/'status.json').read_text())
    else:
        if root.with_name(root.name+'_results.zip').exists():raise FileExistsError('Choose a fresh output directory')
        root.mkdir(parents=True,exist_ok=False);(root/'configs').mkdir();(root/'prefix').mkdir();(root/'preflight').mkdir()
        write_json(root/'plan.json',plan)
        state=dict(state='running',jobs={},started_utc=datetime.now(timezone.utc).isoformat())
        for folder in ('eq2445','research','followup04','scripts','tests'):
            shutil.copytree(ROOT/folder,root/'source'/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copy2(ROOT/'FOLLOWUP04_UPDATE_MANIFEST.json',root/'source/FOLLOWUP04_UPDATE_MANIFEST.json')
    lock=(root/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
    deadline=time.monotonic()+args.max_minutes*60
    def stop(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    state['state']='running';write_json(root/'status.json',state)
    try:
        with (root/'console.log').open('a',buffering=1) as log:
            commands=[('scripts.check_dependencies',['--output',str(root/'preflight/dependencies.json')]),
                      ('scripts.run_tests',['--require-runtime','--require-module','test_research','--require-module','test_followup04','--output',str(root/'preflight/tests.json')]),
                      ('scripts.preflight',['--metrics','--lpips','--output',str(root/'preflight/gpu.json')])]
            for module,extra in commands:run_command([sys.executable,'-u','-m',module]+extra,log,deadline)
            versions=json.loads((root/'preflight/dependencies.json').read_text())['packages']
            if state.get('dependency_packages',versions)!=versions:raise ValueError('Dependencies changed during the campaign')
            state['dependency_packages']=versions
            for i,job in enumerate(plan['jobs'],1):
                if time.monotonic()>=deadline:raise BudgetReached('Invocation budget reached')
                if state['jobs'].get(job['id'],{}).get('state')=='completed':
                    try:
                        if validate_job(job,plan,root)!=state['jobs'][job['id']]['outputs']:raise ValueError('Completed output changed')
                    except Exception as exc:
                        state['jobs'][job['id']]=dict(state='invalid',error=str(exc));raise
                    continue
                if job['kind']!='train' and not Path(plan['models'][job['model']]['checkpoint']).is_file():
                    state['jobs'][job['id']]=dict(state='blocked',reason='Required model checkpoint missing');continue
                print('[%d/%d] %s'%(i,len(plan['jobs']),job['id']),flush=True)
                state['jobs'][job['id']]=dict(state='running');write_json(root/'status.json',state);tick=time.monotonic()
                try:
                    outputs=execute(job,plan,root,log,deadline)
                    state['jobs'][job['id']]=dict(state='completed',outputs=outputs,seconds=time.monotonic()-tick)
                except (BudgetReached,KeyboardInterrupt):state['jobs'][job['id']]=dict(state='pending');raise
                except Exception as exc:
                    state['jobs'][job['id']]=dict(state='failed',error=str(exc));print('Failed:',job['id'],str(exc),flush=True)
                write_json(root/'status.json',state)
            state['state']='completed' if all(v['state']=='completed' for v in state['jobs'].values()) else 'partial_failure'
    except BudgetReached:state['state']='budget_reached'
    except KeyboardInterrupt:state['state']='interrupted'
    except Exception as exc:state.update(state='failed',error=str(exc))
    finally:
        state['updated_utc']=datetime.now(timezone.utc).isoformat();write_json(root/'status.json',state)
        try:
            build_report(root);(root/'report_error.txt').unlink(missing_ok=True)
        except Exception as exc:(root/'report_error.txt').write_text(str(exc))
        archive=package(root);print('State:',state['state'],'Share this ZIP:',archive,flush=True);lock.close()
    return 0 if state['state']=='completed' else 1


if __name__=='__main__':sys.exit(main())
