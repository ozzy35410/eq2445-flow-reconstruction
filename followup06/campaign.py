"""Sequential broad investigation, resumable jobs and interim result bundles."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from scripts.run_campaign import run_command,write_json,checkpoint_info,preserve_partial,BudgetReached
from eq2445.data import read_manifest
from .protocol import ROOT,FROZEN,build_plan,implementation_hash,file_hash,check_frozen,verify_installation,recorded_reference_hashes
from .report import build_report,package


def checkpoint_references(models):
    items={name:item for name,item in models.items() if item['origin']=='archived'}
    # One child runtime import reads every checkpoint; controller remains framework-free.
    code="""import json,sys,torch
paths=json.loads(sys.argv[1]); result={}
for name,path in paths.items():
 s=torch.load(path,map_location='cpu',weights_only=True)
 result[name]={k:s[k] for k in ('step','config','source_sha256','manifest_sha256')}
print(json.dumps(result))
"""
    result=subprocess.run([sys.executable,'-c',code,json.dumps({k:v['checkpoint'] for k,v in items.items()})],capture_output=True,text=True,timeout=180)
    if result.returncode: raise RuntimeError(result.stderr[-3000:])
    meta=json.loads(result.stdout); refs={}
    for name,item in items.items():
        s=meta[name]
        if s['step']!=10000 or s['config']['seed']!=item['seed'] or s['config']['image_size']!=64 or s['source_sha256']!=item['source']:
            raise ValueError('Archived checkpoint identity changed: '+name)
        if file_hash(s['config']['manifest'])!=s['manifest_sha256']: raise ValueError('Archived manifest changed')
        refs[name]=dict(checkpoint_sha256=file_hash(item['checkpoint']),**s)
    return refs


def validate_job(job,plan,root):
    if job['kind']=='train':
        m=plan['models'][job['spec']['model']]; s=checkpoint_info(m['checkpoint'])
        if s['step']!=m['optimizer_updates'] or s['source_sha256']!=implementation_hash(): raise ValueError('New checkpoint identity changed')
        if s['config']!=m['config'] or s['manifest_sha256']!=plan['manifest_sha256']: raise ValueError('New checkpoint configuration changed')
        return dict(checkpoint_sha256=file_hash(m['checkpoint']))
    path=Path(job['output']); meta=json.loads((path/'summary.json').read_text())
    if meta.get('evaluation_source_sha256')!=implementation_hash() or meta.get('final_test_used') is not False:
        raise ValueError('Study source/test scope changed')
    if job['kind']=='evaluate':
        m=plan['models'][job['spec']['model']]
        if (meta['spec']!=job['spec'] or meta['checkpoint_sha256']!=file_hash(m['checkpoint']) or
            meta['training_seed']!=m['seed'] or meta['optimizer_updates']!=m['optimizer_updates'] or
            meta['manifest_sha256']!=plan['manifest_sha256'] or meta['split']!='val' or
            meta['metrics']!='psnr_dists_lpips_alex' or len(meta['images'])!=job['spec']['limit'] or
            not set(meta['images']).issubset(plan['validation_images'])):
            raise ValueError('Evaluation identity changed')
        import csv
        with (path/'per_image.csv').open() as stream: rows=list(csv.DictReader(stream))
        keys=[(r['image'],r['sigma'],r['variant']) for r in rows]
        if not keys or len(keys)!=len(set(keys)): raise ValueError('Duplicated/empty measurement rows')
        grids={name:{(r['sigma'],r['variant']) for r in rows if r['image']==name} for name in meta['images']}
        if not all(grid==next(iter(grids.values())) and grid for grid in grids.values()) or {r['image'] for r in rows}!=set(meta['images']):
            raise ValueError('Incomplete per-image condition grid')
        for r in rows:
            mse=float(r['mse']); psnr=float(r['psnr'])
            expected=math.inf if mse==0 else -10*math.log10(mse)
            if (math.isfinite(expected) and abs(psnr-expected)>1e-8) or (expected==math.inf and psnr!=math.inf) or math.isnan(psnr): raise ValueError('PSNR/MSE disagreement')
            if r.get('identity_residual') and abs(float(r['identity_residual']))>1e-9: raise ValueError('Decomposition failed')
            for metric in ('dists','lpips','input_dists','input_lpips','raw_mse'):
                if not math.isfinite(float(r[metric])): raise ValueError('Nonfinite image metric')
            if r.get('method'):
                expected_calls=int(r['steps'])*{'euler':1,'midpoint':2,'rk4':4}[r['method']]
                if meta['objective'].get('source')=='denoiser': expected_calls+=1
                if int(r['nfe_per_output'])!=expected_calls or int(r['nfe_total'])!=int(r['k'])*expected_calls:
                    raise ValueError('Inference call accounting changed')
    if job['kind']=='teacher':
        index=Path(root)/'teacher_cache/index.json'
        if file_hash(index)!=meta['cache_index_sha256']: raise ValueError('Teacher cache index changed')
        for row in meta['cache_index']['files']:
            if file_hash(index.parent/row['path'])!=row['sha256']: raise ValueError('Teacher cache payload changed')
    return {p.name:file_hash(p) for p in path.iterdir() if p.is_file() and p.suffix in ('.json','.csv','.npz')}


def execute(job,plan,root,log,deadline):
    if job['kind']=='train':
        m=plan['models'][job['spec']['model']]; folder=Path(job['spec']['folder']); latest=folder/'latest.pt'; snap=Path(m['checkpoint'])
        config=root/'configs'/(job['id']+'.json'); write_json(config,m['config'])
        while not snap.exists():
            before=0
            if latest.exists():
                before=checkpoint_info(latest)['step']
                if before>job['spec']['target']: raise ValueError('Required early snapshot is absent')
                if before==job['spec']['target']: shutil.copy2(latest,snap); break
            command=[sys.executable,'-u','-m','followup06.train','--config',str(config),'--out',str(folder)]
            if latest.exists(): command+=['--resume',str(latest)]
            run_command(command,log,deadline)
            if checkpoint_info(latest)['step']<=before: raise ValueError('Training did not advance')
        Path(job['output']).mkdir(parents=True,exist_ok=True)
        write_json(Path(job['output'])/'summary.json',dict(evaluation_source_sha256=implementation_hash(),final_test_used=False,
            checkpoint_sha256=file_hash(snap),optimizer_updates=m['optimizer_updates'],training_seed=m['seed']))
    else:
        folder=Path(job['output'])
        if folder.exists() and job['kind']!='toy': preserve_partial(folder,root,job['id'])
        spec=root/'configs'/(job['id']+'.json'); write_json(spec,job)
        if job['kind']=='evaluate':
            local=root/'configs'/(job['id']+'_spec.json'); write_json(local,job['spec'])
            command=[sys.executable,'-u','-m','followup06.evaluate','--checkpoint',plan['models'][job['spec']['model']]['checkpoint'],
                '--spec',str(local),'--out',str(folder)]
        elif job['kind']=='toy':
            command=[sys.executable,'-u','-m','followup06.toy','--out',str(folder),'--steps',str(job['spec']['steps'])]
        else: command=[sys.executable,'-u','-m','followup06.studies','--job',str(spec),'--plan',str(root/'plan.json'),'--root',str(root)]
        run_command(command,log,deadline)
    return validate_job(job,plan,root)


def refresh(root,plots=True):
    lock=(root/'.bundle.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX)
    try:
        build_report(root,plots); (root/'report_error.txt').unlink(missing_ok=True)
    except Exception as exc:
        (root/'report_error.txt').write_text(str(exc))
    archive=package(root); lock.close(); return archive


def run_jobs(plan,state,root,log,deadline):
    last_bundle=0.
    for i,job in enumerate(plan['jobs'],1):
        if (root/'STOP_AFTER_JOB').exists(): state['state']='stopped_by_user'; return
        if time.monotonic()>=deadline: raise BudgetReached('Invocation time limit')
        old=state['jobs'].get(job['id'],{})
        if old.get('state')=='completed':
            if validate_job(job,plan,root)!=old['outputs']: raise ValueError('Completed output changed: '+job['id'])
            continue
        missing=[name for name in job['depends_on'] if state['jobs'].get(name,{}).get('state')!='completed']
        if missing:
            state['jobs'][job['id']]=dict(state='blocked',dependencies=missing); write_json(root/'status.json',state); continue
        state['jobs'][job['id']]=dict(state='running'); write_json(root/'status.json',state)
        print('[%d/%d] %s — %s'%(i,len(plan['jobs']),job['id'],','.join(job['questions'])),flush=True)
        started=time.monotonic()
        try:
            outputs=execute(job,plan,root,log,deadline)
            state['jobs'][job['id']]=dict(state='completed',outputs=outputs,seconds=time.monotonic()-started)
        except (BudgetReached,KeyboardInterrupt):
            state['jobs'][job['id']]=dict(state='pending'); raise
        except Exception as exc:
            state['jobs'][job['id']]=dict(state='failed',error=str(exc)); print('Failed:',job['id'],str(exc),flush=True)
        write_json(root/'status.json',state)
        build_report(root,plots=False)
        if time.monotonic()-last_bundle>1200 or i in (1,7,15):
            print('Interim ZIP:',refresh(root),flush=True); last_bundle=time.monotonic()
    state['state']='completed' if all(v.get('state')=='completed' for v in state['jobs'].values()) else 'partial_failure'


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,default=Path('runs/followup06'))
    p.add_argument('--previous',type=Path,default=ROOT/'runs/followup05'); p.add_argument('--max-minutes',type=float,default=1440.)
    p.add_argument('--resume',action='store_true'); p.add_argument('--dry-run',action='store_true'); a=p.parse_args()
    if not math.isfinite(a.max_minutes) or a.max_minutes<=0: p.error('Positive time budget required')
    check_frozen(); root=a.out.resolve(); oldroot=a.previous.resolve()
    if a.dry_run:
        prevpath=oldroot/'plan.json'
        if not prevpath.exists(): prevpath=ROOT/'artifacts/followup05_review/received_metadata/plan.json'
        previous=json.loads(prevpath.read_text()); base=previous['base_configuration']
        print(json.dumps(build_plan(ROOT,root,base,previous),indent=2)); return 0
    installation=verify_installation(); previous=json.loads((oldroot/'plan.json').read_text()); oldstatus=json.loads((oldroot/'status.json').read_text())
    if oldstatus['state']!='completed' or previous['evaluation_source_sha256']!=FROZEN['followup05']:
        raise ValueError('Use the completed Followup05 installation and checkpoints')
    base=previous['base_configuration']; manifest=read_manifest(base['manifest'])
    if {s:sum(r['split']==s for r in manifest['images']) for s in ('train','val','test')}!={'train':2000,'val':200,'test':200}:
        raise ValueError('Original split counts changed')
    plan=build_plan(ROOT,root,base,previous); refs=checkpoint_references(plan['models'])
    expected=recorded_reference_hashes(previous,oldstatus,plan['models'])
    if any(refs[name]['checkpoint_sha256']!=digest for name,digest in expected.items()):
        raise ValueError('Archived weights differ from the audited Followup05 run')
    for m in plan['models'].values():
        if m['origin']=='new':
            m['config']['followup06']['direct_checkpoint_sha256']=refs['direct_s2445']['checkpoint_sha256']
            m['config']['followup06']['teacher_checkpoint_sha256']=refs['baseline_s2445']['checkpoint_sha256']
    plan.update(references=refs,installation=installation,previous_plan_sha256=file_hash(oldroot/'plan.json'),
        previous_status_sha256=file_hash(oldroot/'status.json'),manifest_sha256=file_hash(base['manifest']),
        validation_images=[r['path'] for r in manifest['images'] if r['split']=='val'])
    if a.resume:
        if json.loads((root/'plan.json').read_text())!=plan: raise ValueError('Resume requires unchanged inputs, source and configuration')
        state=json.loads((root/'status.json').read_text()); (root/'STOP_AFTER_JOB').unlink(missing_ok=True)
    else:
        root.mkdir(parents=True,exist_ok=False); (root/'configs').mkdir(); (root/'preflight').mkdir()
        write_json(root/'plan.json',plan); state=dict(state='running',jobs={},started_utc=datetime.now(timezone.utc).isoformat())
        for folder in ('eq2445','research','followup04','followup05','followup06','scripts','tests'):
            shutil.copytree(ROOT/folder,root/'source'/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copy2(ROOT/'FOLLOWUP06_UPDATE_MANIFEST.json',root/'source/FOLLOWUP06_UPDATE_MANIFEST.json')
        for filename in ('FOLLOWUP06_PLAN.md','RESEARCH_QUESTIONS_2026-11-04.md'):
            shutil.copy2(ROOT/'docs'/filename,root/'source'/filename)
    lock=(root/'.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.setdefault('OMP_NUM_THREADS','2'); os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
    deadline=time.monotonic()+60*a.max_minutes; state['state']='running'; write_json(root/'status.json',state)
    def stop(signum,frame): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    try:
        with (root/'console.log').open('a',buffering=1) as log:
            modules=[('scripts.check_dependencies',['--output',str(root/'preflight/dependencies.json')]),
                ('scripts.run_tests',['--require-runtime','--require-module','test_followup06','--require-module','test_followup06_runtime','--output',str(root/'preflight/tests.json')]),
                ('scripts.preflight',['--metrics','--lpips','--output',str(root/'preflight/gpu.json')])]
            for module,extra in modules: run_command([sys.executable,'-u','-m',module]+extra,log,deadline)
            packages=json.loads((root/'preflight/dependencies.json').read_text())['packages']
            if state.get('dependency_packages',packages)!=packages: raise ValueError('Dependencies changed')
            state['dependency_packages']=packages; run_jobs(plan,state,root,log,deadline)
    except BudgetReached: state['state']='budget_reached'
    except KeyboardInterrupt: state['state']='interrupted'
    except Exception as exc: state.update(state='failed',error=str(exc))
    finally:
        state['updated_utc']=datetime.now(timezone.utc).isoformat(); write_json(root/'status.json',state)
        archive=refresh(root); print('State:',state['state'],'Share:',archive,flush=True); lock.close()
    return 0 if state['state']=='completed' else 1


if __name__=='__main__': sys.exit(main())
