"""Run the next validation experiments as one resumable, single-GPU campaign."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


PROJECT = Path(__file__).resolve().parents[1]
VERSION = 1
METRICS = ('psnr', 'dists', 'lpips')


class BudgetReached(Exception):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def source_hash():
    digest = hashlib.sha256()
    for path in sorted((PROJECT/'eq2445').glob('*.py')):
        digest.update(path.name.encode()); digest.update(path.read_bytes())
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def make_jobs(base, out, config, limit=200):
    """The base Euler-32 case is reused for solver/latent comparisons."""
    base, out = Path(base), Path(out)
    base_step, seed = int(config['max_steps']), int(config['seed'])
    extended_step = 10000
    if base_step != 2000:
        raise ValueError('This protocol expects the validated 2000-step baseline')
    jobs = [dict(id='dependencies', kind='setup', module='scripts.check_dependencies', output='dependencies.json'),
            dict(id='preflight', kind='setup', module='scripts.preflight', output='preflight.json'),
            dict(id='tests', kind='setup', module='scripts.run_tests')]
    models = dict(base_2000=dict(checkpoint=str(base/'train/latest.pt'), seed=seed, steps=base_step))

    def evaluation(name, model, sigmas, method='euler', steps=32, latent=0, examples=False, depends=None):
        jobs.append(dict(id=name, kind='evaluate', model=model, checkpoint=models[model]['checkpoint'],
                         training_seed=models[model]['seed'], training_steps=models[model]['steps'],
                         sigmas=sigmas, method=method, steps=steps, latent_seed=latent, observation_seed=0,
                         limit=limit, save_examples=limit if examples else 0,
                         output=str(out/'evaluations'/name), depends_on=depends or []))

    evaluation('base_noise', 'base_2000', [.05, .1, .2, .4], examples=True)
    for method, counts in [('euler', [8, 16]), ('midpoint', [4, 8, 16])]:
        for count in counts:
            evaluation('solver_%s_%d' % (method, count), 'base_2000', [.2], method, count)
    for latent in [1, 2]:
        evaluation('latent_%d' % latent, 'base_2000', [.2], latent=latent, examples=True)
    specifications = [('long_10000', seed, extended_step, models['base_2000']['checkpoint']),
                      ('seed%d_2000' % (seed+1), seed+1, base_step, None),
                      ('seed%d_2000' % (seed+2), seed+2, base_step, None)]
    for model, train_seed, target, resume in specifications:
        training = out/'training'/model
        cfg = dict(config, seed=train_seed, max_steps=target)
        models[model] = dict(checkpoint=str(training/'latest.pt'), seed=train_seed, steps=target)
        job_id = 'train_'+model
        jobs.append(dict(id=job_id, kind='train', model=model, config=cfg, target=target,
                         output=str(training), resume=resume, depends_on=[]))
        evaluation(model+'_noise', model, [.05, .1, .2, .4], examples=model=='long_10000', depends=[job_id])
    return jobs


def make_confirmation_jobs(previous_plan, out):
    """Reuse the 10000-step reference; replicate it and check sampling choices."""
    out=Path(out)
    previous={job['id']:job for job in previous_plan['jobs']}
    reference=previous['long_10000_noise']
    if reference['training_steps']!=10000 or reference['training_seed']!=2445:
        raise ValueError('Confirmation expects the completed 2445/2446/2447 campaign')
    jobs=[dict(job) for job in previous_plan['jobs'] if job['kind']=='setup']
    reference=dict(reference, id='base_noise', model='base_10000',
                   output=str(out/'evaluations/base_noise'), depends_on=[],
                   reuse_from=reference['output'])
    jobs.append(reference)

    def evaluation(name, model='base_10000', checkpoint=reference['checkpoint'], seed=2445,
                   sigmas=None, method='euler', steps=32, latent=0, observation=0, depends=None, examples=False):
        jobs.append(dict(id=name, kind='evaluate', model=model, checkpoint=checkpoint,
                         training_seed=seed, training_steps=10000, sigmas=sigmas or [.2],
                         method=method, steps=steps, latent_seed=latent, observation_seed=observation,
                         limit=200, save_examples=200 if examples else 0,
                         output=str(out/'evaluations'/name), depends_on=depends or []))

    # Euler-32 from the earlier campaign is reused; no GPU duplicate.
    for method, counts in [('euler',[8,16,64,128]),('midpoint',[4,8,16,32,64])]:
        for count in counts:
            evaluation('solver_%s_%d'%(method,count),method=method,steps=count,
                       examples=method=='euler' and count==8)
    for latent in (1,2):
        evaluation('latent_%d'%latent,latent=latent)
    for observation in (1,2):
        evaluation('observation_%d'%observation,sigmas=[.05,.1,.2,.4],observation=observation)
    for seed in (2446,2447):
        earlier=previous['train_seed%d_2000'%seed]
        model='seed%d_10000'%seed
        config=dict(earlier['config'],max_steps=10000)
        training=out/'training'/model
        train_id='train_'+model
        jobs.append(dict(id=train_id,kind='train',model=model,config=config,target=10000,
                         output=str(training),resume=str(Path(earlier['output'])/'latest.pt'),depends_on=[]))
        evaluation(model+'_noise',model=model,checkpoint=str(training/'latest.pt'),seed=seed,
                   sigmas=[.05,.1,.2,.4],depends=[train_id],examples=True)
    return jobs


def checkpoint_info(path):
    # Keep the controller lightweight: only a child process imports PyTorch.
    code = (
        "import json,sys,torch; "
        "s=torch.load(sys.argv[1],map_location='cpu',weights_only=True); "
        "print(json.dumps({k:s[k] for k in ['step','config','source_sha256','manifest_sha256']}))"
    )
    result = subprocess.run([sys.executable,'-c',code,str(path)],capture_output=True,text=True,timeout=60)
    if result.returncode:
        raise RuntimeError('Cannot read checkpoint %s: %s'%(path,result.stderr[-2000:]))
    return json.loads(result.stdout)


def validate_evaluation(job, plan):
    folder = Path(job['output'])
    meta = json.loads((folder/'summary.json').read_text())
    with (folder/'per_image.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    expected = dict(checkpoint_step=job['training_steps'], checkpoint_sha256=sha256(job['checkpoint']),
                    source_sha256=plan['source_sha256'], manifest_sha256=plan['manifest_sha256'],
                    split='val', method=job['method'], steps=job['steps'],
                    latent_seed=job['latent_seed'], observation_seed=job['observation_seed'], lpips=True)
    for name, value in expected.items():
        if meta.get(name) != value:
            raise ValueError('%s: inconsistent evaluation %s' % (job['id'], name))
    expected_pairs = {(name, sigma) for name in plan['validation_images'] for sigma in job['sigmas']}
    pairs = [(r['image'], float(r['sigma'])) for r in rows]
    if len(pairs) != len(expected_pairs) or set(pairs) != expected_pairs:
        raise ValueError(job['id']+': incomplete or duplicated validation images')
    for row in rows:
        for name in ('method', 'steps', 'latent_seed', 'observation_seed'):
            if str(row[name]) != str(job[name]):
                raise ValueError(job['id']+': per-image sampling conditions changed')
        for metric in METRICS:
            for column in (metric, 'input_'+metric):
                if not math.isfinite(float(row[column])):
                    raise ValueError(job['id']+': non-finite '+column)
        expected_nfe=job['steps']*(1 if job['method']=='euler' else 2)
        if float(row['nfe'])!=expected_nfe:
            raise ValueError(job['id']+': actual NFE differs from the planned solver budget')
    return dict(checkpoint_sha256=meta['checkpoint_sha256'], summary_sha256=sha256(folder/'summary.json'),
                csv_sha256=sha256(folder/'per_image.csv'))


def validate_training(job, plan):
    checkpoint = Path(job['output'])/'latest.pt'
    info = checkpoint_info(checkpoint)
    if info['step'] != job['target'] or info['source_sha256'] != plan['source_sha256'] or info['manifest_sha256'] != plan['manifest_sha256']:
        raise ValueError(job['id']+': checkpoint target/source/manifest mismatch')
    mutable = {'max_seconds'}
    if {k:v for k,v in info['config'].items() if k not in mutable} != {k:v for k,v in job['config'].items() if k not in mutable}:
        raise ValueError(job['id']+': checkpoint training config mismatch')
    return dict(checkpoint_sha256=sha256(checkpoint), step=info['step'])


def run_command(command, log, deadline):
    remaining = deadline-time.monotonic()
    if remaining <= 0:
        raise BudgetReached('Campaign wall-time budget reached')
    print('$ '+' '.join(map(str, command)), flush=True)
    log.write('$ '+' '.join(map(str, command))+'\n'); log.flush()
    process = subprocess.Popen(list(map(str, command)), cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
    started = time.monotonic(); next_notice = started+60
    try:
        while process.poll() is None:
            now = time.monotonic()
            if now >= deadline:
                raise BudgetReached('Campaign budget reached; checkpointed work can be resumed')
            if now >= next_notice:
                print('Still running (%d seconds); details in console.log' % (now-started), flush=True)
                next_notice = now+60
            time.sleep(.5)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()


def preserve_partial(folder, root, job_id):
    folder = Path(folder)
    if folder.is_symlink() or root.resolve() not in folder.resolve().parents:
        raise ValueError('Partial output must be a real directory inside the campaign')
    if folder.exists():
        attempts = root/'attempts'; attempts.mkdir(exist_ok=True)
        name = job_id+'_'+str(time.time_ns())
        folder.rename(attempts/name)


def execute_job(job, plan, root, log, deadline):
    command = [sys.executable, '-u', '-m']
    if job['kind']=='setup':
        args = []
        if job['id']=='preflight': args += ['--metrics', '--lpips']
        if job['id']=='tests': args += ['--require-runtime']
        if 'output' in job: args += ['--output', str(root/job['output'])]
        run_command(command+[job['module']]+args, log, deadline)
        return {}
    if job['kind']=='evaluate':
        folder = Path(job['output'])
        if folder.exists():
            try:
                return validate_evaluation(job, plan)
            except (ValueError, OSError, KeyError, json.JSONDecodeError):
                preserve_partial(folder, root, job['id'])
        if 'reuse_from' in job:
            earlier=dict(job,output=job['reuse_from'])
            actual=validate_evaluation(earlier,plan)
            if actual!=job['reuse_outputs']:
                raise ValueError('Previously completed reference changed')
            folder.mkdir(parents=True)
            for name in ('summary.json','per_image.csv'):
                shutil.copy2(Path(job['reuse_from'])/name,folder/name)
            if (Path(job['reuse_from'])/'examples').is_dir():
                shutil.copytree(Path(job['reuse_from'])/'examples',folder/'examples')
            return validate_evaluation(job,plan)
        args = ['eq2445.evaluate', '--checkpoint', job['checkpoint'], '--out', job['output'],
                '--split', 'val', '--limit', job['limit'], '--sigmas', *job['sigmas'], '--method', job['method'],
                '--steps', job['steps'], '--latent-seed', job['latent_seed'], '--observation-seed', job['observation_seed'],
                '--lpips', '--save-examples', job['save_examples']]
        run_command(command+list(map(str,args)), log, deadline)
        return validate_evaluation(job, plan)
    folder = Path(job['output'])
    config_path = root/'configs'/(job['model']+'.json')
    config_path.parent.mkdir(exist_ok=True)
    write_json(config_path, job['config'])
    previous_step = -1
    while True:
        latest = folder/'latest.pt'
        resume = job['resume']
        if latest.exists():
            info = checkpoint_info(latest)
            if info['step']==job['target']:
                return validate_training(job, plan)
            if info['step']>=job['target'] or info['step']==previous_step:
                raise ValueError(job['id']+': training did not advance toward the target')
            previous_step = info['step']; resume = str(latest)
        elif folder.exists():
            preserve_partial(folder, root, job['id'])
        args = ['eq2445.train', '--config', str(config_path), '--out', str(folder)]
        if resume: args += ['--resume', resume]
        run_command(command+args, log, deadline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-run', type=Path, default=Path('runs/imagenette_2000_02'))
    parser.add_argument('--previous-campaign',type=Path,
                        help='Confirm a completed first campaign: replicate 10000 steps and extend sampling checks')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='Skip verified completed jobs and resume partial training')
    parser.add_argument('--max-minutes', type=float, default=90, help='Wall-time budget per invocation')
    args = parser.parse_args()
    if not math.isfinite(args.max_minutes) or args.max_minutes<=0: parser.error('Invalid time budget')
    base, root = args.base_run.resolve(), args.out.resolve()
    config = json.loads((base/'train/config.json').read_text())
    meta = json.loads((base/'val/summary.json').read_text())
    checkpoint = base/'train/latest.pt'
    if sha256(checkpoint)!=meta['checkpoint_sha256'] or meta['checkpoint_step']!=2000:
        raise ValueError('Base checkpoint changed; use the verified 2000-step run')
    base_info=checkpoint_info(checkpoint)
    if base_info['step']!=2000 or base_info['config']!=config:
        raise ValueError('Saved baseline config differs from its checkpoint')
    if source_hash()!=meta['source_sha256'] or sha256(config['manifest'])!=meta['manifest_sha256']:
        raise ValueError('Model source or data manifest changed since the verified baseline')
    manifest = json.loads(Path(config['manifest']).read_text())
    images = [r['path'] for r in manifest['images'] if r['split']=='val']
    if len(images)!=200: raise ValueError('Protocol requires the fixed 200-image validation split')
    for key,value in dict(split='val',method='euler',steps=32,observation_seed=0,latent_seed=0).items():
        if meta.get(key)!=value:raise ValueError('Base validation protocol changed: '+key)
    with (base/'val/per_image.csv').open() as stream:base_rows=list(csv.DictReader(stream))
    if {r['image'] for r in base_rows if float(r['sigma'])==.2}!=set(images):
        raise ValueError('The baseline must include sigma=0.2 for the full validation split')
    plan = dict(version=VERSION, base_run=str(base), source_sha256=meta['source_sha256'],
                manifest_sha256=meta['manifest_sha256'], base_checkpoint_sha256=meta['checkpoint_sha256'],
                validation_images=images, jobs=make_jobs(base, root, config))
    previous_state=None
    reference_folder=base/'val'
    if args.previous_campaign:
        previous=args.previous_campaign.resolve()
        previous_plan=json.loads((previous/'plan.json').read_text())
        previous_state=json.loads((previous/'campaign_status.json').read_text())
        if (previous_state['state']!='completed' or
            any(s['state']!='completed' for s in previous_state['jobs'].values()) or
            set(previous_state['jobs'])!={j['id'] for j in previous_plan['jobs']}):
            raise ValueError('Finish the first campaign before its confirmation')
        for key in ('base_run','source_sha256','manifest_sha256','base_checkpoint_sha256','validation_images'):
            if previous_plan.get(key)!=plan[key]:
                raise ValueError('Previous campaign protocol changed: '+key)
        consumed={'long_10000_noise','train_long_10000','train_seed2446_2000','train_seed2447_2000'}
        for job in previous_plan['jobs']:
            if job['id'] in consumed:
                actual=validate_training(job,previous_plan) if job['kind']=='train' else validate_evaluation(job,previous_plan)
                if actual!=previous_state['jobs'][job['id']]['outputs']:
                    raise ValueError('Previous campaign output changed: '+job['id'])
        jobs=make_confirmation_jobs(previous_plan,root)
        reference=next(j for j in jobs if j['id']=='base_noise')
        reference['reuse_outputs']=previous_state['jobs']['long_10000_noise']['outputs']
        reference_folder=Path(reference['reuse_from'])
        plan.update(protocol='confirmation',previous_campaign=str(previous),
                    previous_plan_sha256=sha256(previous/'plan.json'),
                    previous_status_sha256=sha256(previous/'campaign_status.json'),jobs=jobs)
    archive = root.with_name(root.name+'_results.zip')
    if args.resume:
        if json.loads((root/'plan.json').read_text())!=plan:
            raise ValueError('Saved campaign plan differs; resume the same source/data/base-run/output')
    else:
        if archive.exists(): raise FileExistsError('Result ZIP already exists; choose a new output')
        root.mkdir(parents=True, exist_ok=False)
    lock = (root/'.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('A campaign is already using this output directory')
    if args.resume:
        state = json.loads((root/'campaign_status.json').read_text())
    else:
        write_json(root/'plan.json', plan)
        state = dict(state='running', started_utc=datetime.now(timezone.utc).isoformat(), jobs={})
        if previous_state:state['dependency_packages']=previous_state['dependency_packages']
        (root/'configs').mkdir()
        write_json(root/'configs/base.json',config)
        (root/'baseline_reference').mkdir()
        for name in ['summary.json','per_image.csv']:
            shutil.copy2(reference_folder/name,root/'baseline_reference'/name)
        shutil.copytree(PROJECT/'eq2445', root/'source/eq2445', ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        (root/'source/scripts').mkdir()
        for name in ['run_campaign.py','campaign_report.py']:
            shutil.copy2(PROJECT/'scripts'/name, root/'source/scripts'/name)
    os.environ.setdefault('MPLCONFIGDIR', str(PROJECT/'.cache/matplotlib'))
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    deadline = time.monotonic()+args.max_minutes*60
    def stop(signum, frame): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    state['state']='running'
    write_json(root/'campaign_status.json', state)
    try:
        with (root/'console.log').open('a', buffering=1) as log:
            for index,job in enumerate(plan['jobs']):
                if time.monotonic()>=deadline: raise BudgetReached('Time budget reached')
                saved = state['jobs'].get(job['id'], {})
                if job['kind']!='setup' and saved.get('state')=='completed':
                    try:
                        actual = validate_training(job,plan) if job['kind']=='train' else validate_evaluation(job,plan)
                        if actual!=saved['outputs']: raise ValueError('Completed outputs changed: '+job['id'])
                    except Exception as exc:
                        state['jobs'][job['id']]=dict(state='invalid',error=str(exc))
                        raise
                    print('[%d/%d] Verified, skipping %s' % (index+1,len(plan['jobs']),job['id']), flush=True)
                    continue
                dependencies = ['dependencies','preflight','tests'] if job['kind']!='setup' else []
                dependencies += job.get('depends_on', [])
                if any(state['jobs'].get(name,{}).get('state')!='completed' for name in dependencies):
                    state['jobs'][job['id']]=dict(state='blocked', reason='A required earlier job did not complete')
                    write_json(root/'campaign_status.json', state); continue
                print('[%d/%d] Starting %s' % (index+1,len(plan['jobs']),job['id']), flush=True)
                state['current_job']=job['id']; started=time.monotonic()
                state['jobs'][job['id']]=dict(state='running')
                write_json(root/'campaign_status.json', state)
                try:
                    outputs=execute_job(job,plan,root,log,deadline)
                    if job['id']=='dependencies':
                        packages=json.loads((root/'dependencies.json').read_text())['packages']
                        if state.get('dependency_packages',packages)!=packages:
                            raise ValueError('Project dependency versions changed; do not mix environments in one campaign')
                        state['dependency_packages']=packages
                    state['jobs'][job['id']]=dict(state='completed', seconds=time.monotonic()-started, outputs=outputs)
                except (BudgetReached, KeyboardInterrupt):
                    state['jobs'][job['id']]=dict(state='pending', reason='Interrupted or time budget reached'); raise
                except Exception as exc:
                    state['jobs'][job['id']]=dict(state='failed', error=str(exc))
                    print('Failed %s: %s; independent jobs will continue.'%(job['id'],exc), flush=True)
                write_json(root/'campaign_status.json', state)
            state['state']='completed' if all(j['state']=='completed' for j in state['jobs'].values()) else 'partial_failure'
    except BudgetReached as exc:
        state.update(state='budget_reached',message=str(exc))
    except KeyboardInterrupt:
        state.update(state='interrupted',message='Run again with --resume to continue')
    except Exception as exc:
        state.update(state='failed',message=str(exc))
    finally:
        state['updated_utc']=datetime.now(timezone.utc).isoformat()
        write_json(root/'campaign_status.json', state)
        from .campaign_report import build_report, package_results
        try:
            build_report(root)
            (root/'report_error.txt').unlink(missing_ok=True)
        except Exception as exc:
            (root/'report_error.txt').write_text(str(exc))
        package_results(root, archive)
        print('State: %s. Share this ZIP: %s'%(state['state'],archive),flush=True)
        lock.close()
    return 0 if state['state']=='completed' else 1


if __name__=='__main__':
    sys.exit(main())
