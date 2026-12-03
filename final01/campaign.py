"""Sequential, resumable Final01 campaign with validated outputs and interim result ZIPs."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time

from scripts.run_campaign import run_command, write_json, preserve_partial, BudgetReached
from eq2445.data import read_manifest
from .protocol import (ROOT, FROZEN, build_plan, implementation_hash, file_hash, check_frozen,
                       verify_installation, UPDATE_MANIFEST)
from .report import package


def recorded_hashes(previous, status, models):
    """Checkpoint hashes recorded by the completed Followup05 run (references or training outputs)."""
    expected = {}
    for name, item in models.items():
        old = item['previous_model_id']
        digest = previous.get('references', {}).get(old, {}).get('checkpoint_sha256')
        if digest is None:
            jobs = [j for j in previous['jobs'] if j['kind'] == 'train' and j.get('model') == old]
            if len(jobs) == 1:
                digest = status['jobs'].get(jobs[0]['id'], {}).get('outputs', {}).get('checkpoint_sha256')
        if not digest:
            raise ValueError('No recorded checkpoint hash for '+old)
        expected[name] = digest
    return expected


def identities(models):
    code = """import json,sys,torch
paths=json.loads(sys.argv[1]); out={}
for name,path in paths.items():
 s=torch.load(path,map_location='cpu',weights_only=True)
 out[name]=dict(step=s['step'],seed=s['config']['seed'],image_size=s['config']['image_size'])
print(json.dumps(out))
"""
    result = subprocess.run([sys.executable, '-c', code, json.dumps({k: v['checkpoint'] for k, v in models.items()})],
                            capture_output=True, text=True, timeout=900)
    if result.returncode:
        raise RuntimeError(result.stderr[-3000:])
    found = json.loads(result.stdout)
    for name, item in models.items():
        s = found[name]
        if s['step'] != item['optimizer_updates'] or s['seed'] != item['seed'] or s['image_size'] != 64:
            raise ValueError('Archived checkpoint identity changed: '+name)
    return {name: file_hash(item['checkpoint']) for name, item in models.items()}


def validate_job(job, plan, root):
    out = Path(job['output'])
    if job['kind'] == 'prepare':
        receipt = json.loads((out/'receipt.json').read_text())
        manifest = read_manifest(out/'manifest.json')
        counts = {s: sum(r['split'] == s for r in manifest['images']) for s in ('train', 'val', 'test')}
        if (receipt['source_sha256'] != implementation_hash() or receipt['manifest_sha256'] != file_hash(out/'manifest.json')
                or counts['val'] != 200 or counts['test'] != 200 or counts['train'] < 9000 or receipt['final_test_scored'] is not False):
            raise ValueError('Prepared dataset identity changed')
        original = read_manifest(plan['datasets']['full']['original_manifest'])
        held = {('train/'+r['path'], r['split']) for r in original['images'] if r['split'] in ('val', 'test')}
        if {(r['path'], r['split']) for r in manifest['images'] if r['split'] != 'train'} != held:
            raise ValueError('Held-out identities changed')
        return dict(manifest_sha256=receipt['manifest_sha256'], receipt_sha256=file_hash(out/'receipt.json'), **counts)
    meta = json.loads((out/'summary.json').read_text())
    if meta.get('final_test_used') is not False:
        raise ValueError('Test scope changed')
    if job['kind'] == 'pilot':
        if meta['source_sha256'] != implementation_hash() or meta['updates'] != job['spec']['config']['max_steps']:
            raise ValueError('Pilot identity changed')
        return {p.name: file_hash(p) for p in out.iterdir() if p.is_file()}
    model = plan['models'][job['spec']['model']]
    if (meta['spec'] != job['spec'] or meta['checkpoint_sha256'] != plan['references'][model['id']]
            or meta['evaluation_source_sha256'] != implementation_hash() or meta['split'] != 'val'
            or len(meta['images']) != job['spec']['limit'] or not set(meta['images']).issubset(plan['validation_images'])):
        raise ValueError('Evaluation identity changed')
    with (out/'per_image.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    keys = [(r['image'], r['sigma'], r['variant']) for r in rows]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError('Duplicated or empty measurement rows')
    grids = {}
    for r in rows:
        grids.setdefault(r['image'], set()).add((r['sigma'], r['variant']))
    if set(grids) != set(meta['images']) or len({frozenset(g) for g in grids.values()}) != 1:
        raise ValueError('Incomplete per-image condition grid')
    for r in rows:
        mse = float(r['mse'])
        expected = math.inf if mse == 0 else -10*math.log10(mse)
        if (math.isfinite(expected) and abs(float(r['psnr'])-expected) > 1e-8) or math.isnan(float(r['psnr'])):
            raise ValueError('PSNR/MSE disagreement')
        if r.get('identity_residual') and abs(float(r['identity_residual'])) > 1e-9:
            raise ValueError('Error decomposition failed')
        if r.get('nfe_per_output') and r.get('method'):
            calls = int(r['steps'])*{'euler': 1, 'rk4': 4}[r['method']]
            if int(r['nfe_per_output']) != calls or int(r['nfe_total']) != int(r['k'])*calls:
                raise ValueError('Network-call accounting changed')
    if job['spec']['family'] == 'loss' and not meta['field_loss']:
        raise ValueError('Field loss missing')
    return {p.name: file_hash(p) for p in out.iterdir() if p.is_file() and p.suffix in ('.json', '.csv')}


def run_pilot(job, root, log, deadline):
    spec = job['spec']
    folder, out = Path(spec['folder']), Path(job['output'])
    if folder.exists():
        preserve_partial(folder, root, job['id']+'_training')
    if out.exists():
        preserve_partial(out, root, job['id'])
    config = root/'configs'/(job['id']+'.json')
    write_json(config, spec['config'])
    started = time.monotonic()
    run_command([sys.executable, '-u', '-m', 'final01.train', '--config', str(config), '--out', str(folder)], log, deadline)
    wall = time.monotonic()-started
    rows = [json.loads(line) for line in (folder/'train.jsonl').read_text().splitlines() if line.strip()]
    if len(rows) != spec['config']['max_steps'] or any(not math.isfinite(r['loss']) for r in rows):
        raise ValueError('Pilot did not finish all updates')
    environment = json.loads((folder/'environment_step_000000.json').read_text())
    steady = [r['seconds'] for r in rows[min(50, len(rows)//3):]]
    out.mkdir(parents=True)
    shutil.copy2(folder/'train.jsonl', out/'train.jsonl')
    shutil.copy2(folder/'environment_step_000000.json', out/'environment.json')
    seconds = statistics.median(steady)
    write_json(out/'summary.json', dict(
        pilot=job['id'], architecture={k: spec['config'][k] for k in ('image_size', 'base_channels', 'batch_size', 'accumulation')},
        levels=spec['config']['final01']['levels'], parameters=environment['parameters'], updates=len(rows),
        median_seconds_per_update=seconds, mean_seconds_per_update=statistics.fmean(steady),
        peak_vram_bytes=max(r['peak_vram_bytes'] for r in rows), wall_seconds=wall,
        first_loss=statistics.fmean(r['loss'] for r in rows[:20]), last_loss=statistics.fmean(r['loss'] for r in rows[-20:]),
        projected_hours={str(n): n*seconds/3600 for n in (10000, 20000, 30000)},
        source_sha256=implementation_hash(), gpu=environment.get('gpu'), bf16=environment.get('bf16'),
        final_test_used=False, note='Speed/memory/loss pilot only; not a quality result.'))
    for path in folder.glob('*.pt'):
        path.unlink()


def execute(job, plan, root, log, deadline):
    if job['kind'] == 'prepare':
        d = plan['datasets']['full']
        out = Path(job['output'])
        if out.exists():
            preserve_partial(out, root, job['id'])
        run_command([sys.executable, '-u', '-m', 'final01.data', '--root', d['root'], '--archive', d['archive'],
                     '--original-manifest', d['original_manifest'], '--source320-manifest', d['source320_manifest'],
                     '--out', str(out)], log, deadline)
        Path(d['manifest']).parent.mkdir(parents=True, exist_ok=True)
        if Path(d['manifest']).resolve() != (out/'manifest.json').resolve():
            shutil.copy2(out/'manifest.json', d['manifest'])
    elif job['kind'] == 'pilot':
        run_pilot(job, root, log, deadline)
    else:
        out = Path(job['output'])
        if out.exists():
            preserve_partial(out, root, job['id'])
        spec = root/'configs'/(job['id']+'_spec.json')
        write_json(spec, job['spec'])
        run_command([sys.executable, '-u', '-m', 'final01.evaluate', '--checkpoint', plan['models'][job['spec']['model']]['checkpoint'],
                     '--spec', str(spec), '--out', str(out)], log, deadline)
    return validate_job(job, plan, root)


def refresh(root):
    lock = (root/'.bundle.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        return package(root)
    finally:
        lock.close()


def run_jobs(plan, state, root, log, deadline):
    last = time.monotonic()
    for i, job in enumerate(plan['jobs'], 1):
        if (root/'STOP_AFTER_JOB').exists():
            state['state'] = 'stopped_by_user'
            return
        if time.monotonic() >= deadline:
            raise BudgetReached('Invocation time limit')
        old = state['jobs'].get(job['id'], {})
        if old.get('state') == 'completed':
            if validate_job(job, plan, root) != old['outputs']:
                raise ValueError('Completed output changed: '+job['id'])
            continue
        missing = [n for n in job['depends_on'] if state['jobs'].get(n, {}).get('state') != 'completed']
        if missing:
            state['jobs'][job['id']] = dict(state='blocked', dependencies=missing)
            write_json(root/'status.json', state)
            continue
        state['jobs'][job['id']] = dict(state='running')
        write_json(root/'status.json', state)
        print('[%d/%d] %s — %s' % (i, len(plan['jobs']), job['id'], ','.join(job['questions'])), flush=True)
        started = time.monotonic()
        try:
            outputs = execute(job, plan, root, log, deadline)
            state['jobs'][job['id']] = dict(state='completed', outputs=outputs, seconds=time.monotonic()-started)
        except (BudgetReached, KeyboardInterrupt):
            state['jobs'][job['id']] = dict(state='pending')
            raise
        except Exception as exc:
            state['jobs'][job['id']] = dict(state='failed', error=str(exc)[-2000:])
            print('Failed:', job['id'], str(exc)[-2000:], flush=True)
        write_json(root/'status.json', state)
        if time.monotonic()-last > 1200 or job['kind'] in ('prepare', 'pilot') or i == len(plan['jobs']):
            print('Interim ZIP:', refresh(root), flush=True)
            last = time.monotonic()
    state['state'] = 'completed' if all(state['jobs'].get(j['id'], {}).get('state') == 'completed' for j in plan['jobs']) else 'partial_failure'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('runs/final01'))
    p.add_argument('--previous', type=Path, default=ROOT/'runs/followup05')
    p.add_argument('--max-minutes', type=float, default=1440.)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if not math.isfinite(a.max_minutes) or a.max_minutes <= 0:
        p.error('Positive time budget required')
    root, oldroot = a.out.resolve(), a.previous.resolve()
    if a.dry_run:
        path = oldroot/'plan.json'
        if not path.exists():
            path = ROOT/'artifacts/followup05_review/received_metadata/plan.json'
        previous = json.loads(path.read_text())
        print(json.dumps(build_plan(ROOT, root, previous['base_configuration'], previous), indent=2))
        return 0
    check_frozen()
    installation = verify_installation()
    previous = json.loads((oldroot/'plan.json').read_text())
    oldstatus = json.loads((oldroot/'status.json').read_text())
    if oldstatus['state'] != 'completed' or previous['evaluation_source_sha256'] != FROZEN['followup05']:
        raise ValueError('Use the completed Followup05 run and its checkpoints')
    base = previous['base_configuration']
    manifest = read_manifest(base['manifest'])
    if {s: sum(r['split'] == s for r in manifest['images']) for s in ('train', 'val', 'test')} != dict(train=2000, val=200, test=200):
        raise ValueError('Original split counts changed')
    plan = build_plan(ROOT, root, base, previous)
    refs = identities(plan['models'])
    expected = recorded_hashes(previous, oldstatus, plan['models'])
    if any(refs[name] != digest for name, digest in expected.items()):
        raise ValueError('Archived weights differ from the audited Followup05 run')
    plan.update(references=refs, installation=installation, previous_plan_sha256=file_hash(oldroot/'plan.json'),
                previous_status_sha256=file_hash(oldroot/'status.json'), original_manifest_sha256=file_hash(base['manifest']),
                validation_images=[r['path'] for r in manifest['images'] if r['split'] == 'val'])
    if a.resume:
        if json.loads((root/'plan.json').read_text()) != plan:
            raise ValueError('Resume requires unchanged inputs, source and configuration')
        state = json.loads((root/'status.json').read_text())
        (root/'STOP_AFTER_JOB').unlink(missing_ok=True)
    else:
        root.mkdir(parents=True, exist_ok=False)
        (root/'configs').mkdir()
        (root/'preflight').mkdir()
        write_json(root/'plan.json', plan)
        state = dict(state='running', jobs={}, started_utc=datetime.now(timezone.utc).isoformat())
        for folder in ('eq2445', 'research', 'followup04', 'followup05', 'followup06', 'final01', 'scripts', 'tests'):
            shutil.copytree(ROOT/folder, root/'source'/folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copy2(ROOT/UPDATE_MANIFEST, root/'source'/UPDATE_MANIFEST)
        for name in ('FINAL_PLAN.md', 'FINAL_PLAN_EN.md', 'FINAL01_PLAN.md'):
            shutil.copy2(ROOT/'docs'/name, root/'source'/name)
    lock = (root/'.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
    deadline = time.monotonic()+60*a.max_minutes
    state['state'] = 'running'
    write_json(root/'status.json', state)

    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        with (root/'console.log').open('a', buffering=1) as log:
            for module, extra in [('scripts.check_dependencies', ['--output', str(root/'preflight/dependencies.json')]),
                                  ('scripts.run_tests', ['--require-runtime', '--require-module', 'test_final01',
                                                         '--output', str(root/'preflight/tests.json')]),
                                  ('scripts.preflight', ['--metrics', '--lpips', '--output', str(root/'preflight/gpu.json')])]:
                run_command([sys.executable, '-u', '-m', module]+extra, log, deadline)
            packages = json.loads((root/'preflight/dependencies.json').read_text())['packages']
            if state.get('dependency_packages', packages) != packages:
                raise ValueError('Dependencies changed')
            state['dependency_packages'] = packages
            run_jobs(plan, state, root, log, deadline)
    except BudgetReached:
        state['state'] = 'budget_reached'
    except KeyboardInterrupt:
        state['state'] = 'interrupted'
    except Exception as exc:
        state.update(state='failed', error=str(exc)[-2000:])
    finally:
        state['updated_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(root/'status.json', state)
        archive = refresh(root)
        print('State:', state['state'], 'Share:', archive, flush=True)
        lock.close()
    return 0 if state['state'] == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())
