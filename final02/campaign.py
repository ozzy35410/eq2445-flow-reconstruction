"""Sequential, resumable Final02 campaign: final training runs, validation evaluations and interim result ZIPs."""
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
import sys
import time

from scripts.run_campaign import run_command, write_json, preserve_partial, BudgetReached
from eq2445.data import read_manifest
from .protocol import (ROOT, FROZEN, FULL_MANIFEST_SHA256, build_plan, implementation_hash, file_hash, check_frozen,
                       verify_installation, UPDATE_MANIFEST)
from .report import package

CALLS = {'euler': 1, 'rk4': 4}


def training_rows(folder):
    """train.jsonl may repeat steps after a resume; the last record of each step is the one that was kept."""
    rows = {}
    for line in (Path(folder)/'train.jsonl').read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row['step']] = row
    return [rows[s] for s in sorted(rows)]


def latest_step(folder):
    marker = Path(folder)/'latest.json'
    return json.loads(marker.read_text())['step'] if marker.exists() else None


def run_training(job, plan, root, log, deadline):
    model = plan['models'][job['spec']['model']]
    folder, out, cfg = Path(model['folder']), Path(job['output']), model['config']
    config = root/'configs'/(job['id']+'.json')
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError('Training configuration changed')
    write_json(config, cfg)
    if folder.exists() and latest_step(folder) is None:
        preserve_partial(folder, root, job['id']+'_training')
    started = time.monotonic()
    while latest_step(folder) is None or latest_step(folder) < cfg['max_steps']:
        command = [sys.executable, '-u', '-m', 'final02.train', '--config', str(config), '--out', str(folder)]
        if latest_step(folder) is not None:
            command += ['--resume', str(folder/'latest.pt')]
        before = latest_step(folder)
        run_command(command, log, deadline)
        if latest_step(folder) == before:
            raise RuntimeError('Training made no progress')
    if out.exists():
        preserve_partial(out, root, job['id'])
    out.mkdir(parents=True)
    rows = training_rows(folder)
    if [r['step'] for r in rows] != list(range(1, cfg['max_steps']+1)) or any(not math.isfinite(r['loss']) for r in rows):
        raise ValueError('Training log incomplete')
    environments = sorted(folder.glob('environment_step_*.json'))
    environment = json.loads(environments[0].read_text())
    shutil.copy2(folder/'train.jsonl', out/'train.jsonl')
    for path in environments:
        shutil.copy2(path, out/path.name)
    steady = [r['seconds'] for r in rows[min(50, len(rows)//3):]]
    window = max(1, min(500, len(rows)//10))
    write_json(out/'summary.json', dict(
        model=model, updates=len(rows), invocations=len(environments), parameters=environment['parameters'],
        training_images=environment['training_images'], gpu=environment.get('gpu'), bf16=environment.get('bf16'),
        median_seconds_per_update=statistics.median(steady), training_hours=sum(r['seconds'] for r in rows)/3600,
        controller_wall_hours=(time.monotonic()-started)/3600, peak_vram_bytes=max(r['peak_vram_bytes'] for r in rows),
        loss_first=statistics.fmean(r['loss'] for r in rows[:window]),
        loss_last=statistics.fmean(r['loss'] for r in rows[-window:]),
        loss_by_keep={str(k): statistics.fmean(r['loss'] for r in rows[max(0, k-window):k]) for k in cfg['final02']['keep_steps']},
        source_sha256=implementation_hash(), final_test_used=False))


def validate_training(job, plan):
    model = plan['models'][job['spec']['model']]
    folder, out, cfg = Path(model['folder']), Path(job['output']), model['config']
    meta = json.loads((out/'summary.json').read_text())
    if meta['source_sha256'] != implementation_hash() or meta['updates'] != cfg['max_steps'] or meta['model'] != model:
        raise ValueError('Training identity changed')
    result = {'step_%06d.pt' % k: file_hash(folder/('step_%06d.pt' % k)) for k in cfg['final02']['keep_steps']}
    result.update({p.name: file_hash(p) for p in out.iterdir() if p.is_file()})
    return result


def checkpoint(plan, spec):
    return str(Path(plan['models'][spec['model']]['folder'])/('step_%06d.pt' % spec['step']))


def validate_evaluation(job, plan, state):
    out = Path(job['output'])
    meta = json.loads((out/'summary.json').read_text())
    spec = job['spec']
    if (meta.get('final_test_used') is not False or meta['spec'] != spec or meta['split'] != 'val'
            or meta['evaluation_source_sha256'] != implementation_hash() or len(meta['images']) != spec['limit']
            or not set(meta['images']).issubset(plan['validation_images'])):
        raise ValueError('Evaluation identity changed')
    if spec['family'] != 'calibration':
        trained = state['jobs']['train_'+spec['model']]['outputs']
        if meta['checkpoint_sha256'] != trained['step_%06d.pt' % spec['step']] or meta['weights'] != spec['weights']:
            raise ValueError('Evaluated checkpoint differs from the trained one')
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
        if r.get('method'):
            calls = int(r['steps'])*CALLS[r['method']]
            if int(r['nfe_per_output']) != calls or int(r['nfe_total']) != int(r['k'])*calls:
                raise ValueError('Network-call accounting changed')
    if spec['family'] == 'loss' and not meta['field_loss']:
        raise ValueError('Field loss missing')
    return {p.name: file_hash(p) for p in out.iterdir() if p.is_file() and p.suffix in ('.json', '.csv')}


def validate_prepare(job, plan):
    out = Path(job['output'])
    receipt = json.loads((out/'receipt.json').read_text())
    d2k = plan['datasets']['d2k']['manifest']
    manifest = read_manifest(d2k)
    full = read_manifest(plan['datasets']['full']['manifest'])
    counts = {s: sum(r['split'] == s for r in manifest['images']) for s in ('train', 'val', 'test')}
    held = sorted((r['path'], r['split']) for r in manifest['images'] if r['split'] != 'train')
    if (receipt['source_sha256'] != implementation_hash() or receipt['d2k_manifest_sha256'] != file_hash(d2k)
            or counts != dict(train=2000, val=200, test=200) or receipt['final_test_scored'] is not False
            or held != sorted((r['path'], r['split']) for r in full['images'] if r['split'] != 'train')):
        raise ValueError('Prepared data identity changed')
    return dict(d2k_manifest_sha256=receipt['d2k_manifest_sha256'], receipt_sha256=file_hash(out/'receipt.json'),
                nearest_pairs_sha256=file_hash(out/'nearest_pairs.csv'))


def validate_job(job, plan, state):
    if job['kind'] == 'prepare':
        return validate_prepare(job, plan)
    if job['kind'] == 'train':
        return validate_training(job, plan)
    return validate_evaluation(job, plan, state)


def execute(job, plan, state, root, log, deadline):
    if job['kind'] == 'prepare':
        out = Path(job['output'])
        if out.exists():
            preserve_partial(out, root, job['id'])
        run_command([sys.executable, '-u', '-m', 'final02.data', '--root', plan['datasets']['full']['root'],
                     '--full-manifest', plan['datasets']['full']['manifest'], '--original-manifest', plan['original_manifest'],
                     '--d2k', plan['datasets']['d2k']['manifest'], '--out', str(out)], log, deadline)
    elif job['kind'] == 'train':
        run_training(job, plan, root, log, deadline)
    else:
        out = Path(job['output'])
        if out.exists():
            preserve_partial(out, root, job['id'])
        spec = root/'configs'/(job['id']+'_spec.json')
        write_json(spec, job['spec'])
        command = [sys.executable, '-u', '-m', 'final02.evaluate', '--spec', str(spec), '--out', str(out)]
        if job['spec']['family'] != 'calibration':
            command += ['--checkpoint', checkpoint(plan, job['spec'])]
        run_command(command, log, deadline)
    return validate_job(job, plan, state)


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
            if validate_job(job, plan, state) != old['outputs']:
                raise ValueError('Completed output changed: '+job['id'])
            continue
        missing = [n for n in job['depends_on'] if state['jobs'].get(n, {}).get('state') != 'completed']
        if missing:
            state['jobs'][job['id']] = dict(state='blocked', dependencies=missing)
            write_json(root/'status.json', state)
            continue
        state['jobs'][job['id']] = dict(state='running', started_utc=datetime.now(timezone.utc).isoformat())
        write_json(root/'status.json', state)
        print('[%d/%d] %s — %s' % (i, len(plan['jobs']), job['id'], ','.join(job['questions'])), flush=True)
        started = time.monotonic()
        try:
            outputs = execute(job, plan, state, root, log, deadline)
            state['jobs'][job['id']] = dict(state='completed', outputs=outputs, seconds=time.monotonic()-started)
        except (BudgetReached, KeyboardInterrupt):
            state['jobs'][job['id']] = dict(state='pending')
            raise
        except Exception as exc:
            state['jobs'][job['id']] = dict(state='failed', error=str(exc)[-2000:])
            print('Failed:', job['id'], str(exc)[-2000:], flush=True)
        write_json(root/'status.json', state)
        if job['kind'] != 'evaluate' or job['spec']['family'] != 'loss' or time.monotonic()-last > 1200 or i == len(plan['jobs']):
            print('Interim ZIP:', refresh(root), flush=True)
            last = time.monotonic()
    state['state'] = 'completed' if all(state['jobs'].get(j['id'], {}).get('state') == 'completed' for j in plan['jobs']) else 'partial_failure'


def load_previous(previous_root):
    plan = json.loads((previous_root/'plan.json').read_text())
    status = json.loads((previous_root/'status.json').read_text())
    full = Path(plan['datasets']['full']['manifest'])
    if status['state'] != 'completed' or plan['evaluation_source_sha256'] != FROZEN['final01']:
        raise ValueError('Use the completed Final01 run')
    if file_hash(full) != FULL_MANIFEST_SHA256:
        raise ValueError('The full data manifest changed since Final01')
    return plan, status, full


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('runs/final02'))
    p.add_argument('--previous', type=Path, default=ROOT/'runs/final01')
    p.add_argument('--max-minutes', type=float, default=2880.)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if not math.isfinite(a.max_minutes) or a.max_minutes <= 0:
        p.error('Positive time budget required')
    root, oldroot = a.out.resolve(), a.previous.resolve()
    if a.dry_run:
        path = oldroot/'plan.json'
        if not path.exists():
            path = ROOT/'server_files/final01_results/final01/plan.json'
        previous = json.loads(path.read_text())
        print(json.dumps(build_plan(ROOT, root, previous['base_configuration'], previous['datasets']['full']['manifest']), indent=2))
        return 0
    check_frozen()
    installation = verify_installation()
    previous, oldstatus, full = load_previous(oldroot)
    plan = build_plan(ROOT, root, previous['base_configuration'], full)
    manifest = read_manifest(full)
    plan.update(installation=installation, previous_plan_sha256=file_hash(oldroot/'plan.json'),
                previous_status_sha256=file_hash(oldroot/'status.json'), full_manifest_sha256=file_hash(full),
                original_manifest=previous['datasets']['full']['original_manifest'],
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
        for folder in ('eq2445', 'research', 'followup04', 'followup05', 'followup06', 'final01', 'final02', 'scripts', 'tests'):
            shutil.copytree(ROOT/folder, root/'source'/folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copy2(ROOT/UPDATE_MANIFEST, root/'source'/UPDATE_MANIFEST)
        for name in ('FINAL_PLAN.md', 'FINAL_PLAN_EN.md', 'FINAL01_ANALIZ.md', 'FINAL02_PLAN.md'):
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
                                  ('scripts.run_tests', ['--require-runtime', '--require-module', 'test_final02',
                                                         '--output', str(root/'preflight/tests.json')]),
                                  ('scripts.preflight', ['--metrics', '--lpips', '--output', str(root/'preflight/gpu.json')])]:
                run_command([sys.executable, '-u', '-m', module]+extra, log, deadline)
            packages = json.loads((root/'preflight/dependencies.json').read_text())['packages']
            if state.get('dependency_packages', packages) != packages:
                raise ValueError('Dependencies changed')
            state['dependency_packages'] = packages
            gpu = json.loads((root/'preflight/gpu.json').read_text()).get('gpu')
            state.setdefault('gpus', [])
            if gpu not in state['gpus']:
                state['gpus'].append(gpu)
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
