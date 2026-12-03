"""Single, resumable Final03 run: the frozen test-split evaluation of the Final02 models and its result ZIP.

Fresh start (once):  python -m final03.campaign --out runs/final03
Resume after a stop:  python -m final03.campaign --out runs/final03 --resume
A second fresh start is refused once the test split has been opened (marker file next to the output folder).
"""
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
import sys
import time

from scripts.run_campaign import run_command, write_json, preserve_partial, BudgetReached
from eq2445.data import read_manifest
from research.evaluate import balanced_records
from final02.report import package
from . import protocol as P

CALLS = {'euler': 1, 'rk4': 4}
MODELS = P.CORE+P.SUPPLEMENTARY
LIMIT = P.LIMIT


def load_final02(root):
    plan = json.loads((root/'plan.json').read_text())
    status = json.loads((root/'status.json').read_text())
    if status['state'] != 'completed' or plan['evaluation_source_sha256'] != P.FROZEN['final02']:
        raise ValueError('Use the completed Final02 run')
    full = Path(plan['datasets']['full']['manifest'])
    if P.file_hash(full) != P.FULL_MANIFEST_SHA256:
        raise ValueError('The full data manifest changed since Final02')
    return plan, status, full


def test_images(full, limit):
    """Paths only (no pixels): the evaluation order used by the Final02 evaluation code."""
    rows = [r for r in read_manifest(full)['images'] if r['split'] == 'test']
    return [r['path'] for r in balanced_records(rows, limit)]


def checks():
    return dict(frozen=P.check_frozen(), installation=P.verify_installation())


def differences(stored, built, where='', found=None, limit=20):
    found = [] if found is None else found
    if len(found) >= limit:
        return found
    if type(stored) is not type(built):
        found.append('%s: %s != %s' % (where or '/', type(stored).__name__, type(built).__name__))
    elif isinstance(stored, dict):
        for key in sorted(set(stored) | set(built)):
            if key not in stored or key not in built:
                found.append('%s/%s: only in %s' % (where, key, 'plan.json' if key in stored else 'new plan'))
            else:
                differences(stored[key], built[key], '%s/%s' % (where, key), found, limit)
    elif isinstance(stored, list) and len(stored) != len(built):
        found.append('%s: length %d != %d' % (where, len(stored), len(built)))
    elif isinstance(stored, list):
        for i, (a, b) in enumerate(zip(stored, built)):
            differences(a, b, '%s[%d]' % (where, i), found, limit)
    elif stored != built:
        found.append('%s: %r != %r' % (where, str(stored)[:100], str(built)[:100]))
    return found


def validate(job, plan):
    out, model = Path(job['output']), plan['models'][job['model']]
    meta = json.loads((out/'summary.json').read_text())
    if (meta.get('split') != 'test' or meta.get('final_test_used') is not True or meta['spec'] != job['spec']
            or meta['evaluation_source_sha256'] != P.FROZEN['final02'] or meta['test_package_sha256'] != P.implementation_hash()
            or meta['protocol_document_sha256'] != plan['protocol_document_sha256'] or meta['images'] != plan['test_images']
            or meta['checkpoint_sha256'] != model['checkpoint_sha256'] or meta['weights'] != P.WEIGHTS
            or meta['optimizer_updates'] != P.STEP):
        raise ValueError('Test evaluation identity changed: '+job['id'])
    with (out/'per_image.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    keys = [(r['image'], r['sigma'], r['variant']) for r in rows]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError('Duplicated or empty measurement rows')
    grids = {}
    for r in rows:
        grids.setdefault(r['image'], set()).add((r['sigma'], r['variant']))
    if set(grids) != set(plan['test_images']) or len({frozenset(g) for g in grids.values()}) != 1:
        raise ValueError('Incomplete per-image condition grid')
    for r in rows:
        mse = float(r['mse'])
        expected = math.inf if mse == 0 else -10*math.log10(mse)
        if (math.isfinite(expected) and abs(float(r['psnr'])-expected) > 1e-8) or math.isnan(float(r['psnr'])):
            raise ValueError('PSNR/MSE disagreement')
        if r.get('method'):
            calls = int(r['steps'])*CALLS[r['method']]
            if int(r['nfe_per_output']) != calls or int(r['nfe_total']) != int(r['k'])*calls:
                raise ValueError('Network-call accounting changed')
    return {p.name: P.file_hash(p) for p in out.iterdir() if p.is_file() and p.suffix in ('.json', '.csv')}


def execute(job, plan, root, log, deadline):
    out, model = Path(job['output']), plan['models'][job['model']]
    if P.file_hash(model['checkpoint']) != model['checkpoint_sha256']:
        raise ValueError('Checkpoint differs from the Final02 record: '+model['checkpoint'])
    if out.exists():
        preserve_partial(out, root, job['id'])
    spec = root/'configs'/(job['id']+'_spec.json')
    write_json(spec, job['spec'])
    run_command([sys.executable, '-u', '-m', 'final03.evaluate', '--spec', str(spec), '--out', str(out),
                 '--checkpoint', model['checkpoint']], log, deadline)
    return validate(job, plan)


def refresh(root):
    lock = (root/'.bundle.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        return package(root)
    finally:
        lock.close()


def run_jobs(plan, state, root, log, deadline):
    for i, job in enumerate(plan['jobs'], 1):
        if (root/'STOP_AFTER_JOB').exists():
            state['state'] = 'stopped_by_user'
            return
        if time.monotonic() >= deadline:
            raise BudgetReached('Invocation time limit')
        old = state['jobs'].get(job['id'], {})
        if old.get('state') == 'completed':
            if validate(job, plan) != old['outputs']:
                raise ValueError('Completed output changed: '+job['id'])
            continue
        state['jobs'][job['id']] = dict(state='running', started_utc=datetime.now(timezone.utc).isoformat())
        write_json(root/'status.json', state)
        print('[%d/%d] %s' % (i, len(plan['jobs']), job['id']), flush=True)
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
        print('Interim ZIP:', refresh(root), flush=True)
    done = all(state['jobs'].get(j['id'], {}).get('state') == 'completed' for j in plan['jobs'])
    state['state'] = 'completed' if done else 'partial_failure'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path('runs/final03'))
    p.add_argument('--final02', type=Path, default=P.ROOT/'runs/final02')
    p.add_argument('--max-minutes', type=float, default=720.)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    if not math.isfinite(a.max_minutes) or a.max_minutes <= 0:
        p.error('Positive time budget required')
    root = a.out.resolve()
    marker = root.parent/P.MARKER
    final02_plan, final02_status, full = load_final02(a.final02.resolve())
    plan = P.build_plan(root, final02_plan, final02_status, MODELS, LIMIT)
    if a.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    installation = checks()
    plan.update(installation=installation, final02_plan_sha256=P.file_hash(a.final02.resolve()/'plan.json'),
                final02_status_sha256=P.file_hash(a.final02.resolve()/'status.json'), full_manifest_sha256=P.file_hash(full),
                test_images=test_images(full, LIMIT), protocol_document_sha256=P.file_hash(P.ROOT/P.PROTOCOL_DOCUMENT))
    plan = json.loads(json.dumps(plan, allow_nan=False))
    for model in plan['models'].values():
        if P.file_hash(model['checkpoint']) != model['checkpoint_sha256']:
            raise ValueError('Checkpoint differs from the Final02 record: '+model['checkpoint'])
    if a.resume:
        stored = json.loads((root/'plan.json').read_text())
        if stored != plan:
            for line in differences(stored, plan):
                print('  plan differs at', line, file=sys.stderr)
            raise ValueError('Resume requires unchanged inputs, source and configuration')
        state = json.loads((root/'status.json').read_text())
        (root/'STOP_AFTER_JOB').unlink(missing_ok=True)
    else:
        if marker.exists():
            raise ValueError('The test split was already opened (%s). Resume with --resume; a second fresh run is not '
                             'allowed.' % marker)
        root.mkdir(parents=True, exist_ok=False)
        (root/'configs').mkdir()
        (root/'preflight').mkdir()
        write_json(root/'plan.json', plan)                 # plan first: a stop right after the marker can still resume
        state = dict(state='running', jobs={}, started_utc=datetime.now(timezone.utc).isoformat())
        write_json(root/'status.json', state)
        write_json(marker, dict(started_utc=state['started_utc'], out=str(root)))
        for folder in P.FOLDERS+('scripts', 'tests'):
            shutil.copytree(P.ROOT/folder, root/'source'/folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copy2(P.ROOT/P.PROTOCOL_DOCUMENT, root/'source'/Path(P.PROTOCOL_DOCUMENT).name)
    lock = (root/'.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('MPLCONFIGDIR', str(P.ROOT/'.cache/matplotlib'))
    deadline = time.monotonic()+60*a.max_minutes
    state['state'] = 'running'
    write_json(root/'status.json', state)

    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        with (root/'console.log').open('a', buffering=1) as log:
            for module, extra in [('scripts.check_dependencies', ['--output', str(root/'preflight/dependencies.json')]),
                                  ('scripts.run_tests', ['--require-runtime', '--require-module', 'test_final03',
                                                         '--output', str(root/'preflight/tests.json')]),
                                  ('scripts.preflight', ['--metrics', '--lpips', '--output', str(root/'preflight/gpu.json')])]:
                run_command([sys.executable, '-u', '-m', module]+extra, log, deadline)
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
