"""Controller: runs every job of the perfect-reconstruction experiment in order and is safe to start again at any time.

    python -m recon01.run --out runs/recon01

A finished job (summary.json written with the same code) is skipped, an interrupted job is moved aside and redone, training
continues from its last checkpoint. A failing job does not stop the others. The result ZIP is refreshed after every job.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import zipfile

from . import core as C
from .jobs import PLAN, DEPENDS

KEEP = {'.csv', '.json', '.jsonl', '.log', '.png', '.npz', '.py', '.txt'}


def finished(root, job):
    path = root/'jobs'/job['id']/'summary.json'
    if not path.exists():
        return False
    s = json.loads(path.read_text())
    return s['source_sha256'] == C.implementation_hash() and s['job'] == json.loads(json.dumps(job))


def package(root):
    archive = root.parent/(root.name+'_results.zip')
    temporary = archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(root.rglob('*')):
            if path.is_file() and not path.is_symlink() and path.suffix in KEEP and 'training' not in path.relative_to(root).parts[:1]:
                z.write(path, (root.name/path.relative_to(root)).as_posix())
        for path in sorted((root/'training').glob('*/*.json*')) if (root/'training').exists() else []:
            z.write(path, (root.name/path.relative_to(root)).as_posix())
        for name in C.SOURCES:
            z.write(Path(__file__).parent/name, root.name+'/source/recon01/'+name)
    temporary.replace(archive)
    return archive


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=C.ROOT/'runs/recon01')
    p.add_argument('--device', default='cuda')
    p.add_argument('--data-root', type=Path, default=C.DATA_ROOT)
    p.add_argument('--manifest', type=Path, default=C.MANIFEST)
    p.add_argument('--only', nargs='*', help='job ids (default: all)')
    p.add_argument('--status', action='store_true')
    a = p.parse_args(argv)
    root = a.out.resolve()
    plan = [j for j in PLAN if not a.only or j['id'] in a.only]
    if a.status:
        status = json.loads((root/'status.json').read_text()) if (root/'status.json').exists() else {}
        done = [j['id'] for j in PLAN if finished(root, j)]
        print('%d/%d done | last state: %s | running: %s' % (len(done), len(PLAN), status.get('state', 'not started'),
                                                             status.get('running', '-')))
        for k, v in status.get('failed', {}).items():
            print('  FAILED', k, v[-300:])
        return 0
    root.mkdir(parents=True, exist_ok=True)
    lock = (root/'.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('Already running.')
        return 1
    status = dict(state='running', failed={}, started_utc=datetime.now(timezone.utc).isoformat())

    def save(**change):
        status.update(change, updated_utc=datetime.now(timezone.utc).isoformat())
        C.write_json(root/'status.json', status)
    save()
    try:
        for i, job in enumerate(plan, 1):
            if finished(root, job):
                print('[%d/%d] %s: already finished' % (i, len(plan), job['id']), flush=True)
                continue
            need = DEPENDS.get(job['id'])
            if need and not finished(root, [j for j in PLAN if j['id'] == need][0]):
                status['failed'][job['id']] = 'job it depends on has not finished: '+need
                save()
                continue
            folder = root/'jobs'/job['id']
            if folder.exists():
                folder.rename(folder.with_name('%s_partial_%s' % (job['id'], time.strftime('%d%m_%H%M%S'))))
            print('[%d/%d] %s started %s' % (i, len(plan), job['id'], time.strftime('%d.%m %H:%M')), flush=True)
            save(running=job['id'])
            tick = time.monotonic()
            with (root/'console.log').open('a') as log:
                log.write('\n=== %s %s\n' % (time.strftime('%d.%m %H:%M'), job['id']))
                log.flush()
                r = subprocess.run([sys.executable, '-u', '-m', 'recon01.jobs', '--id', job['id'], '--out', str(root), '--device', a.device,
                                    '--data-root', str(a.data_root), '--manifest', str(a.manifest)],
                                   stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            if r.returncode == 0 and finished(root, job):
                status['failed'].pop(job['id'], None)
                print('    done, %.1f min' % ((time.monotonic()-tick)/60), flush=True)
            else:
                tail = (root/'console.log').read_text(errors='replace').splitlines()[-6:]
                status['failed'][job['id']] = 'exit %s: %s' % (r.returncode, ' / '.join(tail))
                print('    FAILED:', status['failed'][job['id']], flush=True)
            save(running='-')
            try:
                print('    ZIP:', package(root), flush=True)
            except Exception:
                traceback.print_exc()
        done = all(finished(root, j) for j in plan)
        save(state='completed' if done else 'partial_failure', running='-')
    finally:
        if status['state'] == 'running':
            save(state='stopped', running='-')
        package(root)
        lock.close()
    print('State:', status['state'], '| file to share:', root.parent/(root.name+'_results.zip'))
    return 0 if status['state'] == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())
