"""Show progress (including whether the controller process is really alive), request a stop, or rebuild the ZIP."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .campaign import refresh


def alive():
    for d in Path('/proc').iterdir():
        try:
            if d.name.isdigit() and 'final03.campaign' in (d/'cmdline').read_bytes().decode(errors='replace').split('\0'):
                return True
        except OSError:
            pass
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('runs/final03'))
    p.add_argument('--status', action='store_true')
    p.add_argument('--request-stop', action='store_true')
    a = p.parse_args()
    root = a.root.resolve()
    status = json.loads((root/'status.json').read_text())
    plan = json.loads((root/'plan.json').read_text())
    if a.status:
        states = Counter(status['jobs'].get(j['id'], {}).get('state', 'pending') for j in plan['jobs'])
        print('Campaign:', status.get('state'), dict(states), '| process:', 'alive' if alive() else 'NOT RUNNING')
        for job in plan['jobs']:
            item = status['jobs'].get(job['id'], {})
            if item.get('state') in ('running', 'failed'):
                print(' ', item['state'], job['id'], item.get('error', '')[:300])
        return
    if a.request_stop:
        (root/'STOP_AFTER_JOB').write_text('stop requested\n')
        print('Stop requested; the controller stops after the current job.')
    print('Result ZIP:', refresh(root))


if __name__ == '__main__':
    main()
