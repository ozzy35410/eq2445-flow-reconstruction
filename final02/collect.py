"""Show progress, request a stop after the current job, or rebuild the result ZIP while work continues."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .campaign import refresh


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('runs/final02'))
    p.add_argument('--status', action='store_true')
    p.add_argument('--request-stop', action='store_true')
    a = p.parse_args()
    root = a.root.resolve()
    status = json.loads((root/'status.json').read_text())
    plan = json.loads((root/'plan.json').read_text())
    if a.status:
        states = Counter(status['jobs'].get(j['id'], {}).get('state', 'pending') for j in plan['jobs'])
        print('Campaign:', status.get('state'), dict(states))
        for job in plan['jobs']:
            item = status['jobs'].get(job['id'], {})
            if item.get('state') in ('running', 'failed'):
                print(' ', item['state'], job['id'], item.get('error', '')[:300])
                marker = Path(plan['models'].get(job['spec'].get('model'), {}).get('folder', '/nonexistent'))/'latest.json'
                if job['kind'] == 'train' and marker.exists():
                    progress = json.loads(marker.read_text())
                    print('    saved step %d / %d' % (progress['step'], progress['max_steps']))
        return
    if a.request_stop:
        (root/'STOP_AFTER_JOB').write_text('stop requested\n')
        print('Stop requested; the controller stops after the current job.')
    print('Result ZIP:', refresh(root))


if __name__ == '__main__':
    main()
