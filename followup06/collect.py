"""Collect completed evidence without interrupting a running GPU child."""
import argparse
import fcntl
import json
from pathlib import Path
from .campaign import refresh


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('runs/followup06'))
    p.add_argument('--request-stop',action='store_true'); p.add_argument('--status',action='store_true'); a=p.parse_args()
    root=a.root.resolve(); state=json.loads((root/'status.json').read_text()); plan=json.loads((root/'plan.json').read_text())
    counts={name:sum(j['state']==name for j in state['jobs'].values()) for name in ('completed','running','failed','blocked','pending')}
    print(json.dumps(dict(state=state['state'],planned=len(plan['jobs']),**counts),indent=2))
    if a.request_stop:
        (root/'STOP_AFTER_JOB').touch(); print('Stop requested. The current job will finish before the campaign stops.')
    if not a.status:
        print('Share this ZIP:',refresh(root))


if __name__=='__main__': main()
