"""Run the Final02 controller with a working --resume.

final02.campaign --resume compares plan.json with a freshly built plan. The stored copy has been through JSON, so the
tuples in the evaluation grids came back as lists and the comparison always failed (found 19 Nov 2026 on the first
resume). This launcher passes the freshly built plan through the same JSON round trip and then runs the unchanged
controller. Nothing under final02/ changes, so source hashes, checkpoints and completed jobs stay valid.

Usage (same arguments as final02.campaign):
    .venv/bin/python -u -m scripts.final02_resume --out runs/final02 --max-minutes 2880 --resume
"""
import argparse
import json
from pathlib import Path
import sys

from final02 import campaign

ORIGINAL_BUILD_PLAN = campaign.build_plan
BUILT = []


def json_build_plan(*args, **kwargs):
    """The plan exactly as it reads back from plan.json (tuples become lists)."""
    plan = json.loads(json.dumps(ORIGINAL_BUILD_PLAN(*args, **kwargs), allow_nan=False))
    BUILT.append(plan)
    return plan


def differences(stored, built, path='', limit=20):
    found = []

    def walk(a, b, where):
        if len(found) >= limit:
            return
        if type(a) is not type(b):
            found.append('%s: %s != %s' % (where or '/', type(a).__name__, type(b).__name__))
        elif isinstance(a, dict):
            for key in sorted(set(a) | set(b)):
                if key not in a or key not in b:
                    found.append('%s/%s: only in %s' % (where, key, 'plan.json' if key in a else 'new plan'))
                else:
                    walk(a[key], b[key], '%s/%s' % (where, key))
        elif isinstance(a, list):
            if len(a) != len(b):
                found.append('%s: length %d != %d' % (where, len(a), len(b)))
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, '%s[%d]' % (where, i))
        elif a != b:
            found.append('%s: %r != %r' % (where, str(a)[:100], str(b)[:100]))

    walk(stored, built, path)
    return found


def main():
    campaign.build_plan = json_build_plan
    try:
        return campaign.main()
    except ValueError as exc:
        if str(exc).startswith('Resume requires') and BUILT:
            parser = argparse.ArgumentParser(add_help=False)
            parser.add_argument('--out', type=Path, default=Path('runs/final02'))
            out = parser.parse_known_args()[0].out.resolve()
            stored = json.loads((out/'plan.json').read_text())
            print('plan.json differs from the rebuilt plan at:', file=sys.stderr)
            for line in differences(stored, BUILT[-1]):
                print('  '+line, file=sys.stderr)
        raise


if __name__ == '__main__':
    sys.exit(main())
