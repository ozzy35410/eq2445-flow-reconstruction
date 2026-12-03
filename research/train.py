"""Reuse the verified optimizer/resume loop with an explicit research objective.

Only this child process substitutes the path sampler and source fingerprint;
the archived eq2445 source and legacy training commands remain unchanged.
"""
import argparse
import json
from pathlib import Path
from eq2445 import train as legacy
from .protocol import research_hash, validate_research
from .runtime import training_pair


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config', type=Path, required=True)
    args, _ = parser.parse_known_args()
    spec = json.loads(args.config.read_text())['research']
    validate_research(spec)
    legacy.training_pair = lambda clean, low, high: training_pair(clean, low, high, spec)
    legacy.source_fingerprint = research_hash
    legacy.main()


if __name__=='__main__':
    main()
