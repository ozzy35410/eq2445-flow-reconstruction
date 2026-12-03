"""Train the non-degenerate observed + 0.1 z source, reusing the checkpoint loop."""
import argparse
import json
from pathlib import Path
from eq2445 import train as legacy
from .protocol import implementation_hash
from .runtime import jitter_pair


def main():
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--config',type=Path,required=True)
    args,_=parser.parse_known_args();config=json.loads(args.config.read_text())
    if config.get('followup04')!={'source_jitter':.1} or config.get('research')!={'mode':'conditional_observed','zero_probability':0.}:
        raise ValueError('This trainer requires the declared observed + 0.1 z objective')
    legacy.training_pair=jitter_pair;legacy.source_fingerprint=implementation_hash
    legacy.main()


if __name__=='__main__':main()
