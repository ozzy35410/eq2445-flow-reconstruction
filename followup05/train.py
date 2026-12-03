"""Reuse the checkpoint loop for direct restoration or fresh latent FM."""
import argparse
import json
from pathlib import Path
from eq2445 import train as legacy
from eq2445.data import read_manifest
from .protocol import implementation_hash
from .runtime import direct_pair


def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--config',type=Path,required=True)
    a,_=p.parse_known_args();cfg=json.loads(a.config.read_text());spec=cfg['followup05']
    if 'research' in cfg or 'followup04' in cfg or spec['task'] not in ('direct','latent_flow'):raise ValueError('Incompatible training objective')
    if spec['dataset'] not in ('original','expanded','source320'):raise ValueError('Unknown dataset binding')
    manifest=read_manifest(cfg['manifest'])
    if sum(r['split']=='train' for r in manifest['images'])!=spec['training_samples']:raise ValueError('Training sample count changed')
    if spec['task']=='direct':legacy.training_pair=direct_pair
    legacy.source_fingerprint=implementation_hash
    legacy.main()


if __name__=='__main__':main()
