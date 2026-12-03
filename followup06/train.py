"""Use the archived optimizer loop with new, source-bound objectives."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from eq2445 import train as legacy
from .protocol import implementation_hash,file_hash
from .runtime import training_pair,load_model


class CachedPairs:
    def __init__(self,cache):
        self.root=Path(cache)
        self.meta=json.loads((self.root/'index.json').read_text())
        for row in self.meta['files']:
            if file_hash(self.root/row['path'])!=row['sha256']: raise ValueError('Teacher cache changed')
    def __len__(self): return len(self.meta['files'])
    def __getitem__(self,index):
        row=self.meta['files'][index]
        return np.load(self.root/row['path'],allow_pickle=False),row['image']


def main():
    p=argparse.ArgumentParser(add_help=False); p.add_argument('--config',type=Path,required=True)
    a,_=p.parse_known_args(); cfg=json.loads(a.config.read_text()); spec=cfg['followup06']
    if any(k in cfg for k in ('research','followup04','followup05')): raise ValueError('Mixed training objective')
    device=torch.device(cfg['device']); direct=None
    if spec.get('source')=='denoiser':
        if file_hash(spec['direct_checkpoint'])!=spec['direct_checkpoint_sha256']: raise ValueError('Frozen denoiser changed')
        direct,state=load_model(spec['direct_checkpoint'],device); direct.requires_grad_(False)
    if spec.get('task')=='reflow':
        cache=CachedPairs(spec['cache_root'])
        if (cache.meta['manifest_sha256']!=file_hash(cfg['manifest']) or
            cache.meta['teacher_checkpoint_sha256']!=spec['teacher_checkpoint_sha256']):
            raise ValueError('Teacher cache provenance changed')
        legacy.ImageDataset=lambda root,manifest,split,size: cache
    legacy.training_pair=lambda clean,low,high: training_pair(clean,low,high,spec,direct)
    legacy.source_fingerprint=implementation_hash
    legacy.main()


if __name__=='__main__': main()
