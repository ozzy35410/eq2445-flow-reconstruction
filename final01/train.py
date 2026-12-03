"""Archived optimizer loop with Final01 objectives, ScalableUNet and an in-memory image cache.

The cache stores the uint8 pixels that eq2445.data.load_rgb produces after crop/resize, so every float tensor
is bit-identical to reading the JPEG again; only decoding time is removed from the training loop.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from eq2445 import train as legacy
from eq2445.data import ImageDataset, load_rgb
from .model import ScalableUNet
from .protocol import implementation_hash
from .runtime import training_pair, check_objective


class CachedDataset:
    def __init__(self, root, manifest, split, size):
        started = time.monotonic()
        self.base = ImageDataset(root, manifest, split, size)
        self.records = self.base.records
        self.pixels = np.empty((len(self.records), 3, size, size), dtype=np.uint8)
        for index, row in enumerate(self.records):
            array = load_rgb(self.base.root/row['path'], size)
            pixels = np.rint((array+1)*127.5).astype(np.uint8)
            if not np.array_equal(pixels.astype(np.float32)/127.5-1.0, array):
                raise AssertionError('Cached pixels would change the training tensor: '+row['path'])
            self.pixels[index] = pixels
        print(json.dumps(dict(cached_images=len(self.records), cache_seconds=time.monotonic()-started,
                              cache_bytes=int(self.pixels.nbytes))), flush=True)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.pixels[index].astype(np.float32)/127.5-1.0, self.records[index]['path']


def configure(cfg):
    spec = cfg['final01']
    check_objective(spec['objective'])
    if set(spec) != {'objective', 'levels', 'zero_probability', 'cache'}:
        raise ValueError('Unexpected Final01 training keys')
    if any(k in cfg for k in ('research', 'followup04', 'followup05', 'followup06')):
        raise ValueError('Mixed training objective')
    legacy.training_pair = lambda clean, low, high: training_pair(clean, low, high, spec)
    legacy.ConditionalUNet = lambda channels: ScalableUNet(channels, spec['levels'])
    legacy.source_fingerprint = implementation_hash
    if spec['cache']:
        legacy.ImageDataset = CachedDataset


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--config', type=Path, required=True)
    a, _ = p.parse_known_args()
    configure(json.loads(a.config.read_text()))
    legacy.main()


if __name__ == '__main__':
    main()
