"""Generate tiny SYNTHETIC fixtures. These are not research photographs."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--count', type=int, default=48)
    args = parser.parse_args()
    if args.count < 3:
        raise ValueError('Need at least three fixtures')
    args.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.RandomState(2445)
    grid = np.linspace(0, 1, 64)
    xx, yy = np.meshgrid(grid, grid)
    for index in range(args.count):
        phase = rng.uniform(0, 2*np.pi, size=3)
        frequency = rng.uniform(1, 5, size=3)
        array = np.stack([.5+.45*np.sin(2*np.pi*frequency[k]*(xx+yy/2)+phase[k]) for k in range(3)], axis=-1)
        Image.fromarray(np.rint(array*255).astype(np.uint8)).save(args.out / ('synthetic_%04d.png' % index))
    (args.out / 'README.txt').write_text('SYNTHETIC TEST FIXTURES ONLY. Not ImageNet, not natural photos, not research results.\n')
    print('Created %d synthetic fixtures in %s' % (args.count, args.out))


if __name__ == '__main__':
    main()

