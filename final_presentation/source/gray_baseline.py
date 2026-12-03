"""MSE of replacing each validation image by its own mean gray value (baseline for the round-trip slides).

Needs the local Imagenette-320 copy (the same files as the KTH campaign; hashes are checked by recon01.core.images).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from recon01 import core as C  # noqa: E402

root = Path(sys.argv[1])
images = C.images('val', 128, 100, root, ROOT/'server_files/final01_results/final01/datasets/full/manifest.json')
x = np.stack([a.numpy() for a, _ in images]).astype(float)
v = ((x-x.mean((1, 2, 3), keepdims=True))**2).mean((1, 2, 3))
json.dump(dict(images=len(images), mean=float(v.mean()), median=float(np.median(v)),
               note='MSE in [-1, 1] units; validation images, same first 100 as Recon01'),
          open(Path(__file__).resolve().parent/'gray_baseline.json', 'w'), indent=1)
