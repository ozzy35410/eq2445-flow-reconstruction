"""R12 data subset and a visual audit of the training photos closest to the held-out photos.

d2k: the original 2,000 training identities (now read from the 320-pixel source) with exactly the same 200 val /
200 test rows as the full pool, so CFM losses and metrics stay comparable with the full-data models.
Audit: 16x16 grey thumbnail distance (as in Final01) from every training photo to its nearest held-out photo;
the closest pairs are written side by side for a human check before the test split is ever used.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from eq2445.data import file_hash, read_manifest, load_rgb
from final01.data import thumbnail
from .protocol import implementation_hash, NEAREST_PAIRS, FULL_MANIFEST_SHA256

THRESHOLDS = (.001, .002, .003, .005)


def subset_manifest(full, original):
    rows = {r['path']: r for r in full['images']}
    held = [r for r in full['images'] if r['split'] != 'train']
    train = []
    for row in original['images']:
        if row['split'] != 'train':
            continue
        mapped = rows.get('train/'+row['path'])
        if mapped is None or mapped['split'] != 'train':
            raise ValueError('Original training identity missing from the full pool: '+row['path'])
        train.append(mapped)
    expected_held = {('train/'+r['path'], r['split']) for r in original['images'] if r['split'] != 'train'}
    if {(r['path'], r['split']) for r in held} != expected_held:
        raise ValueError('Held-out identities differ between the full pool and the original split')
    return dict(version=1, source_root=full.get('source_root'), source_variant='imagenette2-320, original 2,000 training identities',
                images=sorted(train+held, key=lambda r: r['path']),
                extension=dict(subset_of_full_manifest=True, training_identities='original 2000'))


def nearest_pairs(root, manifest, count=NEAREST_PAIRS):
    root = Path(root)
    held = [r for r in manifest['images'] if r['split'] != 'train']
    train = [r for r in manifest['images'] if r['split'] == 'train']
    held_thumbs = np.stack([thumbnail(root/r['path']) for r in held])
    best = []
    for index, row in enumerate(train):
        distances = np.mean((held_thumbs-thumbnail(root/row['path']))**2, axis=1)
        j = int(np.argmin(distances))
        best.append((float(distances[j]), row['path'], held[j]['path'], held[j]['split']))
        if (index+1) % 2000 == 0:
            print('Audited', index+1, '/', len(train), flush=True)
    best.sort()
    values = np.array([b[0] for b in best])
    summary = dict(training_images=len(train), held_out_images=len(held),
                   below={str(t): int((values < t).sum()) for t in THRESHOLDS},
                   quantiles={str(q): float(np.quantile(values, q)) for q in (0, .001, .01, .5)})
    return best[:count], summary


def save_pair(path, root, train_path, held_path, size=128):
    left, right = (load_rgb(Path(root)/p, size) for p in (train_path, held_path))
    gap = -np.ones((3, size, 8), dtype=np.float32)
    panel = np.concatenate([left, gap, right], axis=2)
    Image.fromarray(np.rint((panel.transpose(1, 2, 0)+1)*127.5).astype(np.uint8)).save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--full-manifest', type=Path, required=True)
    p.add_argument('--original-manifest', type=Path, required=True)
    p.add_argument('--d2k', type=Path, required=True, help='Output manifest for R12')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if file_hash(a.full_manifest) != FULL_MANIFEST_SHA256:
        raise ValueError('The full manifest differs from the audited Final01 manifest')
    full, original = read_manifest(a.full_manifest), read_manifest(a.original_manifest)
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out/'pairs').mkdir()
    subset = subset_manifest(full, original)
    a.d2k.parent.mkdir(parents=True, exist_ok=True)
    temporary = a.d2k.with_suffix('.tmp')
    temporary.write_text(json.dumps(subset, indent=2)+'\n')
    read_manifest(temporary)
    temporary.replace(a.d2k)
    pairs, summary = nearest_pairs(a.root, full)
    with (a.out/'nearest_pairs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['rank', 'thumbnail_mse', 'train_path', 'held_out_path', 'held_out_split', 'png'])
        for rank, (distance, train_path, held_path, split) in enumerate(pairs, 1):
            name = 'pairs/rank%02d.png' % rank
            save_pair(a.out/name, a.root, train_path, held_path)
            writer.writerow([rank, distance, train_path, held_path, split, name])
    receipt = dict(source_sha256=implementation_hash(), full_manifest_sha256=file_hash(a.full_manifest),
                   d2k_manifest_sha256=file_hash(a.d2k), d2k_counts={s: sum(r['split'] == s for r in subset['images'])
                                                                    for s in ('train', 'val', 'test')},
                   audit=summary, final_test_scored=False,
                   note='Pairs are shown for a human check; nothing is removed automatically at this stage.')
    (a.out/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    main()
