"""Immutable split manifest and deterministic RGB preprocessing."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path):
    manifest = json.loads(Path(path).read_text())
    if manifest.get('version') != 1:
        raise ValueError('Unsupported manifest version')
    seen_paths, seen_pixels, groups = set(), set(), {}
    counts = dict(train=0, val=0, test=0)
    for row in manifest['images']:
        rel = Path(row['path'])
        split = row['split']
        if rel.is_absolute() or '..' in rel.parts or split not in counts:
            raise ValueError('Invalid path or split in manifest')
        if row['path'] in seen_paths or row['pixel_sha256'] in seen_pixels:
            raise ValueError('Duplicate path or decoded image content')
        if groups.get(row['group'], split) != split:
            raise ValueError('Group leakage across splits')
        seen_paths.add(row['path'])
        seen_pixels.add(row['pixel_sha256'])
        groups[row['group']] = split
        counts[split] += 1
    if not all(counts.values()):
        raise ValueError('All three splits must be nonempty')
    return manifest


def load_rgb(path, size):
    if size < 16 or size % 4:
        raise ValueError('Image size must be >=16 and divisible by four')
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert('RGB')
        # Center crop to square, then bicubic resize; identical in every split.
        image = ImageOps.fit(rgb, (size, size), method=Image.BICUBIC)
        array = np.asarray(image, dtype=np.float32).copy() / 127.5 - 1.0
    return np.transpose(array, (2, 0, 1))


class ImageDataset:
    def __init__(self, root, manifest_path, split, size, limit=None):
        self.root = Path(root).resolve()
        self.size = size
        manifest = read_manifest(manifest_path)
        self.records = [r for r in manifest['images'] if r['split'] == split]
        if limit is not None:
            if limit < 1:
                raise ValueError('limit must be positive')
            self.records = self.records[:limit]
        if not self.records:
            raise ValueError('Empty dataset split')
        # Fail before training if data changed since manifest creation.
        for row in self.records:
            path = (self.root / row['path']).resolve()
            if self.root not in path.parents or file_hash(path) != row['sha256']:
                raise ValueError('Image outside root or changed: ' + row['path'])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        return load_rgb(self.root / row['path'], self.size), row['path']

