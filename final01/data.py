"""Full Imagenette2-320 training pool; the original 200 val / 200 test identities stay held out.

The original 2,400 photos were sampled from the official *train* folder and split 2000/200/200. Here every
other photo of the official train and val folders becomes training data, except exact pixel duplicates and
near-duplicates (16x16 grey thumbnails) of any held-out photo. Held-out files are checked byte-for-byte
against the audited Followup05 320-pixel manifest. Tar members are copied one by one; extraction methods are
never used.
"""
import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import urllib.request

import numpy as np
from PIL import Image, ImageOps

from eq2445.data import file_hash, read_manifest
from followup05.data import fingerprint
from followup05.protocol import DATA_URL, SOURCE_PAGE
from .protocol import implementation_hash, NEAR_DUPLICATE_MSE

SUFFIXES = {'.jpg', '.jpeg', '.png'}


def copy_members(archive, destination):
    """Copy regular image members of imagenette2-320/{train,val}/<class>/<file>; never overwrite."""
    destination = Path(destination).resolve()
    copied = existing = 0
    seen = set()
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            parts = PurePosixPath(member.name).parts
            if '..' in parts or PurePosixPath(member.name).is_absolute():
                raise ValueError('Unsafe dataset member')
            if len(parts) != 4 or parts[0] != 'imagenette2-320' or parts[1] not in ('train', 'val'):
                continue
            if PurePosixPath(parts[3]).suffix.lower() not in SUFFIXES:
                continue
            if not member.isfile() or member.issym() or member.islnk():
                raise ValueError('Unexpected non-regular image member: '+member.name)
            if member.size > 64*1024**2:
                raise ValueError('Unexpected image member size')
            relative = PurePosixPath(*parts[1:]).as_posix()
            if relative in seen:
                raise ValueError('Duplicated archive member: '+relative)
            seen.add(relative)
            target = destination/relative
            if destination not in target.resolve().parents:
                raise ValueError('Destination escapes its root')
            with tar.extractfile(member) as source:
                payload = source.read()
            if target.exists():
                if target.is_symlink() or target.read_bytes() != payload:
                    raise ValueError('Existing image differs from the archive: '+relative)
                existing += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as output:
                output.write(payload)
            copied += 1
    return dict(members=len(seen), copied=copied, already_present=existing)


def ensure_archive(path):
    path = Path(path)
    if path.exists():
        return dict(origin='existing_archive')
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix('.part')
    print('Downloading the official Imagenette 320-pixel archive...', flush=True)
    with urllib.request.urlopen(DATA_URL, timeout=30) as response, part.open('wb') as output:
        shutil.copyfileobj(response, output, length=1024**2)
    with tarfile.open(part, 'r:gz') as tar:
        for _ in tar:
            pass
    part.replace(path)
    return dict(origin='official_download', url=DATA_URL)


def thumbnail(path):
    with Image.open(path) as image:
        grey = ImageOps.fit(ImageOps.exif_transpose(image).convert('L'), (16, 16), method=Image.BICUBIC)
    return np.asarray(grey, dtype=np.float32).reshape(-1)/255.


def build(root, original_path, source320_path, threshold=NEAR_DUPLICATE_MSE, held_counts=(200, 200)):
    root = Path(root).resolve()
    original = read_manifest(original_path)
    source320 = {r['path']: r for r in read_manifest(source320_path)['images']}
    held = [r for r in original['images'] if r['split'] in ('val', 'test')]
    if Counter(r['split'] for r in held) != Counter(val=held_counts[0], test=held_counts[1]):
        raise ValueError('Expected the original held-out identities')
    records, pixels = [], set()
    held_thumbs = []
    for row in held:
        relative = 'train/'+row['path']
        if row['path'] not in source320 or file_hash(root/relative) != source320[row['path']]['sha256']:
            raise ValueError('Held-out identity differs from the audited 320-pixel source: '+row['path'])
        hashes, size = fingerprint(root, relative)
        if min(size) < 256:
            raise ValueError('Held-out photo too small: '+relative)
        records.append(dict(path=relative, group=relative, split=row['split'], **hashes))
        pixels.add(hashes['pixel_sha256'])
        held_thumbs.append(thumbnail(root/relative))
    held_thumbs = np.stack(held_thumbs)
    held_paths = {r['path'] for r in records}
    candidates = sorted(p.relative_to(root).as_posix() for p in root.rglob('*')
                        if p.is_file() and p.suffix.lower() in SUFFIXES)
    duplicates, near, small, nearest = [], [], [], []
    for index, relative in enumerate(candidates):
        if relative in held_paths:
            continue
        hashes, size = fingerprint(root, relative)
        if hashes['pixel_sha256'] in pixels:
            duplicates.append(relative)
            continue
        if min(size) < 256:
            small.append(relative)
            continue
        distance = float(np.mean((held_thumbs-thumbnail(root/relative))**2, axis=1).min())
        nearest.append(distance)
        if distance < threshold:
            near.append(dict(path=relative, thumbnail_mse=distance))
            continue
        records.append(dict(path=relative, group=relative, split='train', **hashes))
        pixels.add(hashes['pixel_sha256'])
        if (index+1) % 1000 == 0:
            print('Indexed', index+1, '/', len(candidates), flush=True)
    manifest = dict(version=1, source_root=str(root), source_variant='imagenette2-320 train+val (full pool)',
                    images=sorted(records, key=lambda r: r['path']),
                    extension=dict(held_out_from='original 2000/200/200 manifest', near_duplicate_threshold=threshold))
    classes = Counter(PurePosixPath(r['path']).parts[1] for r in records if r['split'] == 'train')
    details = dict(training_images=sum(r['split'] == 'train' for r in records),
                   training_from_official_train=sum(r['split'] == 'train' and r['path'].startswith('train/') for r in records),
                   training_from_official_val=sum(r['split'] == 'train' and r['path'].startswith('val/') for r in records),
                   train_class_counts=dict(sorted(classes.items())), excluded_pixel_duplicates=duplicates,
                   excluded_near_duplicates=near, excluded_small=small,
                   nearest_thumbnail_mse_quantiles={q: float(np.quantile(nearest, q)) for q in (0, .001, .01, .5)} if nearest else {},
                   held_out_verified_against_followup05=True)
    return manifest, details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--original-manifest', type=Path, required=True)
    p.add_argument('--source320-manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    download = ensure_archive(a.archive)
    copied = copy_members(a.archive, a.root)
    manifest, details = build(a.root, a.original_manifest, a.source320_manifest)
    temporary = a.out/'manifest.tmp'
    temporary.write_text(json.dumps(manifest, indent=2)+'\n')
    read_manifest(temporary)
    temporary.replace(a.out/'manifest.json')
    receipt = dict(source_sha256=implementation_hash(), manifest_sha256=file_hash(a.out/'manifest.json'),
                   original_manifest_sha256=file_hash(a.original_manifest), archive_sha256=file_hash(a.archive),
                   split_counts=dict(Counter(r['split'] for r in manifest['images'])), copy=copied, download=download,
                   source_page=SOURCE_PAGE, final_test_scored=False, **details)
    (a.out/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps({k: v for k, v in receipt.items() if not k.startswith('excluded')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
