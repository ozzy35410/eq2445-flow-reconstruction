"""Index existing photos; no automatic dataset download or split overwriting."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from PIL import Image, ImageOps

from eq2445.data import file_hash, read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=2400)
    parser.add_argument('--seed', type=int, default=2445)
    parser.add_argument('--val-fraction', type=float, default=1/12)
    parser.add_argument('--test-fraction', type=float, default=1/12)
    parser.add_argument('--group-map', type=Path, help='JSON mapping relative path to person/video ID')
    parser.add_argument('--existing-splits', action='store_true', help='Read train/, val/, test/ folders as fixed splits')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Manifest already exists; choose a new output path')
    if args.limit < 3 or not (0 < args.val_fraction < 1 and 0 < args.test_fraction < 1 and args.val_fraction + args.test_fraction < 1):
        raise ValueError('Invalid limit or split fractions')
    root = args.root.resolve()
    group_map = json.loads(args.group_map.read_text()) if args.group_map else None
    files = sorted(p for p in root.rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'} and p.is_file())
    random.Random(args.seed).shuffle(files)
    records, seen = [], set()
    for path in files:
        if root not in path.resolve().parents:
            raise ValueError('Symlink outside dataset root: ' + str(path))
        rel = path.relative_to(root).as_posix()
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert('RGB')
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError('Duplicate decoded image found; remove/resolve before splitting: ' + rel)
        seen.add(digest)
        group = str(group_map[rel]) if group_map is not None else rel
        row = dict(path=rel, group=group, sha256=file_hash(path), pixel_sha256=digest)
        if args.existing_splits:
            row['split'] = Path(rel).parts[0]
            if row['split'] not in ('train', 'val', 'test'):
                raise ValueError('Expected train/, val/, test/ folders: ' + rel)
        records.append(row)
        if len(records) == args.limit:
            break
    if not args.existing_splits:
        groups = sorted({r['group'] for r in records})
        if len(groups) < 3:
            raise ValueError('At least three independent groups required')
        random.Random(args.seed).shuffle(groups)
        n_val = max(1, round(len(groups) * args.val_fraction))
        n_test = max(1, round(len(groups) * args.test_fraction))
        if n_val + n_test >= len(groups):
            raise ValueError('Not enough groups for train split')
        splits = {g: ('val' if i < n_val else 'test' if i < n_val+n_test else 'train') for i, g in enumerate(groups)}
        for row in records:
            row['split'] = splits[row['group']]
    manifest = dict(version=1, seed=args.seed, source_root=str(root), grouped=group_map is not None,
                    existing_splits=args.existing_splits, images=sorted(records, key=lambda r: r['path']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Validate before publishing the final file.
    import tempfile
    with tempfile.TemporaryDirectory() as temp:
        candidate = Path(temp) / 'candidate.json'
        candidate.write_text(json.dumps(manifest, indent=2))
        read_manifest(candidate)
    with args.output.open('x') as stream:
        json.dump(manifest, stream, indent=2)
    print(json.dumps(dict(output=str(args.output), counts=dict(Counter(r['split'] for r in records))), indent=2))


if __name__ == '__main__':
    main()

