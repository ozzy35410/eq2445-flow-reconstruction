"""Export only project source/config/docs into a new directory for GitHub."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


PROJECT = Path(__file__).resolve().parents[1]
PATTERNS = [
    '.gitignore', 'README.md', 'requirements.txt', 'YOL_HARITASI.md', 'THIRD_PARTY.md',
    'eq2445/*.py', 'research/*.py', 'followup04/*.py', 'followup05/*.py', 'followup06/*.py', 'scripts/*.py', 'scripts/*.sh', 'tests/*.py', 'configs/*.json',
    'docs/*.md', 'reports/*.md', '.github/workflows/*.yml',
    'papers/README.md', 'docs/research_assets/*.png', 'docs/research_assets/*.pdf', 'docs/research_assets/*.json',
]


def source_files(root):
    root = Path(root).resolve()
    files = sorted({p for pattern in PATTERNS for p in root.glob(pattern)
                    if p.is_file() and not p.name.endswith('.local.json')})
    for path in files:
        if path.is_symlink() or root not in path.resolve().parents:
            raise ValueError('Unexpected source symlink: ' + str(path))
    return files


def verify(root):
    root = Path(root).resolve()
    manifest = json.loads((root/'EXPORT_MANIFEST.json').read_text())
    expected = {row['path'] for row in manifest['files']}
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*')
              if p.is_file() and '.git' not in p.relative_to(root).parts and p.name != 'EXPORT_MANIFEST.json'}
    if actual != expected:
        raise ValueError('Export has extra or missing files; rebuild a clean export before publishing')
    for row in manifest['files']:
        relative = Path(row['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid export path')
        path = root/relative
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('Export file changed: ' + row['path'])
    return len(expected)


def export(root, destination):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    files = source_files(root)
    if not files:
        raise ValueError('No source files')
    destination.mkdir(parents=True, exist_ok=False)
    inventory = []
    for path in files:
        relative = path.relative_to(root)
        output = destination/relative
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, output)
        inventory.append(dict(path=relative.as_posix(), sha256=hashlib.sha256(output.read_bytes()).hexdigest()))
    (destination/'EXPORT_MANIFEST.json').write_text(json.dumps(dict(
        format_version=1, suggested_repository='eq2445-flow-reconstruction',
        suggested_visibility='private', files=inventory,
    ), indent=2))
    verify(destination)
    return len(inventory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--out', type=Path)
    group.add_argument('--verify', type=Path)
    args = parser.parse_args()
    if args.verify:
        print('Verified %d source files' % verify(args.verify))
    else:
        print('Exported %d source files to %s' % (export(PROJECT, args.out), args.out))


if __name__ == '__main__':
    main()
