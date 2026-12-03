"""Build the additive Final03 update ZIP (test package): only new files, so nothing already on KTH is overwritten."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from final03.protocol import ROOT, FOLDERS, UPDATE_MANIFEST, implementation_hash, verify_installation, check_frozen

FILES = ['final03/*.py', 'tests/test_final03.py', 'scripts/build_final03_update.py', 'docs/FINAL03_TEST_PROTOCOL.md',
         'docs/FINAL03_PLAN.md']
NOTEBOOK = ('exports/final03_izle.ipynb', 'final03_izle.ipynb')        # convenience launcher, outside the manifest


def sources():
    files = sorted({p for pattern in FILES for p in ROOT.glob(pattern) if p.is_file() and '__pycache__' not in p.parts})
    for path in files:
        if path.is_symlink() or ROOT not in path.resolve().parents:
            raise ValueError('Unexpected source path: '+str(path))
    return files


def build(archive):
    check_frozen()
    archive = Path(archive).resolve()
    if archive.exists():
        raise FileExistsError('Choose a fresh archive path')
    rows = [dict(path=p.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources()]
    manifest = dict(format_version=1, description='Final03: single frozen test-split evaluation of the Final02 models',
                    implementation_sha256=implementation_hash(), files=rows, additive=True)
    (ROOT/UPDATE_MANIFEST).write_text(json.dumps(manifest, indent=2)+'\n')
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for row in rows:
            z.write(ROOT/row['path'], row['path'])
        z.write(ROOT/UPDATE_MANIFEST, UPDATE_MANIFEST)
        z.write(ROOT/NOTEBOOK[0], NOTEBOOK[1])
    # Simulate extraction over an installation that already holds the frozen packages (Final02 included).
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        for folder in FOLDERS:
            if folder != 'final03':
                shutil.copytree(ROOT/folder, temp/folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError('Corrupt archive')
            existing = [n for n in z.namelist() if (ROOT/'FINAL02_UPDATE_MANIFEST.json').exists()
                        and n in {r['path'] for r in json.loads((ROOT/'FINAL02_UPDATE_MANIFEST.json').read_text())['files']}]
            if existing:
                raise ValueError('Would overwrite Final02 files: '+str(existing))
            z.extractall(temp)
        checked = verify_installation(temp)
    return dict(archive=str(archive), bytes=archive.stat().st_size,
                sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), **checked)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(p.parse_args().out), indent=2))


if __name__ == '__main__':
    main()
