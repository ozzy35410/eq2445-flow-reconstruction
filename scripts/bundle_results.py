"""Package a run's diagnostics and examples without model weights or raw data."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def selected_files(run):
    patterns = [
        'run_status.json', 'config.json', 'preflight.json', 'dependencies.json', 'packages.txt',
        'console.log', 'git_commit.txt', 'resume.json', 'train/config.json', 'train/manifest.json',
        'train/train.jsonl', 'train/environment_step_*.json',
        'val/summary.json', 'val/per_image.csv', 'val/paired_differences.json',
        'val/quality_vs_noise.png', 'val/examples/*.png', 'source/eq2445/*.py',
        'reference_val/summary.json', 'reference_val/per_image.csv',
        'reference_val/paired_differences.json', 'reference_val/quality_vs_noise.png',
    ]
    files = sorted({path for pattern in patterns for path in run.glob(pattern) if path.is_file()})
    for path in files:
        if path.is_symlink() or run not in path.resolve().parents:
            raise ValueError('Refusing file outside the run: ' + str(path))
    return files


def bundle(run, output, max_mb=100):
    run, output = Path(run).resolve(), Path(output).resolve()
    if not run.is_dir() or max_mb <= 0:
        raise ValueError('Expected run directory and positive size limit')
    files = selected_files(run)
    if not files:
        raise ValueError('No recognized run outputs found')
    if output in files:
        raise ValueError('Output archive cannot replace a run file')
    if sum(path.stat().st_size for path in files) > max_mb * 1024**2:
        raise ValueError('Bundle exceeds size budget; choose fewer saved examples or raise --max-mb')
    output.parent.mkdir(parents=True, exist_ok=True)
    inventory = []
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            relative = path.relative_to(run).as_posix()
            payload = path.read_bytes()
            archive.writestr(relative, payload)
            inventory.append(dict(path=relative, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
        archive.writestr('bundle_manifest.json', json.dumps(dict(
            files=inventory, note='Contains diagnostics, source and selected example images; no checkpoints or raw dataset.'
        ), indent=2))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-mb', type=int, default=100)
    args = parser.parse_args()
    print(bundle(args.run, args.out, args.max_mb))


if __name__ == '__main__':
    main()
