"""Result ZIP for sharing: plan, status, logs, receipts, summaries, CSVs and example PNGs; never photos or weights."""
import json
from pathlib import Path
import zipfile

ALLOWED = ('.json', '.csv', '.jsonl', '.log', '.txt', '.png')
IMAGE_BUDGET = 160*1024**2
SKIPPED = ('source', 'attempts', 'training')        # training logs are copied into jobs/train_<id>/ when complete


def package(root):
    root = Path(root).resolve()
    archive = root.parent/(root.name+'_results.zip')
    temporary = archive.with_suffix('.zip.tmp')
    status = json.loads((root/'status.json').read_text()) if (root/'status.json').exists() else {}
    completed = {name for name, item in status.get('jobs', {}).items() if item.get('state') == 'completed'}
    files, images, omitted = [], 0, []
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        parts = relative.parts
        if not path.is_file() or path.is_symlink() or path.suffix not in ALLOWED or parts[0] in SKIPPED:
            continue
        if parts[0] == 'jobs' and len(parts) > 1 and parts[1] not in completed:
            continue
        if path.suffix == '.png':
            if images+path.stat().st_size > IMAGE_BUDGET:
                omitted.append(relative.as_posix())
                continue
            images += path.stat().st_size
        files.append(path)
    progress = {}
    for marker in sorted((root/'training').glob('*/latest.json')) if (root/'training').exists() else []:
        progress[marker.parent.name] = json.loads(marker.read_text())
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, (root.name/path.relative_to(root)).as_posix())
        z.writestr(root.name+'/bundle_manifest.json', json.dumps(dict(
            files=len(files), completed_jobs=sorted(completed), omitted_images=omitted, training_progress=progress,
            note='Checkpoints and photos stay on KTH; example PNGs are model outputs on validation images.'), indent=2))
    with zipfile.ZipFile(temporary) as z:
        if z.testzip() is not None:
            raise ValueError('Corrupt result archive')
    temporary.replace(archive)
    return str(archive)
