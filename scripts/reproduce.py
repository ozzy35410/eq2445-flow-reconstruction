"""Rebuild the final results from a fresh clone: data, training, evaluation and a comparison with our numbers.

    python -m scripts.reproduce data                      download Imagenette (about 340 MB) and check every image
    python -m scripts.reproduce list                      all jobs, in order
    python -m scripts.reproduce run test_m3_s2445         one job (its training runs first if needed)
    python -m scripts.reproduce run core                  the main table: 3 methods x 3 seeds
    python -m scripts.reproduce run all                   every Final02 and Final03 job
    python -m scripts.reproduce recon                     the round-trip and quantisation experiments
    python -m scripts.reproduce compare                   your metrics next to the published ones

Add --smoke to `run` for a six-update check of the whole chain. Finished jobs are skipped, and an interrupted training
continues from its last checkpoint, so every command can simply be started again.

The campaign controllers (final01/02/03.campaign) also need the run folders of the earlier campaigns. This script
does not: it installs the recorded data split, builds the Final02 plan from it, and calls the same training and
evaluation modules with the same settings.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import urllib.request

from eq2445.data import file_hash, read_manifest
from final01.data import copy_members, ensure_archive
from final02 import protocol as P2
from final03 import protocol as P3

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/imagenette2-320-full'
ARCHIVE = ROOT/'data/imagenette2-320.tgz'
OUT = ROOT/'runs/reproduce'
PUBLISHED = ROOT/'report/numbers/all_scores.csv'
MANIFESTS = {'full': P2.FULL_MANIFEST_SHA256,
             'd2k': '61501a8b05b232e81b1601a4a2a2a745f2d345df09af3d34acbf69d94c731feb'}
BASE = dict(learning_rate=2e-4, sigma_min=.05, sigma_max=.4, device='cuda', bf16=True)
UNCONDITIONAL64 = ('https://github.com/ozzy35410/eq2445-flow-reconstruction/releases/download/final-results/'
                   'unconditional64_s2445_10k.pt', '28be9266344f9530115ba1e286dc05d542542cefd0be2c25fae06c53b5523ebe')
METRICS = ('psnr', 'lpips', 'dists')
HEADLINE = ('direct', 'e1_mean1', 'e2_mean8', 'e32_mean1')


def install_manifests(out):
    """Unpack the recorded splits unchanged; the final campaigns identify them by these hashes."""
    paths = {}
    for name, digest in MANIFESTS.items():
        path = Path(out)/'datasets'/name/'manifest.json'
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(gzip.decompress((ROOT/'manifests'/('imagenette_%s.json.gz' % name)).read_bytes()))
        if file_hash(path) != digest:
            raise ValueError('Data manifest changed: %s' % path)
        paths[name] = path
    return paths


def build(out, device='cuda', smoke=False):
    """The Final02 plan plus the Final03 test jobs, with paths on this machine."""
    out = Path(out)
    plan = P2.build_plan(ROOT, out, dict(BASE, device=device), out/'datasets/full/manifest.json', smoke)
    jobs = {j['id']: dict(j) for j in plan['jobs'] if j['kind'] != 'prepare'}
    if device == 'cpu':
        for model in plan['models'].values():
            model['config']['bf16'] = False
    step, limit = (6, 8) if smoke else (P3.STEP, P3.LIMIT)
    for mid in P3.CORE+P3.SUPPLEMENTARY:
        jobs['test_'+mid] = dict(id='test_'+mid, kind='test', depends_on=['train_'+mid], output=str(out/'jobs'/('test_'+mid)),
                                 spec=dict(model=mid, step=step, weights=P3.WEIGHTS, family='standard', limit=limit,
                                           examples=plan['models'][mid]['seed'] == 2445))
    for job in jobs.values():
        job['depends_on'] = [d for d in job['depends_on'] if d in jobs]
    return plan, jobs


def select(jobs, names):
    chosen = []

    def add(name):
        if name not in jobs:
            raise SystemExit('Unknown job %r. See: python -m scripts.reproduce list' % name)
        for needed in jobs[name]['depends_on']:
            add(needed)
        if name not in chosen:
            chosen.append(name)
    for name in names:
        if name == 'all':
            group = list(jobs)
        elif name == 'core':
            group = [kind % mid for mid in P3.CORE for kind in ('train_%s', 'eval_%s_ema', 'test_%s')]
        else:
            group = [name]
        for item in group:
            add(item)
    return chosen


def call(module, *arguments):
    command = [sys.executable, '-u', '-m', module]+[str(a) for a in arguments]
    print('$ '+' '.join(command[2:]), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def set_aside(folder):
    """Keep an interrupted output under another name."""
    if folder.exists():
        folder.rename(folder.with_name('%s_partial_%s' % (folder.name, time.strftime('%Y%m%d_%H%M%S'))))


def train(model):
    folder, config = Path(model['folder']), model['config']

    def step():
        marker = folder/'latest.json'
        return json.loads(marker.read_text())['step'] if marker.exists() else None
    path = folder.parent.parent/'configs'/(model['id']+'.json')
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('%s belongs to a run with other settings; choose another --out' % path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2))
    if step() is None:
        set_aside(folder)
    while step() is None or step() < config['max_steps']:
        before = step()
        call('final02.train', '--config', path, '--out', folder,
             *([] if before is None else ['--resume', folder/'latest.pt']))
        if step() == before:
            raise RuntimeError('Training made no progress')


def run(names, out, device, smoke, psnr_only=False):
    install_manifests(out)
    plan, jobs = build(out, device, smoke)
    chosen = select(jobs, names)
    for index, name in enumerate(chosen, 1):
        job, folder = jobs[name], Path(jobs[name]['output'])
        print('[%d/%d] %s' % (index, len(chosen), name), flush=True)
        if job['kind'] == 'train':
            train(plan['models'][job['spec']['model']])
            continue
        if (folder/'summary.json').exists():
            print('    already finished', flush=True)
            continue
        set_aside(folder)
        spec = Path(out)/'configs'/(name+'_spec.json')
        spec.parent.mkdir(parents=True, exist_ok=True)
        spec.write_text(json.dumps(job['spec'], indent=2))
        arguments = ['--spec', spec, '--out', folder, '--device', device]+(['--psnr-only'] if psnr_only else [])
        if job['spec']['family'] != 'calibration':
            model = plan['models'][job['spec']['model']]
            arguments += ['--checkpoint', Path(model['folder'])/('step_%06d.pt' % job['spec']['step'])]
        call('final03.evaluate' if job['kind'] == 'test' else 'final02.evaluate', *arguments)


def prepare_data(out):
    paths = install_manifests(out)
    print('Archive:', ensure_archive(ARCHIVE)['origin'], flush=True)
    print('Images:', copy_members(ARCHIVE, DATA), flush=True)
    rows = read_manifest(paths['full'])['images']
    wrong = [r['path'] for r in rows if not (DATA/r['path']).is_file() or file_hash(DATA/r['path']) != r['sha256']]
    if wrong:
        raise ValueError('%d images differ from the recorded split, e.g. %s' % (len(wrong), wrong[0]))
    counts = {s: sum(r['split'] == s for r in rows) for s in ('train', 'val', 'test')}
    print('All %d images match the recorded split: %s' % (len(rows), counts), flush=True)


def recon(out, device, only=None):
    """recon01 with the models trained here, instead of the hashes of the cluster checkpoints."""
    from recon01 import core as C, jobs as J
    from recon01.run import finished
    asset = ROOT/'recon01/assets/unconditional64_s2445_10k.pt'
    if not asset.exists():
        asset.parent.mkdir(parents=True, exist_ok=True)
        part = asset.with_suffix('.part')
        urllib.request.urlretrieve(UNCONDITIONAL64[0], part)
        part.replace(asset)
    if file_hash(asset) != UNCONDITIONAL64[1]:
        raise ValueError('Unexpected checkpoint: %s' % asset)
    manifest = install_manifests(out)['full']
    root = Path(out)/'recon01'
    C.TRAINING = Path(out)/'training'
    unknown = set(only or [])-{j['id'] for j in J.PLAN}
    if unknown:
        raise SystemExit('Unknown recon01 job: '+', '.join(sorted(unknown)))
    for job in J.PLAN:
        if only and job['id'] not in only:
            continue
        if finished(root, job):
            print(job['id'], 'already finished', flush=True)
            continue
        name = job.get('model')
        if name in C.CHECKPOINTS:
            folder, size, _ = C.CHECKPOINTS[name]
            path = C.TRAINING/folder/'step_030000.pt'
            if not path.exists():
                raise SystemExit('%s needs a trained model first: python -m scripts.reproduce run train_%s' % (job['id'], folder))
            C.CHECKPOINTS[name] = (folder, size, file_hash(path))
        set_aside(root/'jobs'/job['id'])
        print('recon01:', job['id'], flush=True)
        J.main(['--id', job['id'], '--out', str(root), '--device', device, '--data-root', str(DATA), '--manifest', str(manifest)])


def compare(out):
    """Per-image means of the finished val/test jobs next to the published value for the same seed."""
    with PUBLISHED.open(newline='') as stream:
        published = {(r['split'], r['method'], r['size'], r['seed'], r['variant'], float(r['sigma'])): r
                     for r in csv.DictReader(stream)}
    models = {m['id']: m for m in P2.model_list()}
    rows, skipped = [], []
    for folder in sorted((Path(out)/'jobs').glob('*')):
        if not (folder/'summary.json').exists() or not folder.name.startswith(('eval_', 'test_')):
            continue
        meta = json.loads((folder/'summary.json').read_text())
        model = models[meta['spec']['model']]
        if meta['spec']['limit'] != P3.LIMIT or meta['weights'] != 'ema' or meta['spec']['step'] != P3.STEP:
            skipped.append(folder.name)
            continue
        groups = {}
        with (folder/'per_image.csv').open(newline='') as stream:
            for r in csv.DictReader(stream):
                groups.setdefault((r['variant'], float(r['sigma'])), []).append(r)
        for (variant, sigma), part in sorted(groups.items()):
            old = published.get((meta['split'], model['method'], str(model['image_size']), str(model['seed']), variant, sigma))
            if old is None:
                continue
            row = dict(split=meta['split'], model=model['id'], variant=variant, sigma=sigma)
            for metric in METRICS:
                if part[0].get(metric):
                    row[metric] = statistics.fmean(float(r[metric]) for r in part)
                    row['published_'+metric] = float(old[metric])
            rows.append(row)
    if skipped:
        print('Not comparable (smoke run, raw weights or fewer images):', ', '.join(skipped))
    if not rows:
        print('Nothing to compare yet. Run for example: python -m scripts.reproduce run test_m3_s2445')
        return rows
    fields = ['split', 'model', 'variant', 'sigma']+[p+m for m in METRICS for p in ('', 'published_')]
    path = Path(out)/'compare.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print('sigma = 0.2, yours / published')
    print('%-5s %-16s %-10s %17s %17s %17s' % ('split', 'model', 'variant', 'PSNR', 'LPIPS', 'DISTS'))
    for r in rows:
        if r['sigma'] == .2 and r['variant'] in HEADLINE:
            cells = ['%.*f / %.*f' % (d, r[m], d, r['published_'+m]) if m in r else '-' for m, d in zip(METRICS, (2, 4, 4))]
            print('%-5s %-16s %-10s %17s %17s %17s' % ((r['split'], r['model'], r['variant'])+tuple(cells)))
    print('All noise levels and step counts:', path)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('data', 'list', 'run', 'recon', 'compare'))
    p.add_argument('names', nargs='*', help='job names, "core" or "all" (run); recon01 job ids (recon)')
    p.add_argument('--out', type=Path, help='default: runs/reproduce, or runs/reproduce_smoke with --smoke')
    p.add_argument('--device', default='cuda')
    p.add_argument('--smoke', action='store_true', help='6 updates and 8 images, to check the chain')
    p.add_argument('--psnr-only', action='store_true', help='skip LPIPS and DISTS')
    a = p.parse_intermixed_args(argv)
    out = (a.out or (OUT.with_name('reproduce_smoke') if a.smoke else OUT)).resolve()
    if a.command == 'data':
        prepare_data(out)
    elif a.command == 'list':
        for job in build(out)[1].values():
            print('%-36s %s' % (job['id'], ' '.join(job['depends_on'])))
    elif a.command == 'run':
        if not a.names:
            p.error('name a job, "core" or "all"')
        run(a.names, out, a.device, a.smoke, a.psnr_only)
    elif a.command == 'recon':
        recon(out, a.device, a.names)
    else:
        compare(out)


if __name__ == '__main__':
    main()
