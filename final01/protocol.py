"""Framework-free plan for Final01: data, speed pilots, Euler deep dive, noise-free ceilings and field error.

See docs/FINAL_PLAN.md (sections 3, 5, 7, 8) and docs/FINAL01_PLAN.md.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = {
    'core': '37c9a2e009b99f9f50a7291858d99fca2369f1e2b5ee68f9449d2bb27ba396c1',
    'research': '5f25d78e64af014a57419d2dcf9d5ee5204a0fa77277c983a757b064587f7e13',
    'followup04': '90bdad950f9dd8e0a7832c03222773f3b83995b934eb14137f4101a5becb7c0c',
    'followup05': 'd65b12162129637b70d69513d46a1744e22fda111303f0b24a040f1201a4d182',
    'followup06': '9734022784fd9bccab5e88affcc36a0a9350a075d240e7a9a8fa73f265201066',
}
FOLDERS = ('eq2445', 'research', 'followup04', 'followup05', 'followup06', 'final01')
UPDATE_MANIFEST = 'FINAL01_UPDATE_MANIFEST.json'

# Euler deep dive (E1-E7) and noise-free ceiling (D0) on the archived 64-pixel models.
SIGMAS = (0., .05, .2, .4)
N_GRID = (1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128)
DRAWS = 8
K_VALUES = (1, 2, 4, 8)
REFERENCE = dict(method='rk4', steps=64)          # 256 network calls per output
REFERENCE_SIGMAS = (0., .2)
GRIDS = ('early', 'late')                          # t_k=(k/N)^2 and 1-(1-k/N)^2
GRID_STEPS = (2, 4, 8)
GRID_SIGMAS = (0., .2)
GRID_K = (1, 4)
ZERO_START_STEPS = (1, 2, 4, 8, 32)
# Field error (D3): CFM loss on fixed validation samples; t=0 plus 32 stratified times.
LOSS_SIGMAS = (.05, .2, .4)
LOSS_TIMES = 32
LIGHT_SIGMAS = (0., .2)
LIGHT_STEPS = (1, 2, 8, 32)
LIGHT_DRAWS = 4
# Speed pilots for the final resolution (G1). All: Method 1, clean mixture, BF16, effective batch 32.
PILOT_UPDATES = 300
PILOTS = {
    'p128_b64_l3': dict(image_size=128, base_channels=64, levels=3, batch_size=8, accumulation=4),
    'p128_b64_l2': dict(image_size=128, base_channels=64, levels=2, batch_size=8, accumulation=4),
    'p128_b32_l2': dict(image_size=128, base_channels=32, levels=2, batch_size=8, accumulation=4),
    'p256_b64_l4': dict(image_size=256, base_channels=64, levels=4, batch_size=4, accumulation=8),
    'p256_b64_l3': dict(image_size=256, base_channels=64, levels=3, batch_size=4, accumulation=8),
}
ZERO_PROBABILITY = .1
NEAR_DUPLICATE_MSE = 1e-3                          # 16x16 grey thumbnails, [0,1] scale
QUESTIONS = {
    'G1': 'Training speed, memory and loss at 128/256 px for candidate U-Nets (budget decision)',
    'DATA': 'Full Imagenette2-320 training pool with the original 200 val / 200 test identities held out',
    'D0': 'Noise-free ceiling of every method (y=x, sigma=0) and its dependence on clean-mixture training',
    'D3': 'Velocity-field error from fixed-sample CFM loss differences, overall and per time; link to quality',
    'E1': 'Full Euler step grid with mean/spread decomposition of the single-output error',
    'E2': 'Solver error versus field-induced error against a high-accuracy reference solution',
    'E3': 'K-averaging law (1+1/K) and the best (N, K) at matched network calls',
    'E4': 'Does the spread between outputs indicate where the error is?',
    'E5': 'Step-count effect across noise levels including sigma=0',
    'E6': 'Non-uniform time grids at matched calls',
    'E7': 'Deterministic start z=0 as a diagnostic',
}
DEEP_LABELS = ('baseline', 'zero_mixture', 'observed_jitter01', 'observed', 'direct')
LOSS_LABELS = ('baseline', 'zero_mixture', 'observed_jitter01')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def implementation_hash(root=ROOT):
    digest = hashlib.sha256()
    for folder in FOLDERS:
        for path in sorted((Path(root)/folder).glob('*.py')):
            digest.update((folder+'/'+path.name).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def check_frozen():
    from scripts.run_campaign import source_hash
    from research.protocol import research_hash
    from followup04.protocol import implementation_hash as h4
    from followup05.protocol import implementation_hash as h5
    from followup06.protocol import implementation_hash as h6
    actual = dict(core=source_hash(), research=research_hash(), followup04=h4(), followup05=h5(), followup06=h6())
    if actual != FROZEN:
        raise ValueError('An archived implementation changed: '+str(actual))
    return actual


def verify_installation(root=ROOT):
    root = Path(root).resolve()
    meta = json.loads((root/UPDATE_MANIFEST).read_text())
    names = [r['path'] for r in meta['files']]
    if len(names) != len(set(names)):
        raise ValueError('Duplicated installation paths')
    for row in meta['files']:
        path = root/row['path']
        if Path(row['path']).is_absolute() or '..' in Path(row['path']).parts or path.is_symlink() or root not in path.resolve().parents:
            raise ValueError('Invalid installation path')
        if not path.is_file() or file_hash(path) != row['sha256']:
            raise ValueError('Incomplete update: '+row['path'])
    for name in ('tests/test_final01.py', 'final01/runtime.py', 'final01/evaluate.py'):
        if name not in names:
            raise ValueError('Required coverage missing: '+name)
    if meta['implementation_sha256'] != implementation_hash(root):
        raise ValueError('Update implementation changed')
    return dict(files_verified=len(names), manifest_sha256=file_hash(root/UPDATE_MANIFEST))


def time_grid(steps, kind='uniform'):
    """Exact endpoints 0 and 1; 'early' is dense near t=0, 'late' dense near t=1."""
    if steps < 1 or kind not in ('uniform', 'early', 'late'):
        raise ValueError('Invalid time grid')
    grid = []
    for k in range(steps+1):
        u = k/steps
        grid.append(u if kind == 'uniform' else u*u if kind == 'early' else 1-(1-u)*(1-u))
    grid[0], grid[-1] = 0., 1.
    if any(b <= a for a, b in zip(grid, grid[1:])):
        raise AssertionError('Time grid must increase')
    return grid


def calls_per_output(steps, method):
    return steps*{'euler': 1, 'midpoint': 2, 'rk4': 4}[method]


def select_models(previous):
    """Archived 64-pixel checkpoints from the completed Followup05 plan (which also lists earlier campaigns)."""
    deep, loss = {}, {}
    for item in previous['models'].values():
        if item['image_size'] != 64:
            continue
        label, seed, updates, dataset = item['label'], item['seed'], item['optimizer_updates'], item.get('dataset', 'original')
        if dataset == 'original' and updates == 10000 and label in DEEP_LABELS:
            key = '%s_s%d' % (label, seed)
            deep[key] = dict(item, id=key, previous_model_id=item['id'], role='deep')
        if label in LOSS_LABELS and dataset in ('original', 'expanded'):
            key = '%s_%s_s%d_u%06d' % (label, dataset, seed, updates)
            loss[key] = dict(item, id=key, previous_model_id=item['id'], role='loss')
    required = ['%s_s%d' % (l, s) for l in DEEP_LABELS for s in (2445, 2446, 2447)]
    if not set(required).issubset(deep):
        raise ValueError('Archived 64-pixel models missing: '+str(sorted(set(required)-set(deep))))
    needed = ['baseline_original_s2445_u000200', 'baseline_original_s2445_u002000', 'baseline_original_s2445_u010000',
              'baseline_expanded_s2445_u010000', 'zero_mixture_original_s2445_u010000',
              'observed_jitter01_original_s2445_u000200', 'observed_jitter01_original_s2445_u010000']
    if not set(needed).issubset(loss):
        raise ValueError('Checkpoints for the field-error study missing: '+str(sorted(set(needed)-set(loss))))
    return deep, loss


def build_plan(project, out, base, previous, smoke=False):
    project, out = Path(project), Path(out)
    deep, loss = select_models(previous)
    jobs = []

    def add(name, kind, questions, depends=(), **spec):
        jobs.append(dict(id=name, kind=kind, questions=questions, depends_on=list(depends),
                         output=str(out/'jobs'/name), spec=spec))
        return name

    full_root = project/'data/imagenette2-320-full'
    datasets = dict(full=dict(root=str(full_root), manifest=str(out/'datasets/full/manifest.json'),
                              archive=str(project/'data/downloads/imagenette2-320.tgz'),
                              source320_manifest=previous['datasets']['source320']['manifest'],
                              original_manifest=base['manifest']))
    prepare = add('prepare_full', 'prepare', ['DATA'])
    limit = 8 if smoke else 200
    pilots = {}
    for name, arch in PILOTS.items():
        cfg = {k: v for k, v in base.items() if k not in ('research', 'followup04', 'followup05', 'followup06')}
        cfg.update(arch, data_root=datasets['full']['root'], manifest=datasets['full']['manifest'],
                   seed=2445, max_steps=6 if smoke else PILOT_UPDATES, max_seconds=1800,
                   checkpoint_every=6 if smoke else PILOT_UPDATES, keep_every=6 if smoke else PILOT_UPDATES,
                   final01=dict(objective=dict(source='latent'), levels=arch['levels'],
                                zero_probability=ZERO_PROBABILITY, cache=True))
        pilots[name] = cfg
        add('pilot_'+name, 'pilot', ['G1'], [prepare], config=cfg, folder=str(out/'pilots'/name))
    # Cheap field-error jobs before the long deep dive.
    for key in sorted(loss, key=lambda k: (loss[k]['label'] != 'baseline', loss[k]['seed'], k)):
        add('loss_'+key, 'evaluate', ['D3', 'D0'], model=key, family='loss', limit=limit)
    order = [(l, 2445) for l in DEEP_LABELS] + [(l, s) for s in (2446, 2447) for l in DEEP_LABELS if l != 'observed']
    order += [('observed', 2446), ('observed', 2447)]
    for label, seed in order:
        key = '%s_s%d' % (label, seed)
        add('deep_'+key, 'evaluate', ['D0', 'E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7'], model=key, family='deep', limit=limit)
    covered = {q for j in jobs for q in j['questions']}
    if covered != set(QUESTIONS):
        raise AssertionError('Uncovered questions: '+str(set(QUESTIONS)-covered))
    seen = set()
    for job in jobs:
        if job['id'] in seen or not set(job['depends_on']).issubset(seen):
            raise AssertionError('Invalid job graph')
        seen.add(job['id'])
    models = dict(deep)
    models.update(loss)
    return dict(version=1, campaign='final01', models=models, jobs=jobs, datasets=datasets, pilots=pilots,
                base_configuration=base, evaluation_source_sha256=implementation_hash(project), questions=QUESTIONS,
                question_coverage={q: [j['id'] for j in jobs if q in j['questions']] for q in QUESTIONS},
                counts=dict(Counter(j['kind'] for j in jobs)), final_test_used=False, frozen_hashes=FROZEN,
                deep_dive=dict(sigmas=SIGMAS, n_grid=N_GRID, draws=DRAWS, k_values=K_VALUES, reference=REFERENCE,
                               reference_sigmas=REFERENCE_SIGMAS, grids=GRIDS, grid_steps=GRID_STEPS,
                               grid_sigmas=GRID_SIGMAS, zero_start_steps=ZERO_START_STEPS),
                field_error=dict(sigmas=LOSS_SIGMAS, stratified_times=LOSS_TIMES, includes_t0=True,
                                 light_sigmas=LIGHT_SIGMAS, light_steps=LIGHT_STEPS, light_draws=LIGHT_DRAWS),
                scope=('Validation images only. The reserved test split is never loaded. Archived 64-pixel weights are '
                       'evaluated, not retrained; the pilots train for %d updates only to measure speed/memory/loss.'
                       % PILOT_UPDATES))
