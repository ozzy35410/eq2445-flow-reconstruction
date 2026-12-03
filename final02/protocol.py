"""Framework-free plan for Final02: the 128-pixel final models (R1-R12), 256-pixel models (R13-R15),
their validation evaluation (D0, D1, D2, D3, E1-E5) and a data audit. The test split is never loaded.

See docs/FINAL_PLAN.md (sections 3-8), docs/FINAL01_ANALIZ.md (G1 decision) and docs/FINAL02_PLAN.md.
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
    'final01': 'd98ac5543cdce7b07649df74bcde92d993d7f87a7002d16932191a14324b595d',
}
FULL_MANIFEST_SHA256 = 'cdf0ca1e931d7b59726bd3555ca8eff428eeb4c8a5d585c8cdbb2f964bec01e5'
FOLDERS = ('eq2445', 'research', 'followup04', 'followup05', 'followup06', 'final01', 'final02')
UPDATE_MANIFEST = 'FINAL02_UPDATE_MANIFEST.json'
SEEDS = (2445, 2446, 2447)

# Training (G1 decision, docs/FINAL01_ANALIZ.md section 3).
METHODS = {
    'm1': {'source': 'latent'},                       # Method 1: conditional FM from z
    'm3': {'task': 'direct'},                         # Method 3: direct U-Net, x = y + r(y, sigma)
    'm2j': {'source': 'observed', 'tau': .1},          # Method 2(j): start y + 0.1 z
    'm2': {'source': 'observed', 'tau': 0.},           # Method 2: start exactly y
}
ARCHITECTURES = {
    128: dict(base_channels=64, levels=3, batch_size=8, accumulation=4),
    256: dict(base_channels=64, levels=4, batch_size=4, accumulation=8),
}
UPDATES = 30000
KEEP_STEPS = (1000, 2000, 5000, 10000, 20000, 30000)
CHECKPOINT_EVERY = 500
EMA_DECAY = .999
ZERO_PROBABILITY = .1
TRAIN_HOURS = {128: 4., 256: 10.}                  # per-invocation safety limit; training resumes from latest.pt


def model_list():
    """R1-R15 in priority order. Each row: id, R number, method, seed, image size, base width, levels, data."""
    rows = []

    def add(r, method, seed, size=128, base=64, data='full'):
        levels = ARCHITECTURES[size]['levels']
        suffix = ''
        if size != 128:
            suffix = '_%dpx' % size
        elif base != 64:
            suffix = '_b%d' % base
        elif data != 'full':
            suffix = '_' + data
        rows.append(dict(id='%s%s_s%d' % (method, suffix, seed), r=r, method=method, seed=seed, image_size=size,
                         base_channels=base, levels=levels, data=data))
    add('R1', 'm1', 2445)
    add('R2', 'm3', 2445)
    add('R3', 'm2j', 2445)
    r = 4
    for seed in (2446, 2447):
        for method in ('m1', 'm3', 'm2j'):
            add('R%d' % r, method, seed)
            r += 1
    add('R10', 'm2', 2445)
    add('R11', 'm1', 2445, base=32)
    add('R12', 'm1', 2445, data='d2k')
    add('R13', 'm1', 2445, size=256)
    add('R14', 'm3', 2445, size=256)
    add('R15', 'm2j', 2445, size=256)
    return rows


# Evaluation on the 200 validation images.
DRAWS = 8
STANDARD = {
    128: dict(sigmas=(0., .05, .1, .2, .3, .4), steps=(1, 2, 4, 8, 32), k_values=(1, 4, 8)),
    256: dict(sigmas=(0., .1, .2, .4), steps=(1, 2, 4, 8, 32), k_values=(1, 4, 8)),
}
ZERO_START_STEPS = (1, 2, 4)                        # Method 2(j) only: deterministic start exactly at y
DEEP = dict(sigmas=(0., .2), steps=(1, 2, 3, 4, 6, 8, 12, 16, 32, 64), k_values=(1, 2, 4, 8),
            reference=dict(method='rk4', steps=32))
LOSS = dict(sigmas=(.05, .2, .4), times=32, light_sigmas=(0., .2), light_steps=(1, 2, 8, 32), light_draws=4)
CALIBRATION_SIZES = (64, 128, 256)
EXAMPLE_SIGMAS = (0., .2)
EXAMPLE_VARIANTS = ('direct', 'e1_mean1', 'e2_mean1', 'e8_mean1', 'e32_mean1', 'e8_mean8', 'z0_e2')
NEAREST_PAIRS = 12

QUESTIONS = {
    'DATA': '2k-image subset with identical held-out images (R12) and a visual audit of the nearest train/held-out pairs',
    'F1': 'Final validation table: three methods, three seeds, 128 px, clean-mixture training',
    'D0': 'Noise-free ceiling of every method (y = x, sigma = 0), now inside every training distribution',
    'D1': 'Controlled distortions at 64/128/256 px: how PSNR, DISTS and LPIPS respond (RQ1)',
    'D2': 'Quality versus input noise sigma in [0, 0.4] for all methods, relative to each ceiling (RQ2)',
    'D3': 'Velocity-field error from fixed-sample CFM-loss differences along checkpoints, data and capacity (RQ3)',
    'E1': 'Euler step grid with mean/spread decomposition at 128 px',
    'E2': 'Solver error against a high-accuracy reference solution',
    'E3': 'K-averaging and the best (N, K) at matched network calls',
    'E4': 'Spread-error correlation',
    'E5': 'Step-count effect at sigma = 0 and sigma = 0.2',
    'EMA': 'Exponential moving average of the weights versus raw weights (R1-R3)',
    'RES': 'Resolution: the three main methods at 256 px',
}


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
    from final01.protocol import implementation_hash as h7
    actual = dict(core=source_hash(), research=research_hash(), followup04=h4(), followup05=h5(), followup06=h6(),
                  final01=h7())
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
    for name in ('tests/test_final02.py', 'final02/train.py', 'final02/evaluate.py'):
        if name not in names:
            raise ValueError('Required coverage missing: '+name)
    if meta['implementation_sha256'] != implementation_hash(root):
        raise ValueError('Update implementation changed')
    return dict(files_verified=len(names), manifest_sha256=file_hash(root/UPDATE_MANIFEST))


def ema_decay(step, decay=EMA_DECAY):
    """Warm-up corrected decay so early checkpoints are not dominated by the initial weights."""
    return min(decay, (1.+step)/(10.+step))


def training_config(base, model, datasets, smoke=False):
    arch = ARCHITECTURES[model['image_size']]
    data = datasets[model['data']]
    cfg = {k: base[k] for k in ('learning_rate', 'sigma_min', 'sigma_max', 'device', 'bf16')}
    cfg.update(data_root=data['root'], manifest=data['manifest'], image_size=model['image_size'],
               base_channels=model['base_channels'], batch_size=arch['batch_size'], accumulation=arch['accumulation'],
               seed=model['seed'], max_steps=6 if smoke else UPDATES,
               max_seconds=int(3600*TRAIN_HOURS[model['image_size']]),
               checkpoint_every=2 if smoke else CHECKPOINT_EVERY,
               final02=dict(objective=METHODS[model['method']], levels=model['levels'],
                            zero_probability=ZERO_PROBABILITY, cache=True, ema_decay=EMA_DECAY,
                            keep_steps=[2, 4, 6] if smoke else list(KEEP_STEPS)))
    return cfg


def build_plan(project, out, base, full_manifest, smoke=False):
    """Job graph in priority order; every evaluation depends on its training job."""
    project, out = Path(project), Path(out)
    limit = 8 if smoke else 200
    datasets = dict(full=dict(root=str(project/'data/imagenette2-320-full'), manifest=str(full_manifest)),
                    d2k=dict(root=str(project/'data/imagenette2-320-full'), manifest=str(out/'datasets/d2k/manifest.json')))
    models = {m['id']: dict(m, folder=str(out/'training'/m['id'])) for m in model_list()}
    for m in models.values():
        m['config'] = training_config(base, m, datasets, smoke)
    jobs = []

    def add(name, kind, questions, depends=(), **spec):
        jobs.append(dict(id=name, kind=kind, questions=questions, depends_on=list(depends),
                         output=str(out/'jobs'/name), spec=spec))
        return name

    final = 6 if smoke else UPDATES
    prepare = add('prepare_data', 'prepare', ['DATA'])
    add('calibration', 'evaluate', ['D1'], [prepare], family='calibration', sizes=list(CALIBRATION_SIZES), limit=limit,
        data_root=datasets['full']['root'], manifest=datasets['full']['manifest'])

    def train(mid):
        return add('train_'+mid, 'train', ['RES'] if models[mid]['image_size'] == 256 else ['F1'], [prepare], model=mid)

    def standard(mid, trained, weights='ema'):
        m = models[mid]
        questions = ['RES', 'D0', 'D2'] if m['image_size'] == 256 else ['F1', 'D0', 'D2']
        if m['r'] in ('R1', 'R2', 'R3'):
            questions.append('EMA')
        return add('eval_%s_%s' % (mid, weights), 'evaluate', questions, [trained], model=mid, step=final, weights=weights,
                   family='standard', limit=limit, examples=m['seed'] == 2445)

    def loss(mid, trained, step, weights='raw'):
        return add('loss_%s_u%06d_%s' % (mid, step, weights), 'evaluate', ['D3'], [trained], model=mid, step=step,
                   weights=weights, family='loss', limit=limit)

    keeps = [2, 4, 6] if smoke else list(KEEP_STEPS)
    first = {}
    for mid in ('m1_s2445', 'm3_s2445', 'm2j_s2445'):
        first[mid] = train(mid)
        standard(mid, first[mid], 'ema')
        standard(mid, first[mid], 'raw')
    for mid in ('m1_s2445', 'm2j_s2445'):
        add('deep_'+mid, 'evaluate', ['D0', 'E1', 'E2', 'E3', 'E4', 'E5'], [first[mid]], model=mid, step=final,
            weights='ema', family='deep', limit=limit)
    for mid in ('m1_s2445', 'm2j_s2445'):
        for step in keeps:
            loss(mid, first[mid], step)
        loss(mid, first[mid], final, 'ema')
    for seed in (2446, 2447):
        for method in ('m1', 'm3', 'm2j'):
            mid = '%s_s%d' % (method, seed)
            trained = train(mid)
            standard(mid, trained)
            if method == 'm1':
                loss(mid, trained, final)
    for mid in ('m2_s2445', 'm1_b32_s2445', 'm1_d2k_s2445'):
        trained = train(mid)
        standard(mid, trained)
        if mid != 'm2_s2445':
            for step in keeps:
                loss(mid, trained, step)
    for mid in ('m1_256px_s2445', 'm3_256px_s2445', 'm2j_256px_s2445'):
        standard(mid, train(mid))
    covered = {q for j in jobs for q in j['questions']}
    if covered != set(QUESTIONS):
        raise AssertionError('Uncovered questions: '+str(set(QUESTIONS)-covered))
    seen = set()
    for job in jobs:
        if job['id'] in seen or not set(job['depends_on']).issubset(seen):
            raise AssertionError('Invalid job graph')
        if job['spec'].get('model') and job['spec']['model'] not in models:
            raise AssertionError('Unknown model')
        seen.add(job['id'])
    return dict(version=1, campaign='final02', models=models, jobs=jobs, datasets=datasets, base_configuration=base,
                evaluation_source_sha256=implementation_hash(project), questions=QUESTIONS,
                question_coverage={q: [j['id'] for j in jobs if q in j['questions']] for q in QUESTIONS},
                counts=dict(Counter(j['kind'] for j in jobs)), final_test_used=False, frozen_hashes=FROZEN,
                training=dict(updates=final, keep_steps=keeps, ema_decay=EMA_DECAY, zero_probability=ZERO_PROBABILITY,
                              architectures={str(k): v for k, v in ARCHITECTURES.items()}),
                evaluation=dict(draws=DRAWS, standard={str(k): v for k, v in STANDARD.items()}, deep=DEEP, loss=LOSS,
                                zero_start_steps=ZERO_START_STEPS, calibration_sizes=CALIBRATION_SIZES),
                scope='Validation images only. The reserved test split is never loaded; it is scored once by a later, '
                      'frozen package.')
