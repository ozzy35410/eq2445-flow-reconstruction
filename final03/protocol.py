"""Framework-free plan for Final03: the single, frozen evaluation of the Final02 models on the reserved test split.

The settings were fixed on validation data (docs/FINAL02_ANALIZ.md section 9) and are written down in
docs/FINAL03_TEST_PROTOCOL.md, whose hash is recorded in the plan. No model is trained and no setting is chosen here.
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
    'final02': 'ac1ba36d8563992b72847306f863b9acb0d6734d0fd8c70dae6e9fe8fcc6863b',
}
FULL_MANIFEST_SHA256 = 'cdf0ca1e931d7b59726bd3555ca8eff428eeb4c8a5d585c8cdbb2f964bec01e5'
FOLDERS = ('eq2445', 'research', 'followup04', 'followup05', 'followup06', 'final01', 'final02', 'final03')
UPDATE_MANIFEST = 'FINAL03_UPDATE_MANIFEST.json'
PROTOCOL_DOCUMENT = 'docs/FINAL03_TEST_PROTOCOL.md'
MARKER = 'FINAL03_TEST_STARTED'                     # written next to the output folder; a second fresh start is refused

STEP = 30000
WEIGHTS = 'ema'                                     # G2 decision (docs/FINAL02_ANALIZ.md section 2)
LIMIT = 200                                         # every reserved test image
CORE = ('m1_s2445', 'm2j_s2445', 'm3_s2445', 'm1_s2446', 'm2j_s2446', 'm3_s2446', 'm1_s2447', 'm2j_s2447', 'm3_s2447')
SUPPLEMENTARY = ('m2_s2445', 'm3_256px_s2445', 'm1_256px_s2445', 'm2j_256px_s2445')

# Pre-registered rows of the F1 test table and contrasts (docs/FINAL03_TEST_PROTOCOL.md). The evaluation itself is
# the unchanged Final02 'standard' family, so every other variant is also measured and reported as secondary.
TABLE_ROWS = {
    'direct': ['direct'],
    'm1': ['e2_mean8', 'e1_mean1', 'e32_mean1'],
    'm2j': ['e2_mean8', 'e1_mean1', 'z0_e2', 'e32_mean1'],
    'm2': ['e1_mean1'],
}
CONTRASTS = [
    dict(metric='psnr', a=('m3', 'direct'), b=('m2j', 'e2_mean8'), validation_sigma_0_2=-0.20),
    dict(metric='psnr', a=('m3', 'direct'), b=('m1', 'e2_mean8'), validation_sigma_0_2=-0.30),
    dict(metric='lpips', a=('m3', 'direct'), b=('m2j', 'e32_mean1'), validation_sigma_0_2=-0.004),
    dict(metric='dists', a=('m3', 'direct'), b=('m2j', 'e32_mean1'), validation_sigma_0_2=0.005),
]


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
    from final02.protocol import check_frozen as final02_checks, implementation_hash as h8
    actual = dict(final02_checks(), final02=h8())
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
    for name in ('tests/test_final03.py', 'final03/evaluate.py', 'final03/campaign.py', PROTOCOL_DOCUMENT):
        if name not in names:
            raise ValueError('Required coverage missing: '+name)
    if meta['implementation_sha256'] != implementation_hash(root):
        raise ValueError('Update implementation changed')
    return dict(files_verified=len(names), manifest_sha256=file_hash(root/UPDATE_MANIFEST))


def checkpoint_path(model):
    return str(Path(model['folder'])/('step_%06d.pt' % STEP))


def build_plan(out, final02_plan, final02_status, models=CORE+SUPPLEMENTARY, limit=LIMIT):
    """Job list in priority order, as it reads back from plan.json (so a resume compares like with like)."""
    out = Path(out)
    jobs, used = [], {}
    for mid in models:
        model = final02_plan['models'][mid]
        trained = final02_status['jobs']['train_'+mid]
        if trained['state'] != 'completed':
            raise ValueError('Final02 training not completed: '+mid)
        used[mid] = dict(id=mid, method=model['method'], seed=model['seed'], image_size=model['image_size'],
                         checkpoint=checkpoint_path(model), checkpoint_sha256=trained['outputs']['step_%06d.pt' % STEP],
                         role='core' if mid in CORE else 'supplementary')
        jobs.append(dict(id='test_'+mid, kind='evaluate', model=mid, output=str(out/'jobs'/('test_'+mid)),
                         spec=dict(model=mid, step=STEP, weights=WEIGHTS, family='standard', limit=limit,
                                   examples=model['seed'] == 2445)))
    if len({j['id'] for j in jobs}) != len(jobs):
        raise AssertionError('Duplicated job')
    plan = dict(version=1, campaign='final03', split='test', models=used, jobs=jobs, frozen_hashes=FROZEN,
                weights=WEIGHTS, step=STEP, table_rows=TABLE_ROWS, contrasts=CONTRASTS,
                counts=dict(Counter(m['role'] for m in used.values())),
                scope='The reserved test split, scored once with settings frozen on validation data. '
                      'No training, no tuning; a second fresh start is refused.')
    return json.loads(json.dumps(plan, allow_nan=False))
