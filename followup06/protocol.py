"""Framework-free planning, frozen-source binding and question coverage."""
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
}
ARMS = {
    'tau003': dict(source='observed', tau=.03),
    'tau030': dict(source='observed', tau=.30),
    'tau_sigma05': dict(source='observed', tau=.5, relative_tau=True),
    'mean_start': dict(source='denoiser', tau=.10),
    'endpoint_mass': dict(source='latent', endpoint_mass=.10),
    'time_condition': dict(source='latent', condition='time_blur'),
    'static_condition': dict(source='latent', condition='static_blur'),
    'coloured_noise': dict(source='latent', observation='coloured'),
    'inpaint_flow': dict(source='latent', observation='inpaint'),
    'inpaint_direct': dict(source='latent', observation='inpaint', task='direct'),
    'reflow': dict(source='latent', task='reflow'),
}
QUESTIONS = {
    'R1': 'Mean error versus sample variation; endpoint estimate',
    'R2': 'Solver accuracy versus output mean and variability',
    'R3': 'Source jitter and normalised code stability',
    'R4': 'Known-posterior calibration and ambiguous image completion',
    'R5': 'Original-specific information in code and condition',
    'R6': 'Incremental bit accounting and residual-code controls',
    'R7': 'Structured code perturbations',
    'R8': 'Time-local state errors and fixed weight quantisation',
    'R9': 'Intermediate-time code precision and cost',
    'R10': 'Condition-image versus noise-label reliance',
    'R11': 'Near-zero observation noise and identity preservation',
    'R12': 'Condition interventions in time windows',
    'R13': 'Frozen-denoiser-centred source',
    'R14': 'Consistent invertible condition schedule; paper comparison',
    'R15': 'Reflow from a frozen teacher',
    'R16': 'DISTS/LPIPS and controlled structure/texture changes',
    'R17': 'Noise-level and spatial-noise shift',
    'R18': 'Untrained and identity roundtrip controls',
}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def implementation_hash(root=ROOT):
    digest = hashlib.sha256()
    for folder in ('eq2445', 'research', 'followup04', 'followup05', 'followup06'):
        for path in sorted((Path(root)/folder).glob('*.py')):
            digest.update((folder+'/'+path.name).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def check_frozen():
    from scripts.run_campaign import source_hash
    from research.protocol import research_hash
    from followup04.protocol import implementation_hash as h4
    from followup05.protocol import implementation_hash as h5
    actual = dict(core=source_hash(), research=research_hash(), followup04=h4(), followup05=h5())
    if actual != FROZEN:
        raise ValueError('An archived implementation changed: '+str(actual))
    return actual


def verify_installation(root=ROOT):
    root = Path(root).resolve()
    meta = json.loads((root/'FOLLOWUP06_UPDATE_MANIFEST.json').read_text())
    names = [r['path'] for r in meta['files']]
    if len(names) != len(set(names)):
        raise ValueError('Duplicated installation paths')
    for row in meta['files']:
        path = root/row['path']
        if Path(row['path']).is_absolute() or '..' in Path(row['path']).parts or path.is_symlink() or root not in path.resolve().parents:
            raise ValueError('Invalid installation path')
        if not path.is_file() or file_hash(path) != row['sha256']:
            raise ValueError('Incomplete update: '+row['path'])
    for name in ('tests/test_followup06.py', 'tests/test_followup06_runtime.py', 'followup06/runtime.py'):
        if name not in names:
            raise ValueError('Required coverage missing: '+name)
    if meta['implementation_sha256'] != implementation_hash(root):
        raise ValueError('Update implementation changed')
    return dict(files_verified=len(names), manifest_sha256=file_hash(root/'FOLLOWUP06_UPDATE_MANIFEST.json'))


def archived_models(previous):
    result = {}
    for item in previous['models'].values():
        if item['dataset'] != 'original' or item['image_size'] != 64 or item['optimizer_updates'] != 10000:
            continue
        label = item['label']
        if label not in ('baseline', 'observed', 'zero_mixture', 'observed_jitter01', 'direct'):
            continue
        key = '%s_s%d' % (label, item['seed'])
        source = FROZEN['followup05'] if item['source'] == 'followup05' else item['source']
        result[key] = dict(item, id=key, previous_model_id=item['id'], source=source, origin='archived')
    required = ['%s_s%d' % (label, seed) for label in ('baseline', 'observed', 'zero_mixture', 'observed_jitter01', 'direct') for seed in (2445, 2446, 2447)]
    if not set(required).issubset(result):
        raise ValueError('Completed Followup05 models missing: '+str(set(required)-set(result)))
    return result


def recorded_reference_hashes(previous,status,models):
    expected={}
    for name,item in models.items():
        if item['origin']!='archived': continue
        old_id=item['previous_model_id']; digest=previous.get('references',{}).get(old_id,{}).get('checkpoint_sha256')
        if digest is None:
            candidates=[j for j in previous['jobs'] if j['kind']=='train' and j['model']==old_id]
            if len(candidates)!=1: raise ValueError('Missing prior checkpoint provenance: '+old_id)
            record=status['jobs'].get(candidates[0]['id'],{})
            if record.get('state')!='completed': raise ValueError('Prior training did not complete')
            digest=record.get('outputs',{}).get('checkpoint_sha256')
        if not digest: raise ValueError('Prior checkpoint hash absent: '+old_id)
        expected[name]=digest
    return expected


def build_plan(project, out, base, previous, smoke=False):
    project, out = Path(project), Path(out)
    models = archived_models(previous)
    jobs = []

    def add(name, kind, questions, depends=(), **spec):
        jobs.append(dict(id=name, kind=kind, questions=questions, depends_on=list(depends),
                         output=str(out/'jobs'/name), spec=spec))
        return name

    def diagnostic(name, model, family, questions, limit=40, **spec):
        return add(name, 'evaluate', questions, model=model, family=family, limit=limit, **spec)

    # Every mechanism family is visited before a long image-training chain.
    add('analytic_reference', 'analytic', ['R1', 'R2', 'R3', 'R4'])
    diagnostic('sampling_baseline', 'baseline_s2445', 'sampling', ['R1', 'R2', 'R11'])
    diagnostic('code_observed', 'observed_s2445', 'code', ['R3', 'R5', 'R6', 'R7', 'R9'], limit=20)
    diagnostic('condition_baseline', 'baseline_s2445', 'condition', ['R10', 'R11', 'R12', 'R17'], limit=40)
    add('toy_posteriors', 'toy', ['R1', 'R2', 'R3', 'R4'], steps=1200 if smoke else 6000)
    diagnostic('precision_baseline', 'baseline_s2445', 'precision', ['R7', 'R8'], limit=20)
    add('metric_controls', 'metrics', ['R16'], limit=40)
    diagnostic('roundtrip_controls', 'baseline_s2445', 'controls', ['R5', 'R6', 'R18'], limit=20)
    for label in ('observed_jitter01', 'zero_mixture', 'direct'):
        diagnostic('sampling_'+label, label+'_s2445', 'sampling', ['R1', 'R2', 'R11'])
    diagnostic('code_jitter', 'observed_jitter01_s2445', 'code', ['R3', 'R5', 'R6', 'R7', 'R9'], limit=20)
    diagnostic('code_baseline', 'baseline_s2445', 'code', ['R3', 'R5', 'R6', 'R7', 'R9'], limit=20)
    diagnostic('precision_jitter', 'observed_jitter01_s2445', 'precision', ['R7', 'R8'], limit=20)
    add('teacher_pairs', 'teacher', ['R15'], model='baseline_s2445', pairs_per_image=2, steps=32)
    for seed in (2446, 2447):
        for label in ('baseline', 'observed_jitter01', 'direct'):
            diagnostic('sampling_%s_s%d' % (label, seed), '%s_s%d' % (label, seed), 'sampling', ['R1', 'R2', 'R11'])
    questions = {
        'tau003': ['R1', 'R3'], 'tau030': ['R1', 'R3'], 'tau_sigma05': ['R3', 'R11'],
        'mean_start': ['R1', 'R13'], 'endpoint_mass': ['R1', 'R2'],
        'time_condition': ['R12', 'R14'], 'static_condition': ['R12', 'R14'],
        'coloured_noise': ['R17'], 'inpaint_flow': ['R4', 'R5'],
        'inpaint_direct': ['R4'], 'reflow': ['R2', 'R15'],
    }
    targets = (2, 4) if smoke else (200, 2000, 10000)
    seeds = (2445,) if smoke else (2445, 2446, 2447)
    # Breadth across all arms at each budget; evaluations immediately follow each stage.
    for target in targets:
        for seed in seeds:
            for arm, objective in ARMS.items():
                name = '%s_s%d_u%06d' % (arm, seed, target)
                cfg = {k: v for k, v in base.items() if k not in ('research', 'followup04', 'followup05')}
                cfg.update(seed=seed, image_size=64, max_steps=target, max_seconds=900,
                           checkpoint_every=100, keep_every=10000, followup06=dict(objective, arm=arm))
                cfg['followup06']['direct_checkpoint'] = models['direct_s2445']['checkpoint']
                cfg['followup06']['teacher_checkpoint'] = models['baseline_s2445']['checkpoint']
                cfg['followup06']['cache_root'] = str(out/'teacher_cache')
                cfg['followup06']['teacher_checkpoint_sha256'] = previous.get('references', {}).get('archive_baseline_s2445_u010000', {}).get('checkpoint_sha256')
                folder = out/'training'/('%s_s%d' % (arm, seed))
                models[name] = dict(id=name, label=arm, seed=seed, optimizer_updates=target,
                    checkpoint=str(folder/('step_%06d.pt' % target)), source='followup06',
                    dataset='original', image_size=64, origin='new', config=cfg)
                index = targets.index(target)
                deps = ['train_%s_s%d_u%06d' % (arm, seed, targets[index-1])] if index else []
                if arm == 'reflow': deps.append('teacher_pairs')
                train_id = add('train_'+name, 'train', questions[arm], deps, model=name, target=target, config=cfg, folder=str(folder))
                add('eval_'+name, 'evaluate', questions[arm], [train_id], model=name,
                    family='generation', limit=20 if target==targets[0] else 40)
                if target == targets[-1]:
                    if arm in ('tau003', 'tau030', 'tau_sigma05', 'mean_start'):
                        add('code_'+name, 'evaluate', ['R3', 'R5', 'R6', 'R7', 'R9'], [train_id], model=name, family='code', limit=20)
                    if arm in ('time_condition', 'static_condition', 'coloured_noise'):
                        add('condition_'+name, 'evaluate', ['R10', 'R12', 'R14', 'R17'], [train_id], model=name, family='condition', limit=20)
                    if seed == 2445 and arm in ('endpoint_mass', 'reflow', 'mean_start'):
                        add('sampling_'+name, 'evaluate', ['R1', 'R2', 'R13', 'R15'], [train_id], model=name, family='sampling', limit=40)
    # Full-val confirmation is predeclared, rather than selected from favourable pilots.
    for seed in seeds:
        for label in ('baseline', 'observed_jitter01', 'direct', 'endpoint_mass', 'mean_start', 'reflow'):
            model = '%s_s%d' % (label, seed) if label in ('baseline', 'observed_jitter01', 'direct') else '%s_s%d_u%06d' % (label, seed, targets[-1])
            deps = [] if models[model]['origin']=='archived' else ['train_'+model]
            add('confirm_'+model, 'evaluate', ['R1', 'R2'], deps, model=model, family='confirmation', limit=200)
    covered = {q for j in jobs for q in j['questions']}
    if covered != set(QUESTIONS): raise AssertionError('Uncovered research questions')
    seen = set()
    for job in jobs:
        if job['id'] in seen or not set(job['depends_on']).issubset(seen): raise AssertionError('Invalid job graph')
        seen.add(job['id'])
    return dict(version=1, models=models, jobs=jobs, base_configuration=base,
        evaluation_source_sha256=implementation_hash(), questions=QUESTIONS,
        expected_new_optimizer_updates=len(ARMS)*len(seeds)*targets[-1],
        image_training_seeds=list(seeds), targets=list(targets), question_coverage={q:[j['id'] for j in jobs if q in j['questions']] for q in QUESTIONS},
        counts=dict(Counter(j['kind'] for j in jobs)), final_test_used=False,
        meeting='Friday 6 November 2026 is an interim presentation checkpoint, not the project deadline',
        precision='Training BF16 where available; evaluation FP32/TF32 off unless explicitly intervened',
        data_scope='Original 2000 train / 200 val / 200 untouched test, native64; no new dataset download',
        frozen_hashes=FROZEN)
