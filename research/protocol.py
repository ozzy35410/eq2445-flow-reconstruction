"""Explicit experiment definitions; importing this module does not require torch."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = ('conditional_latent', 'conditional_observed', 'unconditional_latent')


def research_hash():
    digest = hashlib.sha256()
    for folder in ('eq2445', 'research'):
        for path in sorted((ROOT/folder).glob('*.py')):
            digest.update((folder+'/'+path.name).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def validate_research(spec):
    if set(spec) != {'mode', 'zero_probability'} or spec['mode'] not in MODES:
        raise ValueError('Unknown research training objective')
    p = spec['zero_probability']
    if not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p < 1:
        raise ValueError('zero_probability must be finite and in [0,1)')
    if p and spec['mode'] != 'conditional_latent':
        raise ValueError('Zero-noise mixture is a separate conditional-latent ablation')


def nfe(method, steps):
    if method not in ('euler', 'midpoint') or not isinstance(steps, int) or steps < 1:
        raise ValueError('Invalid solver budget')
    return steps*(1 if method == 'euler' else 2)


def validate_case(case):
    nfe(case['method'], case['steps'])
    if case['family'] not in ('generation', 'roundtrip', 'calibration'):
        raise ValueError('Unknown experiment family')
    if case['precision'] not in ('fp32', 'bf16'):
        raise ValueError('Unknown arithmetic precision')
    if case['condition'] not in ('image', 'blank') or case['initial'] not in ('auto', 'observed'):
        raise ValueError('Unknown conditioning or initialization control')
    if not case['sigmas'] or len(set(case['sigmas'])) != len(case['sigmas']):
        raise ValueError('Empty or duplicated noise levels')
    for sigma in case['sigmas']:
        if not math.isfinite(sigma) or sigma < 0:
            raise ValueError('Invalid observation noise')
    if case['model_sigma'] is not None and (not math.isfinite(case['model_sigma']) or case['model_sigma'] < 0):
        raise ValueError('Invalid conditioning sigma')
    for key in ('weight_bits', 'latent_bits'):
        if case[key] is not None and (not isinstance(case[key], int) or not 2 <= case[key] <= 16):
            raise ValueError('Quantization uses integer bit widths from 2 to 16')
    if case['latent_bits'] is not None and case['family'] != 'roundtrip':
        raise ValueError('Encoded-latent quantization requires analysis/synthesis')
    if not isinstance(case['limit'], int) or case['limit'] < 1:
        raise ValueError('Invalid image limit')
    return case


def make_jobs(long_checkpoint, short_checkpoint, base_config, out, stage='diagnostics', limit=200):
    """Stage A is checkpoint evaluation; B retrains distinct probability paths."""
    if stage not in ('diagnostics', 'paths', 'all'):
        raise ValueError('Unknown research stage')
    out = Path(out)
    jobs = []

    def evaluation(name, checkpoint=long_checkpoint, **changes):
        case = dict(family='generation', sigmas=[.05, .2], method='euler', steps=32,
                    precision='fp32', model_sigma=None, condition='image', initial='auto',
                    weight_bits=None, latent_bits=None, limit=limit, save_examples=True, keep_float=False)
        case.update(changes)
        validate_case(case)
        jobs.append(dict(id=name, kind='evaluate', checkpoint=str(checkpoint), case=case,
                         output=str(out/'evaluations'/name)))

    if stage in ('diagnostics', 'all'):
        for method, counts in [('euler', [8, 32, 128, 200, 400]), ('midpoint', [4, 16, 64, 100, 200])]:
            for count in counts:
                evaluation('solver_%s_%d'%(method, count), method=method, steps=count,
                           save_examples=count in (8, 32, 100, 200), keep_float=True,
                           sigmas=[.05,.2,.4] if method=='euler' and count==32 else [.05,.2])
        for method, count in [('euler', 8), ('euler', 32), ('euler', 200), ('midpoint', 100)]:
            evaluation('bf16_%s_%d'%(method, count), method=method, steps=count, precision='bf16', save_examples=False, keep_float=True)
        evaluation('short_low_noise', short_checkpoint, sigmas=[.05])
        evaluation('clean_sigma0', sigmas=[0.])
        evaluation('clean_label005', sigmas=[0.], model_sigma=.05)
        evaluation('warm_start_diagnostic', initial='observed')
        evaluation('blank_condition_diagnostic', condition='blank')
        for method, counts in [('euler', [8, 32, 200]), ('midpoint', [4, 16, 100])]:
            for count in counts:
                evaluation('roundtrip_%s_%d'%(method, count), family='roundtrip', sigmas=[.2], method=method, steps=count)
        for bits in (8, 12, 16):
            evaluation('weight_%dbit'%bits, sigmas=[.2], weight_bits=bits)
            evaluation('code_%dbit'%bits, family='roundtrip', sigmas=[.2], method='midpoint', steps=100, latent_bits=bits)
        evaluation('metric_calibration', family='calibration', sigmas=[0.], limit=min(40, limit))
    if stage in ('paths', 'all'):
        for label, mode, zero in [('observed', 'conditional_observed', 0.),
                                  ('zero_mixture', 'conditional_latent', .1),
                                  ('unconditional', 'unconditional_latent', 0.)]:
            training = out/'training'/label
            for target in (2000, 10000):
                cfg = dict(base_config, research=dict(mode=mode, zero_probability=zero),
                           max_steps=target, keep_every=2000, checkpoint_every=250)
                validate_research(cfg['research'])
                checkpoint = training/('step_%06d.pt'%target)
                jobs.append(dict(id='train_%s_%d'%(label,target), kind='train', config=cfg,
                                 target=target, output=str(training), checkpoint=str(checkpoint)))
                if mode != 'unconditional_latent':
                    evaluation('%s_%d_noise'%(label,target), checkpoint, sigmas=[0., .05, .2, .4])
                evaluation('%s_%d_roundtrip'%(label,target), checkpoint, family='roundtrip',
                           sigmas=[.2], method='midpoint', steps=100)
                if target == 10000:
                    evaluation('%s_code8'%label, checkpoint, family='roundtrip', sigmas=[.2],
                               method='midpoint', steps=100, latent_bits=8)
    signatures = [(j['checkpoint'], json.dumps(j['case'], sort_keys=True)) for j in jobs if j['kind']=='evaluate']
    if len(signatures) != len(set(signatures)):
        raise ValueError('Duplicate experimental conditions')
    return jobs
