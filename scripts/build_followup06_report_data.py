"""Publish audited results and compare training checkpoints on identical images.

Postprocessing only: no model inference, training or received-code execution.
"""
import csv
import json
from pathlib import Path
import shutil
import statistics

from eq2445.data import read_manifest
from scripts.analyze_followup05 import balanced_ids

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'artifacts/followup06_review'
META = INPUT / 'received_metadata'
OUT = ROOT / 'reports/followup06'

ANSWERS = [
    ('R1', 'Supported with a remaining mean-error gap',
     'Averaging 4 baseline Euler8 draws raises full-validation PSNR from 27.212 to 28.317 dB; direct remains 29.264.',
     '200 images, 3 seeds, sigma .2',
     'Averaging does not establish posterior correctness and costs 32 field calls.', 'mean_variance_and_averaging'),
    ('R2', 'Supported in the measured raw-MSE decomposition',
     'Euler8 to Euler32 barely changes estimated model-mean risk but increases estimated output variance by about 83%.',
     '200 images, 3 seeds, 4 independent latent draws; finite-K correction',
     'The decomposition is in unclipped model units, not PSNR/LPIPS; no calibration claim.', 'mean_variance_and_averaging'),
    ('R3', 'Substantial coordinate effect; residual differences remain',
     'Deterministic-y 8-bit roundtrip rises from 15.47 to 49.50 dB after centred RMS normalisation; jitter reaches 65.75.',
     '20 images, seed 2445, sigma .2, midpoint32 each direction',
     'Actual packet rates and unquantised numerical floors differ. Source-family tests use 3 seeds.', 'code_coordinates_and_rate'),
    ('R4', 'Toy multimodality supported; image calibration open',
     'Stochastic FM represents both known scalar posterior modes; deterministic models give one point. FM is still underdispersed.',
     'Two toy training seeds; 1024 draws at each fixed condition; separate 40-image inpainting study',
     'A scalar result does not prove image posterior calibration; whole-image coverage is not hole coverage.', 'known_posterior_modes'),
    ('R5', 'Inputs shown to matter; semantic allocation unresolved',
     'Removing code information or changing y damages synthesis; original-specific residuals depend strongly on code coordinates.',
     'Code interventions on 20 images; condition interventions on 40; principally seed 2445',
     'Off-distribution swaps/ablation are not an information-theoretic or semantic decomposition.', 'code_coordinate_examples'),
    ('R6', 'Compression benefit not demonstrated',
     'Packed code bytes, scales, headers and optional y are counted. At the illustrated q8 point, FM codes do not beat simple controls.',
     '280 packets checked; code rates are per 64x64 image and shared model cost is separate',
     'No matched-rate learned codec or model-amortisation result.', 'code_coordinates_and_rate'),
    ('R7', 'Finite-direction sensitivity measured',
     'Absolute versus residual-relative code perturbations change the apparent sensitivity ranking; structured directions were also tested.',
     '20 balanced images; source-specific residual scales',
     'These sampled directions do not give a global Jacobian norm or optimal bit allocation.', 'normalised_code_sensitivity'),
    ('R8', 'Precision effects measured in this implementation',
     'Fixed 8-bit fake weight quantisation preserves this small-subset PSNR; 4-bit costs about 4.18 dB. Late state perturbations cause more change here.',
     '20 images, seed 2445, sigma .2, Euler32',
     'No integer-kernel speed/storage benchmark; relative state scales vary with time.', 'condition_and_precision'),
    ('R9', 'Precision curve measured; cost benefit untested',
     'Intermediate cut time changes roundtrip precision, but each nontrivial direction still uses 32 midpoint steps.',
     '20 images, seed 2445; 128 total field calls for all t<1',
     'Shorter time interval does not mean lower NFE in these runs. t=1 is identity.', 'code_coordinates_and_rate'),
    ('R10', 'Both image and sigma-label dependence observed',
     'Holding the observation fixed while doubling its sigma label costs about 2.10 dB; removing the image condition is more damaging.',
     '40 images, seed 2445, baseline Euler8, true sigma .2',
     'Mismatched inputs are interventions outside the training joint distribution.', 'condition_and_precision'),
    ('R11', 'Low-noise and identity behaviour measured',
     'At sigma .05, baseline mean4 improves fidelity; the direct control still leads. At sigma zero, returning y is exact.',
     'Full 200-image confirmation, 3 seeds; zero and low noise evaluated',
     'Small LPIPS differences near the reference have no universal perceptual threshold.', 'full_validation_comparison'),
    ('R12', 'Time-window intervention pattern supported',
     'Zeroing the condition late is more damaging than early in this baseline; blur controls show the same ordering.',
     '40 images, seed 2445, Euler8, sigma .2',
     'Does not prove a superior condition-skipping training or inference scheme.', 'condition_and_precision'),
    ('R13', 'Hybrid works with explicit extra cost',
     'D(y)+.1z improves several averaged scores, but one-step PSNR 28.762 remains below direct 29.264.',
     '200 images, 3 seeds; frozen direct source model',
     'Count a second network, its training and one extra source call per draw; not a free FM improvement.', 'full_validation_comparison'),
    ('R14', 'Consistent proxy implemented; paper method not reproduced',
     'Time-dependent and static injective blur-mixture conditions train and run consistently, without a decisive universal gain.',
     '3 seeds; common-20 learning curves and later 40-image evaluations',
     'This is not the supplied paper\'s diffused-condition estimator or full joint-path experiment.', 'training_progress_common20'),
    ('R15', 'Negative one-step result despite straighter paths',
     'Reflow is geometrically straighter but full-validation one-step PSNR is 25.414 versus baseline 27.064.',
     '200 images, 3 student seeds, frozen seed-2445 teacher and 4000 train-only pairs',
     'Straight paths need not have constant speed; teacher bias/student fit are hypotheses, not isolated causes.', 'reflow_straightness_and_quality'),
    ('R16', 'Metric responses calibrated; visibility unresolved',
     'Controlled blur, shift, JPEG and noise show different PSNR/DISTS/LPIPS rankings; low-noise values can be far below .1.',
     '40 fixed validation images and saved fixed examples',
     'No human study, universal LPIPS threshold or posterior-quality certificate.', 'metric_controls'),
    ('R17', 'Noise adaptation/shift tradeoff supported',
     'A matched coloured-noise model gains 1.80 dB on coloured inputs but loses 4.48 dB on IID inputs in the paired seed-2445 contrast.',
     'Common 20 images; matched contrast seed 2445; coloured model has 3 training seeds',
     'One altered noise operator is not general inverse-problem robustness.', 'noise_shift_transfer'),
    ('R18', 'Roundtrip-alone interpretation disproved',
     'An untrained network reaches 85.94 dB unquantised roundtrip under the same finite solver; identity is also exact.',
     '20 images, seed 2445, midpoint32 in each direction',
     'Self-consistency does not demonstrate a learned image prior, generation quality or useful compression.', 'code_coordinates_and_rate'),
]


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    analysis = json.loads((INPUT / 'analysis.json').read_text())
    questions = []
    for qid, status, finding, scope, limitation, figure in ANSWERS:
        questions.append(dict(id=qid, question=analysis['questions'][qid], status=status,
                              finding=finding, scope=scope, limitation=limitation, figure=figure))
    assert {q['id'] for q in questions} == set(analysis['questions']) and len(questions) == 18
    (OUT / 'research_question_status.json').write_text(json.dumps(questions, indent=2)+'\n')
    write_csv(OUT / 'research_question_status.csv', questions)
    manifest = read_manifest(META / 'training/tau003_s2445/manifest.json')
    ids = balanced_ids([r for r in manifest['images'] if r['split']=='val'], 20)
    rows = []
    for case in analysis['cases']:
        if case['family']!='generation' or case['variant'] not in ('e8_mean1','direct'):
            continue
        expected_sigma = 0. if case['label'].startswith('inpaint_') else .2
        if case['sigma'] != expected_sigma:
            continue
        with (META/'jobs'/case['job']/'per_image.csv').open() as stream:
            selected = [r for r in csv.DictReader(stream) if r['image'] in ids
                        and float(r['sigma'])==case['sigma'] and r['variant']==case['variant']]
        assert len(selected)==20 and {r['image'] for r in selected}==set(ids)
        row = {k:case[k] for k in ('job','label','training_seed','updates','variant','sigma')}
        row.update(n_images=20, observation='inpaint' if case['label'].startswith('inpaint_')
                   else 'coloured' if case['label']=='coloured_noise' else 'iid')
        for metric in ('psnr','dists','lpips','raw_mse'):
            row[metric] = statistics.mean(float(r[metric]) for r in selected)
        rows.append(row)
    assert len(rows)==99
    for arm in {r['label'] for r in rows}:
        part=[r for r in rows if r['label']==arm]
        assert {(r['training_seed'],r['updates']) for r in part}=={
            (s,u) for s in (2445,2446,2447) for u in (200,2000,10000)}
    rows.sort(key=lambda r:(r['label'],r['training_seed'],r['updates']))
    write_csv(OUT/'training_progress_common20.csv', rows)
    payload=dict(scope='Same 20 balanced validation identities, fixed observations; no cross-task ranking.',
                 image_ids=ids, cases=rows, final_test_used=False)
    (OUT/'training_progress_common20.json').write_text(json.dumps(payload,indent=2)+'\n')
    for name in ('analysis.json','audit.json','statistics_audit.json','verified_cases.csv'):
        shutil.copy2(INPUT/name, OUT/name)
    for suffix in ('audit','statistics','plots'):
        log=Path('/tmp/eq2445-followup06-%s.log'%suffix)
        if log.exists():shutil.copy2(log, INPUT/(suffix+'.log'))
    print('Published 18 question records and 99 common-20 training checkpoint cases.')
    for label in ('tau003','mean_start','reflow','inpaint_flow','inpaint_direct'):
        values=[]
        for updates in (200,2000,10000):
            a=[r['psnr'] for r in rows if r['label']==label and r['updates']==updates]
            values.append('%.3f'%statistics.mean(a))
        print(label, ' -> '.join(values))


if __name__=='__main__':
    main()
