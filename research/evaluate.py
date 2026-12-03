"""Paired generation, analysis/synthesis, precision and metric calibration."""
import argparse
from collections import defaultdict
from copy import deepcopy
import csv
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from eq2445.data import ImageDataset, file_hash
from eq2445.evaluate import fixed_noise, save_triplet
from eq2445.metrics import ImageMetrics
from eq2445.model import ConditionalUNet
from .protocol import research_hash, validate_case
from .runtime import check_checkpoint, integrate, quantize_weights, symmetric_quantize, arithmetic


def balanced_records(records, limit):
    groups = defaultdict(list)
    for row in records:
        groups[Path(row['path']).parent.as_posix()].append(row)
    result = []
    for index in range(max(map(len, groups.values()))):
        for key in sorted(groups):
            if index < len(groups[key]):
                result.append(groups[key][index])
                if len(result) == limit:
                    return result
    return result


def calibrations(clean, noise):
    yield 'identity', clean
    for sigma in (.01, .05, .1, .2, .4):
        yield 'gaussian_%s'%sigma, clean+sigma*noise
    for radius in (.5, 1., 2.):
        support = math.ceil(3*radius)
        coordinates = torch.arange(-support, support+1, device=clean.device).float()
        kernel = torch.exp(-coordinates.square()/(2*radius**2))
        kernel = kernel/kernel.sum()
        weight = (kernel[:, None]*kernel[None, :])[None, None].repeat(3, 1, 1, 1)
        yield 'gaussian_blur_%s'%radius, F.conv2d(F.pad(clean, (support,)*4, mode='reflect'), weight, groups=3)
    shifted = F.pad(clean, (1, 0, 0, 0), mode='replicate')[:, :, :, :-1]
    yield 'shift_right_1_pixel', shifted
    yield 'rgb_8bit_roundtrip', torch.round((clean+1)*127.5)/127.5-1
    array = np.rint(((clean[0].cpu()+1)/2).permute(1, 2, 0).numpy()*255).astype(np.uint8)
    for quality in (95, 50):
        buffer = BytesIO()
        Image.fromarray(array).save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        image = np.asarray(Image.open(buffer).convert('RGB'), dtype=np.float32).copy()/127.5-1
        yield 'jpeg_quality_%d'%quality, torch.from_numpy(image.transpose(2, 0, 1))[None].to(clean.device)


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['sigma'], row['distortion'])].append(row)
    result = []
    for (sigma, distortion), subset in sorted(groups.items()):
        item = dict(sigma=sigma, distortion=distortion, images=len(subset), scores={})
        for key in ('psnr','dists','lpips','input_psnr','input_dists','input_lpips','mse',
                    'raw_output_mse','sampling_seconds','cfm_target_mse','code_mean','code_std'):
            values = [float(r[key]) for r in subset if r.get(key) is not None]
            if not values:
                continue
            if any(math.isnan(v) or v == -math.inf for v in values):
                raise ValueError('Invalid metric result: '+key)
            if any(not math.isfinite(v) for v in values):
                if key not in ('psnr', 'input_psnr'):
                    raise ValueError('Unexpected infinite metric')
                item['scores'][key] = dict(mean=None, positive_infinity_count=sum(v==math.inf for v in values),
                                            note='Exact zero MSE has infinite PSNR; no finite paired PSNR delta is defined.')
            else:
                item['scores'][key] = dict(mean=statistics.mean(values), std=statistics.stdev(values) if len(values)>1 else 0.)
        result.append(item)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--psnr-only', action='store_true', help='Runtime tests only; campaign requires all three metrics')
    args = parser.parse_args()
    case = validate_case(json.loads(args.case.read_text()))
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    check_checkpoint(state)
    cfg = state['config']
    if file_hash(cfg['manifest']) != state['manifest_sha256']:
        raise ValueError('Training manifest changed')
    dataset = ImageDataset(cfg['data_root'], cfg['manifest'], 'val', cfg['image_size'])
    dataset.records = balanced_records(dataset.records, case['limit']) if case['family']=='calibration' else dataset.records[:case['limit']]
    if len(dataset) != case['limit']:
        raise ValueError('Not enough validation images')
    device = torch.device(args.device)
    with arithmetic(device, case['precision']):
        pass
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = ConditionalUNet(cfg['base_channels']).to(device).eval()
    model.load_state_dict(state['model'])
    encoder = model
    weight_info = None
    if case['weight_bits'] is not None:
        model = deepcopy(model)
        weight_info = quantize_weights(model, case['weight_bits'])
    metrics = ImageMetrics(device, perceptual=not args.psnr_only, lpips=not args.psnr_only)
    mode = cfg.get('research', {}).get('mode', 'conditional_latent')
    if mode == 'unconditional_latent' and case['family']=='generation':
        raise ValueError('Unconditional independent samples do not define paired reconstruction')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'examples').mkdir()
    rows, float_outputs = [], []
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for index in range(len(dataset)):
            array, sample_id = dataset[index]
            clean = torch.from_numpy(array)[None].to(device)
            noise = fixed_noise(clean.shape, sample_id, 'observation', 0).to(device)
            latent = fixed_noise(clean.shape, sample_id, 'latent', 0).to(device)
            for sigma in case['sigmas']:
                observed = clean+sigma*noise
                model_sigma = sigma if case['model_sigma'] is None else case['model_sigma']
                condition = observed
                if mode == 'unconditional_latent' or case['condition']=='blank':
                    condition = torch.zeros_like(clean)
                if mode == 'unconditional_latent':
                    model_sigma = 0.
                source = observed if mode=='conditional_observed' or case['initial']=='observed' else latent
                if case['family']=='calibration':
                    candidates = list(calibrations(clean, noise))
                    seconds, encode_nfe, decode_nfe, code_info, code = 0., 0, 0, {}, None
                else:
                    if index == 0:
                        integrate(model, source, condition, model_sigma, case['steps'], case['method'], case['precision'])
                    if device.type=='cuda':
                        torch.cuda.synchronize()
                    tick = time.perf_counter()
                    encode_nfe, code_info, code = 0, {}, None
                    if case['family']=='roundtrip':
                        code, encode_nfe = integrate(encoder, clean, condition, model_sigma, case['steps'], case['method'], case['precision'], reverse=True)
                        if case['latent_bits'] is not None:
                            code, code_info = symmetric_quantize(code, case['latent_bits'], clip=6.)
                        source = code
                    prediction, decode_nfe = integrate(model, source, condition, model_sigma, case['steps'], case['method'], case['precision'])
                    if device.type=='cuda':
                        torch.cuda.synchronize()
                    seconds = time.perf_counter()-tick
                    candidates = [('model', prediction)]
                baseline = metrics((clean+1)/2, (observed.clamp(-1, 1)+1)/2)
                for distortion, prediction in candidates:
                    target01, predicted01 = (clean+1)/2, (prediction.float().clamp(-1, 1)+1)/2
                    scores = metrics(target01, predicted01)
                    diagnostic = None
                    if case['family']=='generation':
                        errors = []
                        for t in (.25, .5, .75):
                            with arithmetic(device, case['precision']):
                                value = model((1-t)*source+t*clean, t, condition, model_sigma)
                            errors.append(float((value.float()-(clean-source)).square().mean()))
                        diagnostic = statistics.mean(errors)
                    row = dict(image=sample_id, sigma=sigma, model_sigma=model_sigma, family=case['family'],
                               distortion=distortion, method=case['method'], steps=case['steps'],
                               nfe_encode=encode_nfe, nfe_decode=decode_nfe, nfe_total=encode_nfe+decode_nfe,
                               sampling_seconds=seconds, mse=float((target01-predicted01).double().square().mean()),
                               raw_output_mse=float((clean-prediction.float()).double().square().mean()),
                               cfm_target_mse=diagnostic, output_clipped_fraction=float((prediction.abs()>1).float().mean()),
                               code_mean=float(code.mean()) if code is not None else None,
                               code_std=float(code.std()) if code is not None else None,
                               code_clipped_fraction=code_info.get('clipped_fraction'),
                               observation_seed=0, latent_seed=0)
                    for name in scores:
                        row[name], row['input_'+name] = scores[name][0], baseline[name][0]
                    rows.append(row)
                    if case.get('keep_float'):
                        float_outputs.append(prediction[0].float().cpu().numpy())
                    if case['save_examples']:
                        save_triplet(args.out/'examples'/('%04d_sigma_%s_%s.png'%(index,sigma,distortion)), clean, observed, prediction)
            if (index+1)%10==0:
                print('Evaluated %d/%d'%(index+1,len(dataset)), flush=True)
    with (args.out/'per_image.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    float_hash = None
    if float_outputs:
        np.save(args.out/'outputs_float32.npy', np.stack(float_outputs), allow_pickle=False)
        float_hash = file_hash(args.out/'outputs_float32.npy')
    out_of_distribution = []
    zero_trained = cfg.get('research',{}).get('zero_probability',0)>0
    if any(not (cfg['sigma_min'] <= s <= cfg['sigma_max'] or (s==0 and zero_trained)) for s in case['sigmas']):
        out_of_distribution.append('Observation noise includes values not seen in training.')
    if case['model_sigma'] is not None and any(case['model_sigma']!=s for s in case['sigmas']):
        out_of_distribution.append('Conditioning sigma label differs from the actual observation noise.')
    if case['initial']=='observed' and mode!='conditional_observed':
        out_of_distribution.append('Observed warm start with a latent-start model; not the retrained path comparison.')
    if case['condition']=='blank' and mode!='unconditional_latent':
        out_of_distribution.append('Blank condition is an inference intervention, not unconditional training.')
    metadata = dict(case=case, checkpoint_sha256=file_hash(args.checkpoint), checkpoint_step=state['step'],
                    model_source_sha256=state['source_sha256'], research_source_sha256=research_hash(),
                    manifest_sha256=state['manifest_sha256'], split='val', image_size=cfg['image_size'],
                    images=[r['path'] for r in dataset.records], mode=mode, metrics='debug_psnr_only' if args.psnr_only else 'psnr_dists_lpips_alex',
                    outputs_float32_sha256=float_hash,
                    example_order='clean | observed | prediction', quantization=weight_info,
                    theoretical_latent_bpp=3*case['latent_bits'] if case['latent_bits'] is not None else None,
                    latent_quantization_range=[-6.,6.] if case['latent_bits'] is not None else None,
                    condition_side_information_required=mode!='unconditional_latent',
                    condition_float32_nominal_bpp=96 if mode!='unconditional_latent' else 0,
                    compression_or_quantized_kernel_claim=False, out_of_distribution=out_of_distribution,
                    cfm_diagnostic_note='Conditional endpoint-target regression residual, not true marginal field error.',
                    device=str(device), peak_vram_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0,
                    torch_version=str(torch.__version__), tf32_enabled=False,
                    results=aggregate(rows))
    (args.out/'summary.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
    print('Saved',args.out, flush=True)


if __name__=='__main__':
    main()
