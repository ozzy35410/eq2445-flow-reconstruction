"""Fixed paired evaluation: observed/target/reconstruction, metrics and actual NFE."""
import argparse
import csv
from contextlib import nullcontext
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
from PIL import Image
import torch

from .data import ImageDataset, file_hash
from .flow import reconstruct
from .metrics import ImageMetrics
from .model import ConditionalUNet
from .protocol import stable_seed
from .train import source_fingerprint


def fixed_noise(shape, sample_id, purpose, seed):
    generator = torch.Generator().manual_seed(stable_seed(sample_id, purpose, seed))
    return torch.randn(shape, generator=generator)


def save_triplet(path, clean, observed, prediction):
    images = [((v[0].detach().cpu().float().clamp(-1, 1) + 1)/2).permute(1, 2, 0).numpy() for v in (clean, observed, prediction)]
    panel = np.concatenate(images, axis=1)
    Image.fromarray(np.rint(panel*255).astype(np.uint8)).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data-root', help='Override dataset location when moving to another machine')
    parser.add_argument('--manifest', help='Must match the training manifest hash')
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--limit', type=int, default=200)
    parser.add_argument('--sigmas', nargs='+', type=float, default=[.05, .1, .2, .4])
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--method', choices=['euler', 'midpoint'], default='euler')
    parser.add_argument('--observation-seed', type=int, default=0)
    parser.add_argument('--latent-seed', type=int, default=0)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--lpips', action='store_true')
    parser.add_argument('--psnr-only', action='store_true', help='Debug only: explicitly skip perceptual metrics')
    parser.add_argument('--save-examples', type=int, default=8)
    args = parser.parse_args()
    if args.steps < 1 or args.limit < 1 or args.save_examples < 0:
        raise ValueError('Invalid steps/limit/save-examples')
    if len(set(args.sigmas)) != len(args.sigmas):
        raise ValueError('Duplicate sigma values')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = state['config']
    if state['source_sha256'] != source_fingerprint():
        raise ValueError('Implementation changed since checkpoint; evaluate with its original source')
    if any(not math.isfinite(s) or not config['sigma_min'] <= s <= config['sigma_max'] for s in args.sigmas):
        raise ValueError('Evaluation sigma must be inside the trained range')
    manifest = args.manifest or config['manifest']
    if file_hash(manifest) != state['manifest_sha256']:
        raise ValueError('Evaluation manifest does not match training')
    dataset = ImageDataset(args.data_root or config['data_root'], manifest, args.split, config['image_size'], args.limit)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    model = ConditionalUNet(config['base_channels']).to(device).eval()
    model.load_state_dict(state['model'])
    metrics = ImageMetrics(device, perceptual=not args.psnr_only, lpips=args.lpips)
    use_bf16 = device.type == 'cuda' and config['bf16'] and torch.cuda.is_bf16_supported()
    args.out.mkdir(parents=True, exist_ok=False)
    examples = args.out / 'examples'
    examples.mkdir()
    rows = []
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for index in range(len(dataset)):
            array, sample_id = dataset[index]
            clean = torch.from_numpy(array)[None].to(device)
            noise = fixed_noise(clean.shape, sample_id, 'observation', args.observation_seed).to(device)
            initial = fixed_noise(clean.shape, sample_id, 'latent', args.latent_seed).to(device)
            for sigma in args.sigmas:
                observed = clean + sigma * noise
                context = lambda: torch.autocast(device_type='cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext()
                if index == 0:
                    with context():
                        reconstruct(model, observed, sigma, initial, args.steps, args.method)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                tick = time.perf_counter()
                with context():
                    predicted, nfe = reconstruct(model, observed, sigma, initial, args.steps, args.method)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                seconds = time.perf_counter() - tick
                target01 = (clean + 1)/2
                pred01 = (predicted.float().clamp(-1, 1)+1)/2
                obs01 = (observed.clamp(-1, 1)+1)/2
                scores, baseline = metrics(target01, pred01), metrics(target01, obs01)
                # Fixed conditional-target diagnostic, not true marginal field error.
                flow_errors = []
                for t in (.25, .5, .75):
                    xt = (1-t)*initial + t*clean
                    with context():
                        velocity = model(xt, t, observed, sigma)
                    flow_errors.append((velocity.float() - (clean-initial)).square().mean().item())
                row = dict(image=sample_id, sigma=sigma, observation_seed=args.observation_seed,
                           latent_seed=args.latent_seed, steps=args.steps, method=args.method, nfe=nfe,
                           sampling_seconds=seconds, cfm_target_mse=sum(flow_errors)/len(flow_errors),
                           output_clipped_fraction=((predicted < -1) | (predicted > 1)).float().mean().item(),
                           input_clipped_fraction=((observed < -1) | (observed > 1)).float().mean().item())
                for name in scores:
                    row[name] = scores[name][0]
                    row['input_' + name] = baseline[name][0]
                rows.append(row)
                if index < args.save_examples:
                    save_triplet(examples / ('%04d_sigma_%s.png' % (index, sigma)), clean, observed, predicted)
            if (index+1) % 10 == 0:
                print('Evaluated %d/%d images' % (index+1, len(dataset)), flush=True)
    with (args.out / 'per_image.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregate = {}
    columns = ['psnr', 'input_psnr', 'dists', 'input_dists', 'lpips', 'input_lpips',
               'sampling_seconds', 'cfm_target_mse', 'output_clipped_fraction', 'input_clipped_fraction', 'nfe']
    for sigma in args.sigmas:
        subset = [r for r in rows if r['sigma'] == sigma]
        result = {'n_images': len(subset)}
        for name in columns:
            if name not in subset[0]:
                continue
            values = [r[name] for r in subset]
            if any(not math.isfinite(v) for v in values):
                result[name] = dict(mean=None, std=None, nonfinite_count=sum(not math.isfinite(v) for v in values))
            else:
                result[name] = dict(mean=statistics.mean(values), std=statistics.stdev(values) if len(values)>1 else 0.)
        aggregate[str(sigma)] = result
    metadata = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=file_hash(args.checkpoint),
                    checkpoint_step=state['step'], manifest_sha256=state['manifest_sha256'], split=args.split,
                    source_sha256=state['source_sha256'],
                    image_size=config['image_size'], metric_mode='debug_psnr_only' if args.psnr_only else 'psnr_dists',
                    lpips=args.lpips, aggregation='per-image arithmetic mean; std is not a confidence interval',
                    example_order='clean | observed | reconstructed', observation_seed=args.observation_seed,
                    latent_seed=args.latent_seed, method=args.method, steps=args.steps, bf16=use_bf16,
                    device=str(device), torch=str(torch.__version__),
                    peak_vram_bytes=torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0,
                    results=aggregate)
    (args.out / 'summary.json').write_text(json.dumps(metadata, indent=2, allow_nan=False))
    print(json.dumps(metadata, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
