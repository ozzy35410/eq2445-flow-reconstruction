"""Final02 training: the archived optimizer loop plus an EMA copy of the weights and fixed keep steps.

The optimization trajectory is the archived one (AdamW, constant learning rate, gradient clipping 1.0, BF16
autocast, same batch stream and RNG order); the EMA copy is updated after each optimizer step and never feeds
back into training. Resume restores model, EMA, optimizer, batch order and RNG states exactly.
"""
import argparse
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import platform
import time

import torch

from eq2445.data import ImageDataset, file_hash
from eq2445.train import BatchStream, validate_config, atomic_checkpoint
from final01.model import ScalableUNet
from final01.runtime import training_pair, check_objective
from final01.train import CachedDataset
from .protocol import implementation_hash, ema_decay

KEYS = {'objective', 'levels', 'zero_probability', 'cache', 'ema_decay', 'keep_steps'}


def check_config(cfg):
    validate_config(dict(cfg, keep_every=1))
    spec = cfg['final02']
    if set(spec) != KEYS:
        raise ValueError('Unexpected Final02 training keys')
    check_objective(spec['objective'])
    if not 0 < spec['ema_decay'] < 1 or not 0 <= spec['zero_probability'] < 1:
        raise ValueError('Invalid EMA decay or clean-mixture probability')
    keeps = spec['keep_steps']
    if keeps != sorted(set(keeps)) or keeps[-1] != cfg['max_steps'] or keeps[0] <= 0:
        raise ValueError('keep_steps must increase and end at max_steps')
    if any(k in cfg for k in ('keep_every', 'research', 'final01', 'followup04', 'followup05', 'followup06')):
        raise ValueError('Mixed training configuration')
    return spec


@torch.no_grad()
def update_ema(ema, model, decay):
    for target, source in zip(ema.parameters(), model.parameters()):
        target.lerp_(source.detach().float(), 1.-decay)
    for target, source in zip(ema.buffers(), model.buffers()):
        target.copy_(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    spec = check_config(config)
    device = torch.device(config['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Run on the assigned GPU; use a CPU smoke config for debugging.')
    use_bf16 = device.type == 'cuda' and config['bf16'] and torch.cuda.is_bf16_supported()
    torch.manual_seed(config['seed'])
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(config['seed'])
    data = (CachedDataset if spec['cache'] else ImageDataset)(config['data_root'], config['manifest'], 'train', config['image_size'])
    stream = BatchStream(data, config['batch_size'], config['seed']+1)
    manifest_hash = file_hash(config['manifest'])
    source_hash = implementation_hash()
    model = ScalableUNet(config['base_channels'], spec['levels']).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)      # no extra RNG draws: same trajectory as the archived loop
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'])
    step = 0
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=True)
        mutable = {'max_seconds'}
        if {k: v for k, v in config.items() if k not in mutable} != {k: v for k, v in state['config'].items() if k not in mutable}:
            raise ValueError('Resume config changed beyond max_seconds')
        if state['manifest_sha256'] != manifest_hash or state['source_sha256'] != source_hash:
            raise ValueError('Manifest or implementation changed since checkpoint')
        model.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer'])
        stream.load_state_dict(state['stream'])
        torch.set_rng_state(state['rng_cpu'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['rng_cuda'])
        step = state['step']
    if step >= config['max_steps']:
        raise ValueError('Training already complete')
    args.out.mkdir(parents=True, exist_ok=bool(args.resume))
    if not args.resume and any(args.out.iterdir()):
        raise ValueError('Output directory must be empty')
    (args.out/'config.json').write_text(json.dumps(config, indent=2))
    environment = dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                       device=str(device), bf16=use_bf16, parameters=sum(p.numel() for p in model.parameters()),
                       manifest_sha256=manifest_hash, source_sha256=source_hash, training_images=len(data))
    if device.type == 'cuda':
        environment['gpu'] = torch.cuda.get_device_name()
        torch.cuda.reset_peak_memory_stats()
    (args.out/('environment_step_%06d.json' % step)).write_text(json.dumps(environment, indent=2))
    print(json.dumps(environment), flush=True)
    model.train()
    started = time.monotonic()
    first = step

    def save(path):
        atomic_checkpoint(path, dict(
            model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(), config=config, step=step,
            manifest_sha256=manifest_hash, stream=stream.state_dict(), source_sha256=source_hash,
            rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else []))
        if path.name == 'latest.pt':           # lets the controller read progress without loading torch
            marker = path.with_name('latest.tmp')
            marker.write_text(json.dumps(dict(step=step, max_steps=config['max_steps'])))
            marker.replace(path.with_name('latest.json'))

    with (args.out/'train.jsonl').open('a') as log:
        while step < config['max_steps']:
            tick = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            total = 0.
            for _ in range(config['accumulation']):
                clean = stream.next().to(device)
                path, condition, sigma = training_pair(clean, config['sigma_min'], config['sigma_max'], spec)
                context = torch.autocast(device_type='cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext()
                with context:
                    prediction = model(path.x_t, path.t, condition, sigma)
                    loss = (prediction.float()-path.dx_t.float()).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite loss; latest completed checkpoint is unchanged')
                (loss/config['accumulation']).backward()
                total += loss.item()/config['accumulation']
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            update_ema(ema, model, ema_decay(step, spec['ema_decay']))
            step += 1
            if device.type == 'cuda':
                torch.cuda.synchronize()
            row = dict(step=step, loss=total, seconds=time.monotonic()-tick,
                       peak_vram_bytes=torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0)
            log.write(json.dumps(row)+'\n')
            log.flush()
            if step == first+1 or step % 100 == 0:
                print(json.dumps(row), flush=True)
            if step in spec['keep_steps']:
                save(args.out/('step_%06d.pt' % step))
            if step % config['checkpoint_every'] == 0 or step == config['max_steps']:
                save(args.out/'latest.pt')
            if time.monotonic()-started >= config['max_seconds']:
                print('Runtime budget reached; saving completed optimizer step.', flush=True)
                break
    save(args.out/'latest.pt')
    print('Saved step %d to %s' % (step, args.out/'latest.pt'), flush=True)


if __name__ == '__main__':
    main()
