"""Unconditional flow matching at 128 px: the m1_s2445 configuration without any observation.

x_t = (1-t) z + t x, target x - z, condition channels and sigma are zero. Same U-Net, data, optimizer, batch, EMA and
30k updates as the Final02 models. Resumes from latest.pt.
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
from eq2445.train import BatchStream, atomic_checkpoint
from final01.model import ScalableUNet
from .core import implementation_hash, write_json, FULL_MANIFEST_SHA256, exact_arithmetic


def ema_decay(step, target):                   # same warm-up as Final02
    return min(target, (1.+step)/(10.+step))


def cached(root, manifest, size):
    """Final01 in-memory cache: uint8 pixels that reproduce load_rgb bit for bit."""
    from final01.train import CachedDataset
    return CachedDataset(root, manifest, 'train', size)


@torch.no_grad()
def update_ema(ema, model, decay):
    for target, source in zip(ema.parameters(), model.parameters()):
        target.lerp_(source.detach().float(), 1.-decay)
    for target, source in zip(ema.buffers(), model.buffers()):
        target.copy_(source)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    cfg = json.loads(a.config.read_text())
    spec = cfg['recon01']
    if file_hash(cfg['manifest']) != FULL_MANIFEST_SHA256 and not spec.get('smoke'):
        raise ValueError('Unexpected data manifest')
    exact_arithmetic()
    device = torch.device(cfg['device'])
    torch.manual_seed(cfg['seed'])
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(cfg['seed'])
    bf16 = device.type == 'cuda' and cfg['bf16'] and torch.cuda.is_bf16_supported()
    data = (cached if spec['cache'] else lambda r, m, s: ImageDataset(r, m, 'train', s))(cfg['data_root'], cfg['manifest'], cfg['image_size'])
    stream = BatchStream(data, cfg['batch_size'], cfg['seed']+1)
    model = ScalableUNet(cfg['base_channels'], spec['levels']).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'])
    a.out.mkdir(parents=True, exist_ok=True)
    step, source = 0, implementation_hash()
    if (a.out/'latest.pt').exists():
        state = torch.load(a.out/'latest.pt', map_location='cpu', weights_only=True)
        if state['config'] != cfg or state['source_sha256'] != source:
            raise ValueError('Resume needs the same configuration and code')
        model.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer'])
        stream.load_state_dict(state['stream'])
        torch.set_rng_state(state['rng_cpu'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['rng_cuda'])
        step = state['step']
    if step >= cfg['max_steps']:
        return
    write_json(a.out/'config.json', cfg)
    write_json(a.out/('environment_%06d.json' % step), dict(
        python=platform.python_version(), torch=str(torch.__version__), bf16=bf16, training_images=len(data), source_sha256=source,
        parameters=sum(q.numel() for q in model.parameters()), gpu=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu'))

    def save(path):
        atomic_checkpoint(path, dict(model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(), config=cfg,
                                     step=step, stream=stream.state_dict(), source_sha256=source, rng_cpu=torch.get_rng_state(),
                                     rng_cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else []))
    model.train()
    with (a.out/'train.jsonl').open('a') as log:
        while step < cfg['max_steps']:
            tick = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            total = 0.
            for _ in range(cfg['accumulation']):
                clean = stream.next().to(device)
                z = torch.randn_like(clean)
                t = torch.rand(clean.shape[0], device=device)
                s = t[:, None, None, None]
                context = torch.autocast(device_type='cuda', dtype=torch.bfloat16) if bf16 else nullcontext()
                with context:
                    prediction = model((1-s)*z+s*clean, t, torch.zeros_like(clean), torch.zeros_like(t))
                    loss = (prediction.float()-(clean-z)).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite loss')
                (loss/cfg['accumulation']).backward()
                total += loss.item()/cfg['accumulation']
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            update_ema(ema, model, ema_decay(step, spec['ema_decay']))
            step += 1
            row = dict(step=step, loss=total, seconds=time.monotonic()-tick)
            log.write(json.dumps(row)+'\n')
            log.flush()
            if step % 500 == 0 or step == 1:
                print(json.dumps(row), flush=True)
            if step in spec['keep_steps']:
                save(a.out/('step_%06d.pt' % step))
            if step % cfg['checkpoint_every'] == 0 or step == cfg['max_steps']:
                save(a.out/'latest.pt')


if __name__ == '__main__':
    main()
