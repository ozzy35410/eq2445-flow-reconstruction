"""Single-device training with bounded runtime and resumable optimizer/RNG/data order."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import platform
import time

import torch

from .data import ImageDataset, file_hash
from .flow import training_pair
from .model import ConditionalUNet


def source_fingerprint():
    """Identify the exact implementation used for a checkpoint."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class BatchStream:
    def __init__(self, dataset, batch_size, seed):
        self.dataset, self.batch_size = dataset, batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(len(dataset), generator=self.generator)
        self.cursor = 0

    def next(self):
        indices = []
        while len(indices) < self.batch_size:
            if self.cursor == len(self.order):
                self.order = torch.randperm(len(self.dataset), generator=self.generator)
                self.cursor = 0
            take = min(self.batch_size-len(indices), len(self.order)-self.cursor)
            indices.extend(self.order[self.cursor:self.cursor+take].tolist())
            self.cursor += take
        return torch.stack([torch.from_numpy(self.dataset[i][0]) for i in indices])

    def state_dict(self):
        return dict(order=self.order, cursor=self.cursor, generator=self.generator.get_state())

    def load_state_dict(self, state):
        self.order, self.cursor = state['order'], state['cursor']
        self.generator.set_state(state['generator'])


def validate_config(config):
    for key in ('batch_size', 'accumulation', 'max_steps', 'max_seconds', 'checkpoint_every', 'keep_every'):
        if config[key] <= 0:
            raise ValueError(key + ' must be positive')
    if not (0 < config['sigma_min'] <= config['sigma_max']) or config['learning_rate'] <= 0:
        raise ValueError('Invalid sigma range or learning rate')
    if config['image_size'] < 16 or config['image_size'] % 4:
        raise ValueError('Image size must be >=16 and divisible by four')
    if config['device'] not in ('cpu', 'cuda'):
        raise ValueError('device must be cpu or cuda; select assigned GPU with environment')


def atomic_checkpoint(path, state):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    validate_config(config)
    device = torch.device(config['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Run on the assigned GPU; use a CPU smoke config for debugging.')
    use_bf16 = device.type == 'cuda' and config['bf16'] and torch.cuda.is_bf16_supported()
    torch.manual_seed(config['seed'])
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(config['seed'])
    dataset = ImageDataset(config['data_root'], config['manifest'], 'train', config['image_size'])
    stream = BatchStream(dataset, config['batch_size'], config['seed'] + 1)
    manifest_hash = file_hash(config['manifest'])
    source_hash = source_fingerprint()
    model = ConditionalUNet(config['base_channels']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'])
    step = 0
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=True)
        mutable = {'max_steps', 'max_seconds'}
        if {k: v for k, v in config.items() if k not in mutable} != {k: v for k, v in state['config'].items() if k not in mutable}:
            raise ValueError('Resume config changed beyond max_steps/max_seconds')
        if state['manifest_sha256'] != manifest_hash:
            raise ValueError('Manifest changed since checkpoint')
        if state['source_sha256'] != source_hash:
            raise ValueError('Implementation changed since checkpoint; preserve the old source to resume exactly')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        stream.load_state_dict(state['stream'])
        torch.set_rng_state(state['rng_cpu'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['rng_cuda'])
        step = state['step']
    if step >= config['max_steps']:
        raise ValueError('max_steps must exceed checkpoint step')
    args.out.mkdir(parents=True, exist_ok=bool(args.resume))
    if not args.resume and any(args.out.iterdir()):
        raise ValueError('Output directory must be empty')
    (args.out / 'config.json').write_text(json.dumps(config, indent=2))
    (args.out / 'manifest.json').write_text(Path(config['manifest']).read_text())
    environment = dict(python=platform.python_version(), torch=str(torch.__version__),
                       cuda=torch.version.cuda, device=str(device), bf16=use_bf16,
                       parameters=sum(p.numel() for p in model.parameters()), manifest_sha256=manifest_hash)
    environment['source_sha256'] = source_hash
    if device.type == 'cuda':
        environment['gpu'] = torch.cuda.get_device_name()
        torch.cuda.reset_peak_memory_stats()
    (args.out / ('environment_step_%06d.json' % step)).write_text(json.dumps(environment, indent=2))
    print(json.dumps(environment), flush=True)
    model.train()
    started = time.monotonic()
    invocation_start_step = step

    def save(path):
        atomic_checkpoint(path, dict(
            model=model.state_dict(), optimizer=optimizer.state_dict(), config=config,
            step=step, manifest_sha256=manifest_hash, stream=stream.state_dict(),
            source_sha256=source_hash,
            rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
        ))

    with (args.out / 'train.jsonl').open('a') as log:
        while step < config['max_steps']:
            tick = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            for _ in range(config['accumulation']):
                clean = stream.next().to(device)
                path, condition, sigma = training_pair(clean, config['sigma_min'], config['sigma_max'])
                context = torch.autocast(device_type='cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext()
                with context:
                    prediction = model(path.x_t, path.t, condition, sigma)
                    loss = (prediction.float() - path.dx_t.float()).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite loss; latest completed checkpoint is unchanged')
                (loss / config['accumulation']).backward()
                total_loss += loss.item() / config['accumulation']
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if device.type == 'cuda':
                torch.cuda.synchronize()
            row = dict(step=step, loss=total_loss, seconds=time.monotonic()-tick,
                       peak_vram_bytes=torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0)
            log.write(json.dumps(row) + '\n')
            log.flush()
            if step == invocation_start_step + 1 or step % 10 == 0:
                print(json.dumps(row), flush=True)
            if step % config['checkpoint_every'] == 0:
                save(args.out / 'latest.pt')
            if step % config['keep_every'] == 0:
                save(args.out / ('step_%06d.pt' % step))
            # Time limit is checked after an optimizer step; at most one step overshoot.
            if time.monotonic() - started >= config['max_seconds']:
                print('Runtime budget reached; saving completed optimizer step.', flush=True)
                break
    save(args.out / 'latest.pt')
    print('Saved step %d to %s' % (step, args.out / 'latest.pt'), flush=True)


if __name__ == '__main__':
    main()

