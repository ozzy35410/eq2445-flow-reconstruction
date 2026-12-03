"""Report environment readiness without installing packages or starting training."""
import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cpu', action='store_true', help='Check CPU debugging environment instead of CUDA')
    parser.add_argument('--metrics', action='store_true', help='Load pretrained metrics; first use may download weights')
    parser.add_argument('--lpips', action='store_true', help='Also load optional LPIPS weights with --metrics')
    args = parser.parse_args()
    report = dict(python=platform.python_version(), cwd=str(Path.cwd()),
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', '(not set)'),
                  disk_free_bytes=shutil.disk_usage('.').free, packages={}, errors=[])
    if sys.version_info < (3, 9):
        report['errors'].append('flow_matching requires Python >=3.9; Python 3.11 is recommended for this project')
    for name in ['torch', 'torchvision', 'flow_matching', 'numpy', 'PIL', 'DISTS_pytorch', 'lpips']:
        try:
            module = importlib.import_module(name)
            report['packages'][name] = str(getattr(module, '__version__', 'installed'))
        except Exception as exc:
            report['packages'][name] = None
            # LPIPS is optional for the first experiment.
            if name != 'lpips':
                report['errors'].append(name + ': ' + str(exc))
    if report['packages']['torch']:
        import torch
        version = tuple(int(part) for part in torch.__version__.split('+')[0].split('.')[:2])
        if version < (2, 1):
            report['errors'].append('PyTorch >=2.1 required')
        report['cuda_available'] = torch.cuda.is_available()
        if torch.cuda.is_available():
            report['gpu'] = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info(0)
            report['gpu_memory_bytes'] = dict(free=free, total=total)
            report['bf16_supported'] = torch.cuda.is_bf16_supported()
        elif not args.cpu:
            report['errors'].append('CUDA is unavailable')
        if args.metrics:
            try:
                from eq2445.metrics import ImageMetrics
                device = 'cpu' if args.cpu else 'cuda'
                metrics = ImageMetrics(device, perceptual=True, lpips=args.lpips)
                generator = torch.Generator().manual_seed(2445)
                image = torch.rand((2, 3, 64, 64), generator=generator).to(device)
                scores = metrics(image, image)
                report['identity_distances'] = {k:v for k,v in scores.items() if k != 'psnr'}
                for key in ['dists', 'lpips']:
                    if key in scores and any(not abs(value) < 1e-4 for value in scores[key]):
                        report['errors'].append(key + ' identity distance failed')
            except Exception as exc:
                report['errors'].append('Metric initialization: ' + str(exc))
    report['ready'] = not report['errors']
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n')
    print(text)
    return 0 if report['ready'] else 1


if __name__ == '__main__':
    sys.exit(main())

