"""One command: environment/tests, training, evaluation and a shareable result ZIP."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .bundle_results import bundle


PROJECT = Path(__file__).resolve().parents[1]


def config_for_run(args):
    """Keep every saved training setting when extending a checkpointed run."""
    if args.resume:
        checkpoint = args.resume.resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError('Resume checkpoint missing: ' + str(checkpoint))
        config_path = checkpoint.parent/'config.json'
    elif args.smoke:
        config_path = PROJECT/('configs/smoke_%s.json' % args.smoke_device)
    else:
        config_path = args.config.resolve() if args.config else PROJECT/'configs/pilot64.json'
    config = json.loads(config_path.read_text())
    if not args.resume and not args.smoke:
        config.update(data_root=str(args.data_root.resolve()), manifest=str(args.manifest.resolve()))
    if args.max_steps is not None:
        if args.max_steps < 1:
            raise ValueError('--max-steps must be positive')
        config['max_steps'] = args.max_steps
    return config


def execute(command, log):
    print('$ ' + ' '.join(command), flush=True)
    log.write('$ ' + ' '.join(command) + '\n')
    log.flush()
    process = subprocess.Popen(command, cwd=PROJECT, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
    finally:
        process.stdout.close()
    if code:
        raise subprocess.CalledProcessError(code, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='New run directory; never overwritten')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--config', type=Path, help='Default: configs/pilot64.json')
    parser.add_argument('--resume', type=Path, help='Continue a checkpoint using its saved config')
    parser.add_argument('--max-steps', type=int, help='Total target optimizer steps, required with --resume')
    parser.add_argument('--eval-limit', type=int, default=8, help='Real-data validation images; use 200 for the full split')
    parser.add_argument('--save-examples', type=int, default=8)
    parser.add_argument('--smoke', action='store_true', help='Synthetic end-to-end check; no pretrained metrics')
    parser.add_argument('--smoke-device', choices=['cpu', 'cuda'], default='cpu',
                        help='With --smoke: CPU 3-step or CUDA 64x64 10-step check')
    parser.add_argument('--lpips', action='store_true', help='Optional extra metric for a real-data pilot')
    args = parser.parse_args()
    if not args.smoke and not args.resume and (args.data_root is None or args.manifest is None):
        parser.error('Real-data pilot requires --data-root and --manifest')
    if args.resume and (args.smoke or args.config or args.data_root or args.manifest):
        parser.error('--resume uses its saved training/data config; omit --smoke/--config/--data-root/--manifest')
    if args.resume and args.max_steps is None:
        parser.error('--resume requires --max-steps (total target steps)')
    if args.eval_limit < 1 or args.save_examples < 0:
        parser.error('--eval-limit must be positive; --save-examples must be nonnegative')
    if args.smoke and args.lpips:
        parser.error('Use --lpips with a real-data pilot, not the tiny smoke test')
    if not args.smoke and args.smoke_device != 'cpu':
        parser.error('--smoke-device is only for --smoke')
    run = args.out.resolve()
    archive = run.with_name(run.name + '_results.zip')
    if archive.exists():
        parser.error('Result ZIP already exists; choose a new --out')
    config = config_for_run(args)
    run.mkdir(parents=True, exist_ok=False)
    # Use PyTorch's default cache (or the user's TORCH_HOME), including preflight downloads.
    os.environ.setdefault('MPLCONFIGDIR', str(PROJECT/'.cache/matplotlib'))
    os.environ.setdefault('PYTHONUNBUFFERED', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    mode = 'synthetic_smoke' if args.smoke else 'resumed_real_data_run' if args.resume else 'real_data_pilot'
    status = dict(state='running', mode=mode,
                  device=config['device'], started_utc=datetime.now(timezone.utc).isoformat(), completed_stages=[])
    status_file = run/'run_status.json'

    def save_status():
        status_file.write_text(json.dumps(status, indent=2))

    save_status()
    code = 1
    with (run/'console.log').open('w', buffering=1) as log:
        def stage(name, *arguments):
            status['current_stage'] = name
            save_status()
            execute([sys.executable, '-u', '-m', *map(str, arguments)], log)
            status['completed_stages'].append(name)
            save_status()

        try:
            shutil.copytree(PROJECT/'eq2445', run/'source/eq2445',
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            if args.resume:
                (run/'resume.json').write_text(json.dumps(dict(
                    checkpoint=str(args.resume.resolve()),
                    checkpoint_sha256=hashlib.sha256(args.resume.read_bytes()).hexdigest(),
                    reference_evaluation='reference_val',
                ), indent=2))
            if shutil.which('git'):
                revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=PROJECT,
                                          capture_output=True, text=True)
                if revision.returncode == 0:
                    (run/'git_commit.txt').write_text(revision.stdout)
            frozen = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True)
            (run/'packages.txt').write_text(frozen.stdout if frozen.returncode == 0 else frozen.stderr)
            if args.smoke:
                images, manifest = run/'synthetic_images', run/'synthetic_splits.json'
                stage('synthetic_data', 'scripts.make_smoke_data', '--out', images, '--count', '24')
                stage('synthetic_split', 'scripts.prepare_data', '--root', images, '--output', manifest)
                config.update(data_root=str(images), manifest=str(manifest))
            local_config = run/'config.json'
            local_config.write_text(json.dumps(config, indent=2))
            stage('dependencies', 'scripts.check_dependencies', '--output', run/'dependencies.json')
            options = ['--cpu'] if config['device'] == 'cpu' else []
            if not args.smoke:
                options.append('--metrics')
                if args.lpips:
                    options.append('--lpips')
            stage('preflight', 'scripts.preflight', '--output', run/'preflight.json', *options)
            stage('tests', 'scripts.run_tests', '--require-runtime')
            resume_options = ['--resume', args.resume.resolve()] if args.resume else []
            stage('training', 'eq2445.train', '--config', local_config, '--out', run/'train', *resume_options)
            options = ['--psnr-only'] if args.smoke else ['--lpips'] if args.lpips else []
            if args.resume:
                stage('reference_evaluation', 'eq2445.evaluate', '--checkpoint', args.resume.resolve(),
                      '--out', run/'reference_val', '--split', 'val', '--device', config['device'],
                      '--limit', args.eval_limit, '--save-examples', '0', '--steps', '32', '--sigmas', '.2', *options)
                stage('reference_summary', 'scripts.summarize', '--evaluation', run/'reference_val')
            eval_limit = 2 if args.smoke else args.eval_limit
            stage('evaluation', 'eq2445.evaluate', '--checkpoint', run/'train/latest.pt',
                  '--out', run/'val', '--split', 'val', '--device', config['device'],
                  '--limit', eval_limit, '--save-examples', min(args.save_examples, eval_limit),
                  '--steps', ('8' if config['device'] == 'cuda' else '2') if args.smoke else '32',
                  '--sigmas', '.2', *options)
            stage('summary', 'scripts.summarize', '--evaluation', run/'val')
            status['state'] = 'completed'
            code = 0
        except KeyboardInterrupt:
            status.update(state='interrupted', error='Interrupted by user; last completed checkpoint is preserved')
            code = 130
        except Exception as exc:
            status.update(state='failed', error=str(exc))
            print('Run failed: ' + str(exc), file=sys.stderr)
            log.write('Run failed: ' + str(exc) + '\n')
        finally:
            status['finished_utc'] = datetime.now(timezone.utc).isoformat()
            save_status()
    try:
        print('Share this ZIP: ' + str(bundle(run, archive)), flush=True)
    except Exception as exc:
        print('Could not bundle results: ' + str(exc), file=sys.stderr)
        return code or 1
    return code


if __name__ == '__main__':
    sys.exit(main())
