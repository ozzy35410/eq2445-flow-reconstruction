"""One resumable, sequential GPU campaign; all results returned in one ZIP."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time

from scripts.run_campaign import checkpoint_info, run_command, BudgetReached, sha256, write_json, preserve_partial, source_hash
from .protocol import ROOT, make_jobs, research_hash, nfe
from .report import build_report, package_results


def validate_output(job, plan):
    if job['kind']=='train':
        info=checkpoint_info(job['checkpoint'])
        if info['step']!=job['target'] or info['config']!=job['config'] or info['source_sha256']!=plan['research_source_sha256']:
            raise ValueError('Research training checkpoint changed')
        if info['manifest_sha256']!=plan['manifest_sha256']:
            raise ValueError('Training data changed')
        return dict(checkpoint_sha256=sha256(job['checkpoint']))
    import csv
    folder=Path(job['output'])
    meta=json.loads((folder/'summary.json').read_text())
    if (meta['case']!=job['case'] or meta['checkpoint_sha256']!=sha256(job['checkpoint']) or
        meta['research_source_sha256']!=plan['research_source_sha256'] or meta['split']!='val' or
        meta['manifest_sha256']!=plan['manifest_sha256'] or meta['metrics']!='psnr_dists_lpips_alex'):
        raise ValueError('Evaluation source, checkpoint, data or protocol changed')
    if len(meta['images'])!=job['case']['limit'] or len(set(meta['images']))!=len(meta['images']) or not set(meta['images']).issubset(plan['validation_images']):
        raise ValueError('Evaluation image identities changed')
    with (folder/'per_image.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    expected={(image,sigma) for image in meta['images'] for sigma in job['case']['sigmas']}
    if job['case']['family']!='calibration':
        pairs=[(r['image'],float(r['sigma'])) for r in rows]
        if len(pairs)!=len(expected) or set(pairs)!=expected:
            raise ValueError('Incomplete or duplicated image/noise observations')
    else:
        controls={'identity','gaussian_0.01','gaussian_0.05','gaussian_0.1','gaussian_0.2','gaussian_0.4',
                  'gaussian_blur_0.5','gaussian_blur_1.0','gaussian_blur_2.0','shift_right_1_pixel',
                  'rgb_8bit_roundtrip','jpeg_quality_95','jpeg_quality_50'}
        keys=[(r['image'],r['distortion']) for r in rows]
        if len(keys)!=len(meta['images'])*len(controls) or set(keys)!={(i,c) for i in meta['images'] for c in controls}:
            raise ValueError('Incomplete metric calibration')
    for row in rows:
        for metric in ('dists','lpips','input_dists','input_lpips','mse','raw_output_mse'):
            if not math.isfinite(float(row[metric])):
                raise ValueError('Nonfinite metric '+metric)
        for metric in ('psnr','input_psnr'):
            value=float(row[metric])
            if math.isnan(value) or value==-math.inf:
                raise ValueError('Invalid PSNR')
        expected_nfe=0 if job['case']['family']=='calibration' else nfe(job['case']['method'],job['case']['steps'])
        if int(row['nfe_decode'])!=expected_nfe or int(row['nfe_encode'])!=(expected_nfe if job['case']['family']=='roundtrip' else 0):
            raise ValueError('Measured NFE differs from plan')
    result=dict(summary_sha256=sha256(folder/'summary.json'),csv_sha256=sha256(folder/'per_image.csv'))
    if job['case'].get('keep_float'):
        result['outputs_float32_sha256']=sha256(folder/'outputs_float32.npy')
        if result['outputs_float32_sha256']!=meta['outputs_float32_sha256']:
            raise ValueError('Float prediction cache changed')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--long-checkpoint',type=Path,default=Path('runs/eq2445_batch01/training/long_10000/latest.pt'))
    parser.add_argument('--short-checkpoint',type=Path,default=Path('runs/imagenette_2000_02/train/latest.pt'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stage',choices=['diagnostics','paths','all'],default='diagnostics')
    parser.add_argument('--max-minutes',type=float,default=120.)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--dry-run',action='store_true',help='Print plan without loading torch/checkpoints or running GPU work')
    args=parser.parse_args()
    if not math.isfinite(args.max_minutes) or args.max_minutes<=0:
        parser.error('max-minutes must be positive and finite')
    if args.dry_run:
        config=json.loads((ROOT/'configs/baseline64.json').read_text())
    else:
        info=checkpoint_info(args.long_checkpoint)
        short=checkpoint_info(args.short_checkpoint)
        if info['step']!=10000 or short['step']!=2000 or info['manifest_sha256']!=short['manifest_sha256'] or 'research' in info['config']:
            raise ValueError('Use the original matched 10000/2000-step checkpoints')
        if info['source_sha256']!=source_hash() or short['source_sha256']!=source_hash() or 'research' in short['config']:
            raise ValueError('Archived checkpoint implementation changed')
        for key in ('seed','data_root','manifest','image_size','base_channels','sigma_min','sigma_max',
                    'bf16','batch_size','accumulation','learning_rate'):
            if info['config'].get(key)!=short['config'].get(key):
                raise ValueError('The archived training protocols differ: '+key)
        config=info['config']
        if config['image_size']!=64:
            raise ValueError('This campaign keeps the original 64-pixel resolution')
    jobs=make_jobs(args.long_checkpoint.resolve(),args.short_checkpoint.resolve(),config,args.out.resolve(),args.stage)
    if args.dry_run:
        print(json.dumps(dict(stage=args.stage,jobs=jobs),indent=2));return 0
    manifest=json.loads(Path(config['manifest']).read_text())
    validation=[r['path'] for r in manifest['images'] if r['split']=='val']
    if len(validation)!=200 or sha256(config['manifest'])!=info['manifest_sha256']:
        raise ValueError('Original 200-image validation protocol changed')
    root=args.out.resolve()
    plan=dict(version=1,stage=args.stage,jobs=jobs,manifest_sha256=info['manifest_sha256'],
              validation_images=validation,research_source_sha256=research_hash(),
              long_checkpoint_sha256=sha256(args.long_checkpoint),short_checkpoint_sha256=sha256(args.short_checkpoint))
    if args.resume:
        if json.loads((root/'plan.json').read_text())!=plan:
            raise ValueError('Resume requires the same source/data/checkpoints/output/stage')
        state=json.loads((root/'campaign_status.json').read_text())
    else:
        if root.with_name(root.name+'_results.zip').exists():
            raise FileExistsError('Result archive already exists; choose another output')
        root.mkdir(parents=True,exist_ok=False)
        (root/'configs').mkdir()
        state=dict(state='running',jobs={},started_utc=datetime.now(timezone.utc).isoformat())
        write_json(root/'plan.json',plan)
        for name in ('eq2445','research','scripts'):
            shutil.copytree(ROOT/name,root/'source'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    lock=(root/'.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.setdefault('OMP_NUM_THREADS','2')
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
    deadline=time.monotonic()+args.max_minutes*60
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    state['state']='running'
    write_json(root/'campaign_status.json',state)
    try:
        with (root/'console.log').open('a',buffering=1) as log:
            for module,extra in [('scripts.check_dependencies',['--output',str(root/'dependencies.json')]),
                                 ('scripts.preflight',['--metrics','--lpips','--output',str(root/'preflight.json')]),
                                 ('scripts.run_tests',['--require-runtime'])]:
                run_command([sys.executable,'-u','-m',module]+extra,log,deadline)
            packages=json.loads((root/'dependencies.json').read_text())['packages']
            if state.get('dependency_packages',packages)!=packages:
                raise ValueError('Dependency versions changed during the campaign')
            state['dependency_packages']=packages
            for index,job in enumerate(jobs,1):
                if time.monotonic()>=deadline:
                    raise BudgetReached('Campaign time budget reached')
                if state['jobs'].get(job['id'],{}).get('state')=='completed':
                    try:
                        if validate_output(job,plan)!=state['jobs'][job['id']]['outputs']:
                            raise ValueError('Completed outputs changed: '+job['id'])
                    except Exception as exc:
                        state['jobs'][job['id']]=dict(state='invalid',error=str(exc))
                        write_json(root/'campaign_status.json',state)
                        raise
                    continue
                print('[%d/%d] %s'%(index,len(jobs),job['id']),flush=True)
                state['jobs'][job['id']]=dict(state='running')
                write_json(root/'campaign_status.json',state)
                try:
                    if job['kind']=='train':
                        path=root/'configs'/(job['id']+'.json');write_json(path,job['config'])
                        latest=Path(job['output'])/'latest.pt'
                        while not Path(job['checkpoint']).exists():
                            if latest.exists():
                                previous=checkpoint_info(latest)['step']
                                if previous>=job['target']:
                                    raise ValueError('Missing immutable checkpoint snapshot')
                            else:
                                previous=0
                                if Path(job['output']).exists():
                                    preserve_partial(Path(job['output']),root,job['id'])
                            command=[sys.executable,'-u','-m','research.train','--config',str(path),'--out',job['output']]
                            if latest.exists():
                                command+=['--resume',str(latest)]
                            run_command(command,log,deadline)
                            if checkpoint_info(latest)['step']<=previous:
                                raise ValueError('Training failed to advance')
                    else:
                        folder=Path(job['output'])
                        if folder.exists():
                            preserve_partial(folder,root,job['id'])
                        path=root/'configs'/(job['id']+'.json');write_json(path,job['case'])
                        run_command([sys.executable,'-u','-m','research.evaluate','--checkpoint',job['checkpoint'],
                                     '--case',str(path),'--out',job['output']],log,deadline)
                    state['jobs'][job['id']]=dict(state='completed',outputs=validate_output(job,plan))
                except (BudgetReached,KeyboardInterrupt):
                    state['jobs'][job['id']]=dict(state='pending');raise
                except Exception as exc:
                    state['jobs'][job['id']]=dict(state='failed',error=str(exc))
                    print('Failed %s: %s; continuing independent work.'%(job['id'],exc),flush=True)
                write_json(root/'campaign_status.json',state)
            state['state']='completed' if all(v['state']=='completed' for v in state['jobs'].values()) else 'partial_failure'
    except BudgetReached:
        state['state']='budget_reached'
    except KeyboardInterrupt:
        state['state']='interrupted'
    except Exception as exc:
        state.update(state='failed',error=str(exc))
    finally:
        write_json(root/'campaign_status.json',state)
        try:
            build_report(root)
        except Exception as exc:
            (root/'report_error.txt').write_text(str(exc))
        archive=package_results(root)
        print('State:',state['state'],'Share this ZIP:',archive,flush=True)
        lock.close()
    return 0 if state['state']=='completed' else 1


if __name__=='__main__':
    sys.exit(main())
