"""Grouped, paired evaluation of training progress, solvers and code sensitivity."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics
import time
import numpy as np
import torch
from eq2445.data import ImageDataset,file_hash
from eq2445.evaluate import fixed_noise,save_triplet
from eq2445.metrics import ImageMetrics
from research.evaluate import balanced_records
from .protocol import implementation_hash
from .runtime import load_model,solve,change_code


def aggregate(rows):
    groups=defaultdict(list)
    for row in rows:groups[(row['variant'],row['sigma'])].append(row)
    result=[]
    columns=('psnr','dists','lpips','mse','input_psnr','input_dists','input_lpips','raw_output_mse',
             'sampling_seconds','code_error_mse','decode_change_mse_raw','rms_amplification',
             'code_clipped_fraction','numerical_reference_mse')
    for (variant,sigma),items in sorted(groups.items()):
        record=dict(variant=variant,sigma=sigma,n_images=len(items),scores={})
        for name in columns:
            values=[float(r[name]) for r in items if r.get(name) is not None]
            if not values:continue
            if any(not math.isfinite(v) for v in values):
                if name not in ('psnr','input_psnr') or any(math.isnan(v) or v==-math.inf for v in values):
                    raise ValueError('Invalid metric '+name)
                record['scores'][name]=dict(mean=None,positive_infinity_count=sum(v==math.inf for v in values))
            else:record['scores'][name]=dict(mean=statistics.mean(values),std=statistics.stdev(values) if len(values)>1 else 0.)
        result.append(record)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--psnr-only',action='store_true')
    args=parser.parse_args();spec=json.loads(args.spec.read_text());device=torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model,state=load_model(args.checkpoint,device);cfg=state['config']
    if file_hash(cfg['manifest'])!=state['manifest_sha256']:raise ValueError('Dataset manifest changed')
    dataset=ImageDataset(cfg['data_root'],cfg['manifest'],'val',cfg['image_size'])
    dataset.records=balanced_records(dataset.records,spec['limit']) if spec['balanced'] else dataset.records[:spec['limit']]
    if len(dataset)!=spec['limit']:raise ValueError('Insufficient validation images')
    mode=cfg.get('research',{}).get('mode','conditional_latent')
    tau=cfg.get('followup04',{}).get('source_jitter',0.)
    if mode=='unconditional_latent' and spec['family']!='code_sensitivity':raise ValueError('Unconditional samples are not paired denoising')
    if spec['family']=='code_sensitivity' and spec['variants'][0].get('kind')!='float':raise ValueError('Unperturbed code must be evaluated first')
    metrics=ImageMetrics(device,perceptual=not args.psnr_only,lpips=not args.psnr_only)
    args.out.mkdir(parents=True,exist_ok=False);(args.out/'examples').mkdir()
    rows=[];images_for_selection=[]
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
    def sync():
        if device.type=='cuda':torch.cuda.synchronize()
    with torch.inference_mode():
        for index in range(len(dataset)):
            array,sample_id=dataset[index];clean=torch.from_numpy(array)[None].to(device)
            target=(clean+1)/2
            for sigma in spec['sigmas']:
                cached=[];code=None;encode_calls=0;encode_seconds=0.;baseline_decoded=None
                for vid,variant in enumerate(spec['variants']):
                    obs_seed=variant.get('observation_seed',0);latent_seed=variant.get('latent_seed',0)
                    observed=clean+sigma*fixed_noise(clean.shape,sample_id,'observation',obs_seed).to(device)
                    latent=fixed_noise(clean.shape,sample_id,'latent',latent_seed).to(device)
                    condition=torch.zeros_like(clean) if mode=='unconditional_latent' else observed
                    model_sigma=0. if mode=='unconditional_latent' else sigma
                    source=observed+tau*latent if mode=='conditional_observed' else latent
                    details=dict(code_error_mse=None,code_clipped_fraction=None,code_range_radius=None,
                                 scale_side_information_bits=0,nominal_code_bpp=None)
                    if index==0 and vid==0:
                        model(source,.5,condition,model_sigma)
                    sync();tick=time.perf_counter()
                    if spec['family']=='code_sensitivity':
                        diagnostic=spec['diagnostic_solver']
                        if code is None:
                            code,encode_calls=solve(model,clean,condition,model_sigma,diagnostic['method'],diagnostic['ode_steps'],reverse=True)
                            sync();encode_seconds=time.perf_counter()-tick
                        source,details=change_code(code,variant,sample_id)
                        predicted,decode_calls=solve(model,source,condition,model_sigma,diagnostic['method'],diagnostic['ode_steps'])
                        method,ode_steps,grid=diagnostic['method'],diagnostic['ode_steps'],'uniform'
                    else:
                        method,ode_steps,grid=variant['method'],variant['ode_steps'],variant['grid']
                        predicted,decode_calls=solve(model,source,condition,model_sigma,method,ode_steps,grid)
                    sync();elapsed=time.perf_counter()-tick
                    if spec['family']=='code_sensitivity' and baseline_decoded is None:baseline_decoded=predicted.clone()
                    change=float((predicted.double()-baseline_decoded.double()).square().mean()) if baseline_decoded is not None else None
                    error=details['code_error_mse']
                    prediction01=(predicted.float().clamp(-1,1)+1)/2
                    scores=metrics(target,prediction01);input_scores=metrics(target,(observed.clamp(-1,1)+1)/2)
                    record=dict(image=sample_id,variant=variant['id'],sigma=sigma,model_sigma=model_sigma,
                                optimizer_updates=state['step'],training_seed=cfg['seed'],observation_seed=obs_seed,latent_seed=latent_seed,
                                method=method,ode_steps=ode_steps,grid=grid,nfe_decode=decode_calls,
                                nfe_encode=encode_calls if vid==0 else 0,
                                nfe_total=decode_calls+(encode_calls if vid==0 else 0),
                                sampling_seconds=elapsed,encode_seconds=encode_seconds if vid==0 else 0.,
                                mse=float((target-prediction01).double().square().mean()),
                                raw_output_mse=float((clean-predicted).double().square().mean()),
                                output_clipped_fraction=float((predicted.abs()>1).float().mean()),
                                decode_change_mse_raw=change,
                                code_rms=float(code.double().square().mean().sqrt()) if code is not None else None,
                                rms_amplification=math.sqrt(change/error) if error is not None and error>0 else None,
                                numerical_reference_mse=None,**details)
                    for name in scores:record[name]=scores[name][0];record['input_'+name]=input_scores[name][0]
                    cached.append((record,predicted))
                    keep_view=(spec['family']=='code_sensitivity' and variant['id'] in
                               ('float','clip_r2','clip_r6','q8_r6','q12_r6','q16_r6','q8_maxabs','noise_0.001_s0'))
                    keep_view |= spec['family']=='numerical' and variant['id'] in ('e400','e3200','rk4_1600')
                    keep_view |= spec['family']=='generation' and (variant['id']=='e32' or variant['id']=='e8' and sigma in (.05,.2))
                    keep_view |= spec['family']=='generation' and sigma==.05 and variant['id'] in ('e8_obs1','e8_latent1')
                    if keep_view:images_for_selection.append((record,clean.cpu(),observed.cpu(),predicted.cpu(),index))
                if spec['family']=='numerical':
                    reference=next(p for r,p in cached if r['variant']=='rk4_1600')
                    for record,prediction in cached:record['numerical_reference_mse']=float((prediction.double()-reference.double()).square().mean())
                rows.extend(r for r,_ in cached)
            if (index+1)%10==0:print('Evaluated %d/%d'%(index+1,len(dataset)),flush=True)
    # Save class representatives and explicit regressions, with deterministic IDs.
    groups=defaultdict(list)
    for item in images_for_selection:groups[(item[0]['variant'],item[0]['sigma'])].append(item)
    selection=[]
    for group in groups.values():
        chosen={};seen=set()
        for item in group:
            category=Path(item[0]['image']).parent.as_posix()
            if category not in seen:chosen[item[4]]='first_image_per_class';seen.add(category)
        if not args.psnr_only:
            for metric in ('dists','lpips'):
                for item in sorted(group,key=lambda i:i[0][metric]-i[0]['input_'+metric],reverse=True)[:2]:
                    chosen.setdefault(item[4],'largest_'+metric+'_change_vs_input')
        for row,clean,observed,predicted,index in group:
            if index in chosen:
                name='%04d_sigma_%s_%s.png'%(index,row['sigma'],row['variant'])
                save_triplet(args.out/'examples'/name,clean,observed,predicted)
                selection.append(dict(path='examples/'+name,image=row['image'],reason=chosen[index],variant=row['variant'],sigma=row['sigma']))
    with (args.out/'per_image.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    meta=dict(spec=spec,checkpoint_sha256=file_hash(args.checkpoint),optimizer_updates=state['step'],training_seed=cfg['seed'],
              model_source_sha256=state['source_sha256'],evaluation_source_sha256=implementation_hash(),manifest_sha256=state['manifest_sha256'],
              split='val',image_size=cfg['image_size'],images=[r['path'] for r in dataset.records],mode=mode,initial_jitter=tau,
              metrics='debug_psnr_only' if args.psnr_only else 'psnr_dists_lpips_alex',
              zero_observation_trained=cfg.get('research',{}).get('zero_probability',0)>0,
              unseen_zero_warning=0. in spec['sigmas'] and cfg.get('research',{}).get('zero_probability',0)==0,
              encoder_consumes_original=spec['family']=='code_sensitivity',condition_side_information_required=mode!='unconditional_latent',
              condition_float32_nominal_bpp=0 if mode=='unconditional_latent' else 96,
              encode_reused_across_code_variants=spec['family']=='code_sensitivity',network_warmup_excluded=True,
              numerical_reference='Finite classical RK4 1600; not an exact ODE solution' if spec['family']=='numerical' else None,
              peak_vram_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0,results=aggregate(rows))
    (args.out/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    (args.out/'example_selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    print('Saved',args.out,flush=True)


if __name__=='__main__':main()
