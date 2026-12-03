"""Paired native-resolution evaluation of direct and latent-flow restoration."""
import argparse
import csv
import json
from pathlib import Path
import time
import torch
from eq2445.data import ImageDataset,file_hash,read_manifest
from eq2445.evaluate import fixed_noise,save_triplet
from eq2445.metrics import ImageMetrics
from research.evaluate import balanced_records
from .protocol import aggregate,implementation_hash,validation_signature
from .runtime import load_model,predict


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--spec',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--psnr-only',action='store_true');a=p.parse_args()
    device=torch.device(a.device);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    spec=json.loads(a.spec.read_text());model,state=load_model(a.checkpoint,device);cfg=state['config']
    if file_hash(cfg['manifest'])!=state['manifest_sha256']:raise ValueError('Dataset manifest changed')
    manifest=read_manifest(cfg['manifest']);dataset=ImageDataset(cfg['data_root'],cfg['manifest'],'val',cfg['image_size'])
    dataset.records=balanced_records(dataset.records,spec['limit']) if spec['balanced'] else dataset.records[:spec['limit']]
    if len(dataset)!=spec['limit']:raise ValueError('Insufficient validation records')
    metrics=ImageMetrics(device,perceptual=not a.psnr_only,lpips=not a.psnr_only)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'examples').mkdir();rows=[];examples=[];seen_classes=set()
    task=cfg.get('followup05',{}).get('task','legacy_flow')
    def sync():
        if device.type=='cuda':torch.cuda.synchronize()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for index in range(len(dataset)):
            arr,image=dataset[index];clean=torch.from_numpy(arr)[None].to(device);target=(clean+1)/2
            category=Path(image).parent.as_posix();save=category not in seen_classes;seen_classes.add(category)
            for sigma in spec['sigmas']:
                for v in spec['variants']:
                    observed=clean+sigma*fixed_noise(clean.shape,image,'observation',v.get('observation_seed',0)).to(device)
                    latent=fixed_noise(clean.shape,image,'latent',v.get('latent_seed',0)).to(device)
                    if index==0:predict(model,state,observed,latent,sigma,v)
                    sync();started=time.perf_counter();prediction,calls=predict(model,state,observed,latent,sigma,v)
                    sync();elapsed=time.perf_counter()-started;prediction01=(prediction.clamp(-1,1)+1)/2
                    scores=metrics(target,prediction01);inputs=metrics(target,(observed.clamp(-1,1)+1)/2)
                    row=dict(image=image,variant=v['id'],sigma=sigma,model_sigma=sigma,optimizer_updates=state['step'],training_seed=cfg['seed'],
                        observation_seed=v.get('observation_seed',0),latent_seed=v.get('latent_seed',0),method=v['method'],ode_steps=v['ode_steps'],
                        nfe_decode=calls,nfe_encode=0,nfe_total=calls,sampling_seconds=elapsed,
                        mse=float((target-prediction01).double().square().mean()),raw_output_mse=float((clean-prediction).double().square().mean()),
                        output_clipped_fraction=float((prediction.abs()>1).float().mean()))
                    for metric in scores:row[metric]=scores[metric][0];row['input_'+metric]=inputs[metric][0]
                    rows.append(row)
                    if save:
                        name='examples/%04d_sigma_%s_%s.png'%(index,sigma,v['id'])
                        save_triplet(a.out/name,clean,observed,prediction)
                        examples.append(dict(path=name,image=image,sigma=sigma,variant=v['id'],reason='first_image_per_class'))
            if (index+1)%10==0:print('Evaluated %d/%d'%(index+1,len(dataset)),flush=True)
    with (a.out/'per_image.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    meta=dict(spec=spec,checkpoint_sha256=file_hash(a.checkpoint),optimizer_updates=state['step'],training_seed=cfg['seed'],
        model_source_sha256=state['source_sha256'],evaluation_source_sha256=implementation_hash(),manifest_sha256=state['manifest_sha256'],
        validation_signature=validation_signature(manifest,cfg['image_size']),image_size=cfg['image_size'],split='val',
        images=[r['path'] for r in dataset.records],task=task,parameters=sum(p.numel() for p in model.parameters()),
        metrics='debug_psnr_only' if a.psnr_only else 'psnr_dists_lpips_alex',fp32=True,tf32=False,
        sigma_units='[-1,1] model units; iid noise at the native evaluation resolution',
        zero_observation_trained=False,encoder_consumes_original=False,
        peak_vram_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0,results=aggregate(rows))
    (a.out/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    (a.out/'example_selection.json').write_text(json.dumps(examples,indent=2)+'\n')


if __name__=='__main__':main()
