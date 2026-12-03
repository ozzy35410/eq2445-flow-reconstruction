"""Broad image diagnostics with paired noise, raw decompositions and provenance."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import time
import zlib
import numpy as np
import torch
from eq2445.data import ImageDataset,file_hash
from eq2445.evaluate import fixed_noise,save_triplet
from eq2445.metrics import ImageMetrics
from research.evaluate import balanced_records
from .analysis import decomposition
from .codec import encode,decode
from .protocol import implementation_hash
from .runtime import (load_model,objective,frozen_direct,observation,hole_mask,
                      initial,integrate,predict,blur,condition_representation)

REPRESENTATIVES={'n03000684/n03000684_10248.JPEG','n03417042/n03417042_10108.JPEG'}


def aggregate(rows):
    groups=defaultdict(list)
    for row in rows: groups[(row['variant'],float(row['sigma']))].append(row)
    result=[]
    for (variant,sigma),items in sorted(groups.items()):
        scores={}
        for col in sorted(set().union(*(set(r) for r in items))):
            if col in ('sigma','latent_seed','observation_seed','k','steps','nfe_total','nfe_encode','nfe_per_output'): continue
            values=[r[col] for r in items if isinstance(r.get(col),(int,float)) and not isinstance(r[col],bool)]
            if not values: continue
            finite=[v for v in values if math.isfinite(v)]
            if any(math.isnan(v) or v==-math.inf for v in values): raise ValueError('Invalid metric '+col)
            scores[col]=dict(mean=float(np.mean(finite)) if len(finite)==len(values) else None,
                std=float(np.std(finite,ddof=1)) if len(finite)>1 and len(finite)==len(values) else None,
                positive_infinity_count=sum(v==math.inf for v in values),n=len(values))
        result.append(dict(variant=variant,sigma=sigma,n_images=len(items),scores=scores))
    return result


class Evaluation:
    def __init__(self,checkpoint,spec,out,device='cuda',psnr_only=False):
        self.device=torch.device(device); self.out=Path(out); self.spec=spec
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        self.model,self.state=load_model(checkpoint,self.device); self.cfg=self.state['config']; self.obj=objective(self.state)
        if file_hash(self.cfg['manifest'])!=self.state['manifest_sha256']: raise ValueError('Manifest changed')
        self.direct=frozen_direct(self.state,self.device)
        self.dataset=ImageDataset(self.cfg['data_root'],self.cfg['manifest'],'val',self.cfg['image_size'])
        self.dataset.records=balanced_records(self.dataset.records,spec['limit'])
        if len(self.dataset)!=spec['limit']: raise ValueError('Insufficient validation images')
        self.metrics=ImageMetrics(self.device,perceptual=not psnr_only,lpips=not psnr_only)
        self.out.mkdir(parents=True,exist_ok=False); (self.out/'examples').mkdir()
        self.rows=[]; self.examples=[]; self.cache={}; self.checkpoint=checkpoint; self.psnr_only=psnr_only; self.prefix=''; self.input_cache={}
        if self.device.type=='cuda': torch.cuda.reset_peak_memory_stats()

    def sync(self):
        if self.device.type=='cuda': torch.cuda.synchronize()

    def score(self,image,clean,obs,pred,variant,sigma,**extra):
        variant=self.prefix+variant
        if pred.shape[0]!=1: raise ValueError('One scored estimate required')
        target=(clean.double()+1)/2; clipped=(pred.double().clamp(-1,1)+1)/2
        scores=self.metrics(target.float(),clipped.float())
        input_key=(image,hashlib.sha256(obs.cpu().numpy().tobytes()).hexdigest())
        if input_key not in self.input_cache:
            self.input_cache[input_key]=self.metrics(target.float(),(obs.clamp(-1,1)+1)/2)
        inputs=self.input_cache[input_key]
        row=dict(image=image,variant=variant,sigma=float(sigma),observation_seed=0,latent_seed=0,
            mse=float((target-clipped).square().mean()),raw_mse=float((clean.double()-pred.double()).square().mean()),
            output_clipped_fraction=float((pred.abs()>1).float().mean()),**extra)
        # Store PSNR computed from exactly the recorded float64 MSE.
        row.update({k:v[0] for k,v in scores.items()}); row['psnr']=math.inf if row['mse']==0 else -10*math.log10(row['mse'])
        row.update({'input_'+k:v[0] for k,v in inputs.items()})
        mask=hole_mask(clean); missing=1-mask
        if self.obj.get('observation')=='inpaint':
            row['masked_mse']=float(((clean.double()-pred.double()).square()*missing).sum()/missing.sum())
            row['observed_region_mse']=float(((clean.double()-pred.double()).square()*mask).sum()/mask.sum())
        self.rows.append(row)
        if image in REPRESENTATIVES:
            path='examples/%s_sigma_%s_%s.png'%(Path(image).stem,str(sigma),variant)
            save_triplet(self.out/path,clean,obs,pred)
            self.examples.append(dict(path=path,image=image,sigma=float(sigma),variant=variant,reason='fixed_meeting_representative'))
        return row

    def run_sampling(self,image,clean,obs,sigma,confirmation=False,generation=False):
        direct=self.obj.get('task')=='direct'
        if direct:
            pred,calls=predict(self.model,self.state,obs,torch.zeros_like(obs),sigma,direct=self.direct)
            self.score(image,clean,obs,pred,'direct',sigma,k=1,nfe_total=calls,nfe_per_output=calls)
            return
        count=4 if confirmation or generation else 16
        if self.obj.get('observation')=='inpaint': count=16
        z=torch.cat([fixed_noise(clean.shape,image,'latent',seed).to(self.device) for seed in range(count)])
        cond=obs.expand(count,-1,-1,-1)
        choices=[('e1','euler',1),('e8','euler',8),('e32','euler',32)] if confirmation or generation else [
            ('e1','euler',1),('e2','euler',2),('e4','euler',4),('e8','euler',8),('e32','euler',32),('m4','midpoint',4),('m16','midpoint',16)]
        for name,method,steps in choices:
            self.sync(); tick=time.perf_counter()
            geometry={}
            outputs,calls=predict(self.model,self.state,cond,z,sigma,steps,method,self.direct,geometry=geometry)
            self.sync(); elapsed=time.perf_counter()-tick
            dec=decomposition(clean.cpu().numpy()[0],outputs.cpu().numpy())
            if abs(dec['identity_residual'])>1e-9: raise AssertionError('Raw MSE decomposition failed')
            full_metrics=self.metrics(((clean+1)/2).expand(count,-1,-1,-1),(outputs.clamp(-1,1)+1)/2)
            luma=clean.mean(1,keepdim=True)
            gradients=(luma-torch.roll(luma,1,-1)).abs()+(luma-torch.roll(luma,1,-2)).abs()
            low,high=torch.quantile(gradients,torch.tensor([.25,.75],device=self.device))
            variance_map=outputs.var(dim=0,unbiased=False).mean(0)
            smooth=(gradients[0,0]<=low); edges=(gradients[0,0]>=high)
            region_variance=dict(smooth_region_variance=float(variance_map[smooth].mean()),edge_region_variance=float(variance_map[edges].mean()))
            lo,hi=torch.quantile(outputs,torch.tensor([.05,.95],device=self.device),dim=0)
            coverage=float(((clean[0]>=lo)&(clean[0]<=hi)).float().mean())
            for k in [v for v in (1,4,16) if v<=count]:
                pred=outputs[:k].mean(0,keepdim=True)
                extra=dict(k=k,method=method,steps=steps,nfe_per_output=calls,nfe_total=k*calls,
                    batch_sampling_seconds=elapsed,sample_count_for_decomposition=count,
                    coverage90=coverage,interval_width90=float((hi-lo).mean()),**dec,**geometry,**region_variance)
                for metric,values in full_metrics.items(): extra['mean_draw_'+metric]=float(np.mean(values))
                self.score(image,clean,obs,pred,name+'_mean%d'%k,sigma,**extra)
                if self.obj.get('observation')=='inpaint':
                    mask=hole_mask(obs); projected=pred*(1-mask)+obs*mask
                    self.score(image,clean,obs,projected,name+'_mean%d_projected'%k,sigma,**extra)
            if not self.cache and name=='e8' and (sigma==.2 or self.obj.get('observation')=='inpaint'):
                self.cache=dict(image=np.array(image),sigma=np.array(sigma),clean=clean.cpu().numpy(),observed=obs.cpu().numpy(),draws=outputs.cpu().numpy())
            if image in REPRESENTATIVES and name=='e8':
                for seed in range(1,min(count,4)):
                    path='examples/%s_sigma_%s_e8_draw%d.png'%(Path(image).stem,str(sigma),seed)
                    save_triplet(self.out/path,clean,obs,outputs[seed:seed+1])
                    self.examples.append(dict(path=path,image=image,sigma=float(sigma),variant='e8_draw%d'%seed,
                        latent_seed=seed,reason='fixed_meeting_representative_multiple_latents',
                        scores={key:vals[seed] for key,vals in full_metrics.items()}))

    def run_condition(self,image,clean,obs,sigma):
        if self.obj.get('task')=='direct': return
        z=fixed_noise(clean.shape,image,'latent',0).to(self.device)
        reference,_=predict(self.model,self.state,obs,z,sigma,direct=self.direct)
        self.score(image,clean,obs,reference,'matched',sigma,nfe_total=8)
        for factor in (0.,.5,2.):
            pred,nfe=predict(self.model,self.state,obs,z,sigma*factor,direct=self.direct)
            self.score(image,clean,obs,pred,'label_x%s'%factor,sigma,model_sigma=sigma*factor,nfe_total=nfe,
                       output_change_mse=float((pred-reference).double().square().mean()))
        for kind in ('zero','blur'):
            for name,window in [('early',(0.,1/3)),('middle',(1/3,2/3)),('late',(2/3,1.0001)),('all',(0.,1.0001))]:
                intervention=dict(condition_window=window,condition_kind=kind)
                pred,nfe=predict(self.model,self.state,obs,z,sigma,direct=self.direct,intervention=intervention)
                self.score(image,clean,obs,pred,kind+'_'+name,sigma,nfe_total=nfe,
                           output_change_mse=float((pred-reference).double().square().mean()),intervention_ood=True)
        eta=fixed_noise(clean.shape,image,'observation',0).to(self.device)
        for name,kind,actual in [('iid','iid',sigma),('coloured','coloured',sigma),('high_noise','iid',.8)]:
            other=observation(clean,actual,eta,kind)
            pred,nfe=predict(self.model,self.state,other,z,actual,direct=self.direct)
            self.score(image,clean,other,pred,'observation_'+name,sigma,actual_sigma=actual,nfe_total=nfe,
                       observation_process=kind,intervention_ood=kind!=self.obj.get('observation','iid') or actual>.4)

    def run_precision(self,image,clean,obs,sigma):
        z=fixed_noise(clean.shape,image,'latent',0).to(self.device)
        noise=fixed_noise(clean.shape,image,'state_intervention',0).to(self.device)
        ref,nfe=predict(self.model,self.state,obs,z,sigma,32,direct=self.direct)
        self.score(image,clean,obs,ref,'fp32',sigma,nfe_total=nfe)
        source,extra=initial(self.obj,obs,z,sigma,self.direct)
        for t in (0.,.25,.5,.75):
            state,calls=integrate(self.model,source,obs,sigma,self.obj,max(1,int(32*t)),'euler',0.,t)
            field=self.model(state,t,condition_representation(obs,t,self.obj),sigma)
            estimate=state+(1-t)*field
            self.score(image,clean,obs,estimate,'endpoint_estimate_t%s'%t,sigma,nfe_total=calls+extra+1)
        for t in (0.,.25,.5,.75):
            for eps in (.001,.01):
                pred,calls=predict(self.model,self.state,obs,z,sigma,32,direct=self.direct,
                    intervention=dict(state_time=t,noise=noise,epsilon=eps))
                self.score(image,clean,obs,pred,'state_t%s_eps%s'%(t,eps),sigma,nfe_total=calls,
                    output_change_mse=float((pred-ref).double().square().mean()),epsilon_relative=eps)
        pred,calls=predict(self.model,self.state,obs,z,sigma,32,direct=self.direct,intervention=dict(state_bf16=True))
        self.score(image,clean,obs,pred,'state_bf16_each_step',sigma,nfe_total=calls,
                   output_change_mse=float((pred-ref).double().square().mean()))
        originals=[p.detach().clone() for p in self.model.parameters()]
        for bits in (4,8,12):
            levels=2**(bits-1)-1
            for p,old in zip(self.model.parameters(),originals):
                step=old.abs().max().clamp_min(1e-12)/levels; p.copy_(torch.round(old/step)*step)
            pred,calls=predict(self.model,self.state,obs,z,sigma,32,direct=self.direct)
            self.score(image,clean,obs,pred,'fixed_weight_q%d'%bits,sigma,nfe_total=calls,
                       output_change_mse=float((pred-ref).double().square().mean()))
        for p,old in zip(self.model.parameters(),originals): p.copy_(old)

    def run_code(self,image,clean,obs,sigma,controls=False):
        spec=self.obj; steps=32
        side_bytes=len(zlib.compress(obs.cpu().numpy().astype('<f4').tobytes()))
        if controls:
            rgb=np.rint((clean.cpu().numpy()+1)*127.5).astype(np.uint8)
            payload=zlib.compress(rgb.tobytes()); recovered=np.frombuffer(zlib.decompress(payload),dtype=np.uint8).reshape(rgb.shape)
            pred=torch.from_numpy(recovered.astype(np.float32)/127.5-1).to(self.device)
            self.score(image,clean,obs,pred,'original_rgb8',sigma,nfe_total=0,
                packet_bytes=len(payload),incremental_bpp=8*len(payload)/(clean.shape[-1]*clean.shape[-2]),
                condition_packet_bytes=0,total_with_condition_bytes=len(payload))
        times=(0.,.25,.5,.75,1.) if not controls else (0.,)
        for t in times:
            if controls: code,decoded,enc,dec=clean,clean,0,0
            else:
                code,enc=integrate(self.model,clean,obs,sigma,spec,steps,'midpoint',1.,t)
                decoded,dec=integrate(self.model,code,obs,sigma,spec,steps,'midpoint',t,1.)
            self.score(image,clean,obs,decoded,'t%s_float'%t,sigma,nfe_encode=enc,nfe_total=enc+dec)
            variants=[]
            for coord in ('raw','centred','normalised'):
                for bits in ((4,6,8,12) if t==0 else (8,)):
                    variants.append((coord,bits))
            if controls:
                variants=[('identity',b) for b in (4,6,8,12)]+[('residual',b) for b in (4,6,8,12)]
            for coord,bits in variants:
                base=clean if coord=='identity' else clean-obs if coord=='residual' else code if coord=='raw' else code-obs
                scale=float(base.square().mean().sqrt().clamp_min(1e-8)) if coord=='normalised' else 1.
                radius=6. if coord in ('raw','centred','normalised') else max(float(base.abs().max()),1e-8)
                packet,receipt=encode(base.cpu().numpy(),bits,radius,scale,coord)
                changed,header=decode(packet); changed=torch.from_numpy(changed).to(self.device)
                if image in REPRESENTATIVES and t==0. and bits==8:
                    packets=self.out/'packets'; packets.mkdir(exist_ok=True)
                    (packets/('%s_sigma_%s_%s%s.bin'%(Path(image).stem,sigma,self.prefix,coord))).write_bytes(packet)
                if header['coordinate']!=coord: raise AssertionError('Codec coordinate lost')
                if coord in ('identity','residual'):
                    pred=changed+(obs if coord=='residual' else 0); calls=0
                else:
                    actual=changed+(obs if coord!='raw' else 0)
                    pred,calls=integrate(self.model,actual,obs,sigma,spec,steps,'midpoint',t,1.)
                uses_condition=coord!='identity' and not (t==1. and coord=='raw')
                condition_bytes=side_bytes if uses_condition else 0
                self.score(image,clean,obs,pred,'t%s_%s_q%d'%(t,coord,bits),sigma,nfe_encode=enc if not controls else 0,
                    nfe_total=(enc+calls) if not controls else 0,packet_bytes=receipt['packet_bytes'],
                    incremental_bpp=8*receipt['packet_bytes']/(clean.shape[-1]*clean.shape[-2]),
                    condition_packet_bytes=condition_bytes,total_with_condition_bytes=receipt['packet_bytes']+condition_bytes,
                    decoder_uses_condition=uses_condition,decoder_uses_field=not controls and t<1.,decoder_uses_source_network=False,
                    code_clipped_fraction=receipt['clipped_fraction'],coordinate_scale=scale)
            if t!=0 or controls: continue
            residual=code-obs; rms=residual.square().mean().sqrt().clamp_min(1e-8)
            noise=fixed_noise(clean.shape,image,'code_perturbation',0).to(self.device)
            low=blur(noise); high=noise-low
            for name,direction,eps in [('absolute',noise,.001),('relative',noise,.001*float(rms)),
                                       ('low_frequency',low,.001*float(rms)),('high_frequency',high,.001*float(rms))]:
                direction=direction/direction.square().mean().sqrt().clamp_min(1e-8)
                changed=code+eps*direction
                pred,calls=integrate(self.model,changed,obs,sigma,spec,steps,'midpoint')
                error=float((changed-code).double().square().mean()); effect=float((pred-decoded).double().square().mean())
                self.score(image,clean,obs,pred,'code_perturb_'+name,sigma,nfe_encode=enc,nfe_total=enc+calls,
                    code_error_mse=error,output_change_mse=effect,rms_amplification=math.sqrt(effect/max(error,1e-30)),residual_code_rms=float(rms))
            # Removing known frequency bands is an intervention, not a semantic edit claim.
            for name,changed in [('remove_code_residual',obs),('lowpass_code_residual',obs+blur(residual))]:
                pred,calls=integrate(self.model,changed,obs,sigma,spec,steps,'midpoint')
                self.score(image,clean,obs,pred,name,sigma,nfe_encode=enc,nfe_total=enc+calls,intervention_ood=True)

    def run(self):
        family=self.spec['family']
        with torch.no_grad():
            for index in range(len(self.dataset)):
                arr,image=self.dataset[index]; clean=torch.from_numpy(arr)[None].to(self.device)
                sigmas=[.05,.2,.4] if family=='code' else [.2] if family in ('precision','controls') else [0.,.05,.2,.4]
                if self.obj.get('observation')=='inpaint': sigmas=[0.]
                for sigma in sigmas:
                    eta=fixed_noise(clean.shape,image,'observation',0).to(self.device)
                    obs=observation(clean,sigma,eta,self.obj.get('observation','iid'))
                    if family in ('sampling','generation','confirmation'):
                        self.run_sampling(image,clean,obs,sigma,confirmation=family=='confirmation',generation=family=='generation')
                    elif family=='condition': self.run_condition(image,clean,obs,sigma)
                    elif family=='precision': self.run_precision(image,clean,obs,sigma)
                    elif family=='code': self.run_code(image,clean,obs,sigma)
                    elif family=='controls':
                        self.prefix='simple_'; self.run_code(image,clean,obs,sigma,controls=True)
                        old=self.model; from eq2445.model import ConditionalUNet
                        with torch.random.fork_rng():
                            torch.manual_seed(9127); self.model=ConditionalUNet(self.cfg['base_channels']).to(self.device).eval()
                        self.prefix='untrained_'; self.run_code(image,clean,obs,sigma)
                        self.model=old; self.prefix=''
                    else: raise ValueError('Unknown diagnostic family')
                if (index+1)%5==0: print('Evaluated',index+1,'/',len(self.dataset),family,flush=True)
        columns=sorted(set().union(*(set(r) for r in self.rows)))
        with (self.out/'per_image.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns); writer.writeheader(); writer.writerows(self.rows)
        if self.cache: np.savez_compressed(self.out/'audit_cache.npz',**self.cache)
        meta=dict(spec=self.spec,checkpoint_sha256=file_hash(self.checkpoint),optimizer_updates=self.state['step'],
            training_seed=self.cfg['seed'],model_source_sha256=self.state['source_sha256'],
            evaluation_source_sha256=implementation_hash(),manifest_sha256=self.state['manifest_sha256'],
            images=[r['path'] for r in self.dataset.records],image_size=self.cfg['image_size'],split='val',
            objective=self.obj,metrics='debug_psnr_only' if self.psnr_only else 'psnr_dists_lpips_alex',
            field_parameters=sum(p.numel() for p in self.model.parameters()),
            additional_source_parameters=sum(p.numel() for p in self.direct.parameters()) if self.direct is not None else 0,
            examples=self.examples,results=aggregate(self.rows),fp32=True,tf32=False,
            coverage_scope='Exploratory marginal pixel coverage with finite samples; neither joint calibration nor independent pixel replicates',
            region_scope='Descriptive variance in bottom/top reference-gradient quartiles; reference used for analysis only',
            code_scope='Encoder sees clean x; decoder side-information flags are per row. Actual scalar bitstreams count headers; fixed protocol and shared model excluded and declared. Not a competitive compression result.',
            final_test_used=False,peak_torch_allocated_bytes=torch.cuda.max_memory_allocated() if self.device.type=='cuda' else 0)
        (self.out/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
        (self.out/'example_selection.json').write_text(json.dumps(self.examples,indent=2)+'\n')
        return meta


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--spec',required=True,type=Path); p.add_argument('--out',required=True,type=Path)
    p.add_argument('--device',default='cuda'); p.add_argument('--psnr-only',action='store_true'); a=p.parse_args()
    Evaluation(a.checkpoint,json.loads(a.spec.read_text()),a.out,a.device,a.psnr_only).run()


if __name__=='__main__': main()
