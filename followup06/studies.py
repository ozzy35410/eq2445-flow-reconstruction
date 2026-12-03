"""Analytical reference, train-only teacher pairs and metric interpretation."""
import argparse
import csv
import json
from pathlib import Path
import math
import numpy as np
from .protocol import implementation_hash,file_hash


def write_rows(path,rows):
    columns=sorted(set().union(*(set(r) for r in rows)))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns); writer.writeheader(); writer.writerows(rows)


def teacher_pairs(job,plan,root):
    import torch
    from eq2445.data import ImageDataset
    from eq2445.evaluate import fixed_noise
    from .runtime import load_model,predict
    item=plan['models'][job['spec']['model']]; device=torch.device('cuda')
    model,state=load_model(item['checkpoint'],device); cfg=state['config']
    if file_hash(cfg['manifest'])!=state['manifest_sha256']: raise ValueError('Teacher manifest changed')
    data=ImageDataset(cfg['data_root'],cfg['manifest'],'train',64)
    cache=Path(root)/'teacher_cache'; cache.mkdir(parents=True,exist_ok=True)
    rows=[]; torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    with torch.no_grad():
        for index in range(len(data)):
            arr,image=data[index]; clean=torch.from_numpy(arr)[None].to(device)
            for seed in range(job['spec']['pairs_per_image']):
                eta=fixed_noise(clean.shape,image,'observation',seed).to(device)
                z=fixed_noise(clean.shape,image,'latent',seed).to(device)
                sigseed=int.from_bytes(__import__('hashlib').sha256((image+str(seed)).encode()).digest()[:4],'big')
                sigma=float(np.random.RandomState(sigseed).uniform(.05,.4))
                obs=clean+sigma*eta
                target,calls=predict(model,state,obs,z,sigma,job['spec']['steps'])
                packed=torch.cat((z,obs,target,torch.full_like(z[:,:1],sigma)),dim=1)[0].cpu().numpy()
                path=cache/('%05d_s%d.npy'%(index,seed))
                if path.exists():
                    if not np.array_equal(np.load(path,allow_pickle=False),packed): raise ValueError('Teacher cache replay changed')
                else:
                    temp=path.with_suffix('.tmp')
                    with temp.open('wb') as stream: np.save(stream,packed,allow_pickle=False)
                    temp.replace(path)
                rows.append(dict(path=path.name,image=image,noise_seed=seed,sigma=sigma,nfe=calls,sha256=file_hash(path)))
            if (index+1)%100==0: print('Teacher training pairs',index+1,'/',len(data),flush=True)
    meta=dict(files=rows,split='train',unique_images=len(data),pairs=len(rows),
        teacher_checkpoint_sha256=file_hash(item['checkpoint']),manifest_sha256=state['manifest_sha256'],
        evaluation_source_sha256=implementation_hash(),teacher_steps=job['spec']['steps'],target='unclipped FP32 teacher endpoint',
        original_target_stored=False,final_test_used=False)
    (cache/'index.json').write_text(json.dumps(meta,indent=2)+'\n')
    return dict(cache_index_sha256=file_hash(cache/'index.json'),cache_index=meta,
                scope='Fixed train-only teacher pairs; student inherits teacher bias and uses fewer observations than online resampling')


def metric_controls(job,plan,out):
    import torch
    from PIL import Image
    from io import BytesIO
    from eq2445.data import ImageDataset
    from eq2445.evaluate import fixed_noise,save_triplet
    from eq2445.metrics import ImageMetrics
    from research.evaluate import balanced_records
    from .runtime import blur
    cfg=plan['base_configuration']; data=ImageDataset(cfg['data_root'],cfg['manifest'],'val',64)
    data.records=balanced_records(data.records,job['spec']['limit']); metrics=ImageMetrics('cuda',perceptual=True,lpips=True)
    rows=[]; (out/'examples').mkdir()
    with torch.no_grad():
        for index in range(len(data)):
            arr,image=data[index]; clean=torch.from_numpy(arr)[None].cuda(); target=(clean+1)/2
            noise=fixed_noise(clean.shape,image,'metric_noise',0).cuda()
            transformed=[('identity',clean),('blur',blur(clean)),('blur_twice',blur(blur(clean))),
                         ('shift_one_pixel',torch.roll(clean,1,-1)),('noise_005',clean+.05*noise),('noise_020',clean+.2*noise)]
            for quality in (20,60,95):
                rgb=((target[0].cpu().numpy().transpose(1,2,0)*255).round()).astype(np.uint8)
                stream=BytesIO(); Image.fromarray(rgb).save(stream,format='JPEG',quality=quality); stream.seek(0)
                changed=np.array(Image.open(stream).convert('RGB'),dtype=np.float32)/127.5-1
                transformed.append(('jpeg_%d'%quality,torch.from_numpy(changed.transpose(2,0,1))[None].cuda()))
            for name,value in transformed:
                scores=metrics(target,(value.clamp(-1,1)+1)/2)
                row=dict(image=image,variant=name,sigma=0.,**{k:v[0] for k,v in scores.items()}); rows.append(row)
                if index<2: save_triplet(out/'examples'/('%02d_%s.png'%(index,name)),clean,clean,value)
    write_rows(out/'per_image.csv',rows)
    from .evaluate import aggregate
    return dict(results=aggregate(rows),images=[r['path'] for r in data.records],split='val',
                evaluation_source_sha256=implementation_hash(),scope='Controlled distortions; no universal visibility threshold or subjective preference claim',final_test_used=False)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--job',type=Path,required=True)
    p.add_argument('--plan',type=Path,required=True); p.add_argument('--root',type=Path,required=True); a=p.parse_args()
    job=json.loads(a.job.read_text()); plan=json.loads(a.plan.read_text()); out=Path(job['output']); out.mkdir(parents=True,exist_ok=False)
    if job['kind']=='analytic':
        from .analysis import analytic_reference
        meta=analytic_reference(); write_rows(out/'per_case.csv',meta['rows'])
        meta['evaluation_source_sha256']=implementation_hash()
    elif job['kind']=='teacher': meta=teacher_pairs(job,plan,a.root)
    elif job['kind']=='metrics': meta=metric_controls(job,plan,out)
    else: raise ValueError('Unknown study')
    (out/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
