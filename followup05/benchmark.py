"""Interleaved one-image FP32 latency on the same assigned GPU, without metrics."""
import argparse
import json
from pathlib import Path
import random
import statistics
import time
import torch
from eq2445.data import ImageDataset,file_hash
from eq2445.evaluate import fixed_noise
from research.evaluate import balanced_records
from .protocol import implementation_hash
from .runtime import load_model,predict


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();spec=json.loads(a.spec.read_text())
    device=torch.device('cuda');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    models={name:load_model(path,device) for name,path in spec['checkpoints'].items()}
    first=next(iter(models.values()))[1];cfg=first['config']
    dataset=ImageDataset(cfg['data_root'],cfg['manifest'],'val',64);dataset.records=balanced_records(dataset.records,20)
    for _,state in models.values():
        if state['manifest_sha256']!=first['manifest_sha256'] or state['config']['image_size']!=64:raise ValueError('Benchmark images differ')
    variants={name:([dict(id='direct',method='direct',ode_steps=0)] if state['config'].get('followup05',{}).get('task')=='direct'
                   else [dict(id='e8',method='euler',ode_steps=8),dict(id='e32',method='euler',ode_steps=32)]) for name,(_,state) in models.items()}
    rows=[];order_rng=random.Random(2445)
    with torch.inference_mode():
        for i in range(len(dataset)):
            array,image=dataset[i];clean=torch.from_numpy(array)[None].to(device)
            observed=clean+.2*fixed_noise(clean.shape,image,'observation',0).to(device)
            latent=fixed_noise(clean.shape,image,'latent',0).to(device)
            if i==0:
                for name,(model,state) in models.items():
                    for v in variants[name]:
                        for _ in range(3):predict(model,state,observed,latent,.2,v)
            for repeat in range(5):
                order=[(name,v) for name in models for v in variants[name]];order_rng.shuffle(order)
                for name,v in order:
                    model,state=models[name];torch.cuda.synchronize();tick=time.perf_counter()
                    _,nfe=predict(model,state,observed,latent,.2,v);torch.cuda.synchronize()
                    rows.append(dict(model=name,variant=v['id'],image=image,repeat=repeat,seconds=time.perf_counter()-tick,nfe=nfe))
    groups=[]
    for name,(model,state) in models.items():
        for v in variants[name]:
            vals=sorted(r['seconds'] for r in rows if r['model']==name and r['variant']==v['id'])
            groups.append(dict(model=name,variant=v['id'],n=len(vals),mean_seconds=statistics.mean(vals),
                median_seconds=statistics.median(vals),p95_seconds=vals[int(.95*(len(vals)-1))],
                parameters=sum(p.numel() for p in model.parameters()),checkpoint_sha256=file_hash(spec['checkpoints'][name])))
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'latency.json').write_text(json.dumps(dict(source_sha256=implementation_hash(),spec=spec,gpu=torch.cuda.get_device_name(),
        precision='fp32; TF32 disabled',scope='20 matched images x 5 repeats; interleaved order; input preparation, metrics and warmup excluded; shared MIG load may vary',
        groups=groups,rows=rows),indent=2)+'\n')


if __name__=='__main__':main()
