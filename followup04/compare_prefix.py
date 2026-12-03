"""Compare an independently replayed 2k prefix with the archived 2k model."""
import argparse
import json
from pathlib import Path
import torch


def compare_states(replay,reference):
    for field in ('step','source_sha256','manifest_sha256'):
        if replay[field]!=reference[field]:raise ValueError('Prefix identity mismatch: '+field)
    mutable={'max_steps','max_seconds'}
    if {k:v for k,v in replay['config'].items() if k not in mutable}!={k:v for k,v in reference['config'].items() if k not in mutable}:
        raise ValueError('Prefix training recipes differ')
    if set(replay['model'])!=set(reference['model']):raise ValueError('Model keys changed')
    total,energy,count,max_error,exact=0.,0.,0,0.,True
    close=True
    for key,value in replay['model'].items():
        expected=reference['model'][key]
        if value.shape!=expected.shape:raise ValueError('Parameter shape changed')
        delta=(value.double()-expected.double())
        total+=float(delta.square().sum());energy+=float(expected.double().square().sum());count+=value.numel()
        max_error=max(max_error,float(delta.abs().max()))
        exact &= torch.equal(value,expected)
        close &= torch.allclose(value,expected,rtol=1e-5,atol=1e-7)
    cuda_a,cuda_b=replay.get('rng_cuda',[]),reference.get('rng_cuda',[])
    cuda_equal=len(cuda_a)==len(cuda_b) and all(torch.equal(a,b) for a,b in zip(cuda_a,cuda_b))
    stream_equal=(torch.equal(replay['stream']['generator'],reference['stream']['generator'])
                  if 'generator' in replay['stream'] and 'generator' in reference['stream'] else None)
    return dict(step=replay['step'],bit_exact_model=bool(exact),weights_close=bool(close),
                tolerance=dict(rtol=1e-5,atol=1e-7),max_absolute_weight_error=max_error,
                weight_mse=total/count,relative_weight_rms=(total/max(energy,1e-30))**.5,
                cpu_rng_equal=torch.equal(replay['rng_cpu'],reference['rng_cpu']),
                cuda_rng_equal=cuda_equal,batch_rng_equal=stream_equal,
                batch_order_equal=torch.equal(replay['stream']['order'],reference['stream']['order']),
                batch_cursor_equal=replay['stream']['cursor']==reference['stream']['cursor'],
                interpretation='If not close, use the 200 model as a replayed recipe, not a proven exact ancestor of the archived run.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--replay',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=compare_states(torch.load(a.replay,map_location='cpu',weights_only=True),torch.load(a.reference,map_location='cpu',weights_only=True))
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
