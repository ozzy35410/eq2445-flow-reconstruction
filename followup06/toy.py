"""Learn conditional mixture posteriors with exact-reference diagnostics."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .analysis import mixture_posterior,mixture_cdf,crps
from .protocol import implementation_hash
from .studies import write_rows


class ToyField(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(6,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,1))
    def forward(self,u,t,y,sigma):
        t=torch.as_tensor(t,device=u.device,dtype=u.dtype).expand_as(u)
        return self.net(torch.cat((u,t,y,sigma,torch.sin(2*torch.pi*t),torch.cos(2*torch.pi*t)),dim=-1))


def source(kind,y,z):
    if kind in ('latent','direct'): return z
    if kind=='observed': return y
    return y+float(kind[3:])*z


@torch.no_grad()
def samples(model,kind,y,sigma,z,steps):
    if kind=='direct': return model(y,0.,y,sigma)
    u=source(kind,y,z)
    for k in range(steps): u=u+model(u,k/steps,y,sigma)/steps
    return u


def train(kind,seed,steps,folder,device):
    torch.manual_seed(seed); model=ToyField().to(device); opt=torch.optim.Adam(model.parameters(),lr=.0005)
    checkpoint=folder/('%s_s%d.pt'%(kind,seed)); start=0
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location=device,weights_only=True)
        if saved['source_sha256']!=implementation_hash(): raise ValueError('Toy source changed')
        model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer']); start=saved['step']
        torch.set_rng_state(saved['rng_cpu'].cpu())
        if device.type=='cuda': torch.cuda.set_rng_state(saved['rng_cuda'].cpu())
    for step in range(start,steps):
        x=(torch.randint(0,2,(512,1),device=device)*2-1)*.7+.2*torch.randn(512,1,device=device)
        sigma=torch.empty_like(x).uniform_(.1,.8); y=x+sigma*torch.randn_like(x); z=torch.randn_like(x); t=torch.rand_like(x)
        s=source(kind,y,z); u=(1-t)*s+t*x
        if kind=='direct': prediction=model(y,0.,y,sigma); target=x
        else: prediction=model(u,t,y,sigma); target=x-s
        loss=(prediction-target).square().mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step()
        if (step+1)%500==0 or step+1==steps:
            temporary=checkpoint.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step+1,source_sha256=implementation_hash(),
                rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state() if device.type=='cuda' else torch.empty(0,dtype=torch.uint8)),temporary)
            temporary.replace(checkpoint)
            print('Toy',kind,seed,step+1,'loss',float(loss),flush=True)
    return model.eval()


def distribution_stats(values,y,sigma):
    values=np.asarray(values,dtype=np.float64); w,m,v=mixture_posterior(y,sigma)
    true_mean=float((w*m).sum()); true_variance=float(v+(w*(m-true_mean)**2).sum())
    ordered=np.sort(values); cdf=mixture_cdf(ordered,y,sigma); n=len(values)
    ks=float(max(np.max(np.arange(1,n+1)/n-cdf),np.max(cdf-np.arange(n)/n)))
    return dict(mean=float(values.mean()),variance=float(values.var()),true_mean=true_mean,true_variance=true_variance,
                mean_error=float((values.mean()-true_mean)**2),variance_error=float(values.var()-true_variance),
                cdf_sup_error=ks,positive_fraction=float(np.mean(values>0)),true_positive_probability=float(1-mixture_cdf(0.,y,sigma)))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True); p.add_argument('--steps',type=int,default=6000)
    p.add_argument('--device',default='cuda'); a=p.parse_args(); device=torch.device(a.device); a.out.mkdir(parents=True,exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    (a.out/'checkpoints').mkdir(exist_ok=True); rows=[]; coverage=[]; illustrative={}; joint_cases={}
    kinds=('latent','observed','tau0.03','tau0.1','tau0.3','direct')
    for seed in (2445,2446):
        for kind in kinds:
            model=train(kind,seed,a.steps,a.out/'checkpoints',device)
            with torch.no_grad():
                for sigma_value in (.1,.4,.8):
                    for y_value in (-1.,-.4,0.,.4,1.):
                        torch.manual_seed(seed+17); z=torch.randn(1024,1,device=device)
                        y=torch.full_like(z,y_value); sigma=torch.full_like(z,sigma_value)
                        for n in ((1,) if kind=='direct' else (1,8,64)):
                            value=samples(model,kind,y,sigma,z,n).cpu().numpy()[:,0]
                            rows.append(dict(kind=kind,seed=seed,sigma=sigma_value,y=y_value,steps=n,**distribution_stats(value,y_value,sigma_value)))
                            if y_value==0. and sigma_value==.4 and n in (1,64): illustrative['%s_s%d_e%d'%(kind,seed,n)]=value
                # Generated truths/observations, held out from the training RNG stream.
                torch.manual_seed(seed+991); truth=(torch.randint(0,2,(256,1),device=device)*2-1)*.7+.2*torch.randn(256,1,device=device)
                obs=truth+.4*torch.randn_like(truth); z=torch.randn(256,64,1,device=device)
                y=obs[:,None,:].expand_as(z).reshape(-1,1); sigma=torch.full_like(y,.4)
                draws=samples(model,kind,y,sigma,z.reshape(-1,1),32).reshape(256,64).cpu().numpy()
                actual=truth.cpu().numpy()[:,0]; lo,hi=np.quantile(draws,[.05,.95],axis=1)
                joint_cases[seed]=(actual,obs.cpu().numpy()[:,0])
                coverage.append(dict(kind=kind,seed=seed,n_observations=256,k=64,
                    coverage90=float(np.mean((actual>=lo)&(actual<=hi))),interval_width90=float(np.mean(hi-lo)),
                    mean_crps=float(np.mean(crps(draws,actual))),mean_squared_error=float(np.mean((draws.mean(1)-actual)**2))))
    # Exact posterior Monte Carlo control on the same fixed-y grid.
    rng=np.random.RandomState(987)
    for seed,(truth,obs) in joint_cases.items():
        w,m,v=mixture_posterior(obs,.4)
        components=(rng.uniform(size=(256,64))>=w[:,:1]).astype(int)
        exact=np.take_along_axis(m,components,axis=1)+np.sqrt(v)*rng.normal(size=(256,64))
        mean=(w*m).sum(axis=1)
        for kind,draws in [('exact_posterior',exact),('overdispersed',mean[:,None]+2*(exact-mean[:,None])),('exact_mean',np.broadcast_to(mean[:,None],exact.shape))]:
            lo,hi=np.quantile(draws,[.05,.95],axis=1)
            coverage.append(dict(kind=kind,seed=seed,n_observations=256,k=64,
                coverage90=float(np.mean((truth>=lo)&(truth<=hi))),interval_width90=float(np.mean(hi-lo)),
                mean_crps=float(np.mean(crps(draws,truth))),mean_squared_error=float(np.mean((draws.mean(1)-truth)**2))))
    for sv in (.1,.4,.8):
        for yv in (-1.,-.4,0.,.4,1.):
            w,m,v=mixture_posterior(yv,sv); component=(rng.uniform(size=1024)>=w[0]).astype(int)
            vals=m[component]+np.sqrt(v)*rng.normal(size=1024)
            rows.append(dict(kind='exact_posterior',seed=987,sigma=sv,y=yv,steps=0,**distribution_stats(vals,yv,sv)))
            wrong=float((w*m).sum())+2*(vals-float((w*m).sum()))
            rows.append(dict(kind='overdispersed',seed=987,sigma=sv,y=yv,steps=0,**distribution_stats(wrong,yv,sv)))
            point=np.full(1024,float((w*m).sum()))
            rows.append(dict(kind='exact_mean',seed=987,sigma=sv,y=yv,steps=0,**distribution_stats(point,yv,sv)))
    write_rows(a.out/'per_case.csv',rows); write_rows(a.out/'coverage.csv',coverage)
    np.savez_compressed(a.out/'illustrative_draws.npz',**illustrative)
    summary=dict(evaluation_source_sha256=implementation_hash(),prior='equal mixture N(-.7,.04), N(.7,.04)',
        likelihood='y=x+sigma*eta',training_sigma=[.1,.8],steps=a.steps,seeds=[2445,2446],
        cases=rows,coverage=coverage,scope='Synthetic scalar posterior with known CDF, means and variances; does not certify image posterior calibration',final_test_used=False)
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
