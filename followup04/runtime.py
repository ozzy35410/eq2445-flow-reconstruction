"""New diagnostics without editing the archived model implementations."""
import math
import numpy as np
import torch
from flow_matching.path import CondOTProbPath
from eq2445.model import ConditionalUNet
from research.runtime import check_checkpoint as frozen_check, integrate as frozen_integrate, symmetric_quantize
from eq2445.evaluate import fixed_noise
from .protocol import implementation_hash,integration_grid


def load_model(path,device):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if 'followup04' in state['config']:
        if state['source_sha256']!=implementation_hash():raise ValueError('Followup model source changed')
        if state['config']['followup04']!={'source_jitter':.1}:raise ValueError('Unknown jitter objective')
    else:frozen_check(state)
    model=ConditionalUNet(state['config']['base_channels']).to(device).eval()
    model.load_state_dict(state['model'])
    return model,state


def jitter_pair(clean,low,high,tau=.1):
    sigma=torch.empty(clean.shape[0],device=clean.device).uniform_(low,high)
    observed=clean+sigma[:,None,None,None]*torch.randn_like(clean)
    latent=torch.randn_like(clean)
    t=torch.rand(clean.shape[0],device=clean.device)
    source=observed+tau*latent
    return CondOTProbPath().sample(x_0=source,x_1=clean,t=t),observed,sigma


def time_grid(steps,kind='uniform'):
    return integration_grid(steps,kind)


@torch.no_grad()
def solve(model,initial,condition,sigma,method,steps,grid='uniform',reverse=False):
    if grid=='uniform' and method in ('euler','midpoint'):
        return frozen_integrate(model,initial,condition,sigma,steps,method,'fp32',reverse)
    if method not in ('euler','midpoint','rk4'):raise ValueError('Unknown solver')
    times=time_grid(steps,grid);state=initial.clone();calls=0
    def field(x,t):
        nonlocal calls
        calls+=1
        result=model(x,1-t if reverse else t,condition,sigma)
        return -result if reverse else result
    for start,end in zip(times[:-1],times[1:]):
        h=float(end-start);t=float(start)
        k1=field(state,t)
        if method=='euler':state=state+h*k1
        elif method=='midpoint':state=state+h*field(state+h*k1/2,t+h/2)
        else:
            k2=field(state+h*k1/2,t+h/2);k3=field(state+h*k2/2,t+h/2);k4=field(state+h*k3,t+h)
            state=state+h*(k1+2*k2+2*k3+k4)/6
    if not torch.isfinite(state).all():raise FloatingPointError('Nonfinite ODE output')
    assert calls==steps*{'euler':1,'midpoint':2,'rk4':4}[method]
    return state,calls


def change_code(code,variant,sample_id):
    kind=variant['kind'];radius=variant.get('radius');scale_bits=0
    if radius=='maxabs':radius=float(code.abs().max());scale_bits=32
    fraction=float((code.abs()>radius).float().mean()) if radius is not None else 0.
    if kind=='float':changed=code.clone()
    elif kind=='clip':changed=code.clamp(-radius,radius)
    elif kind=='quantize':changed,_=symmetric_quantize(code,variant['bits'],clip=radius if radius else None)
    elif kind=='perturb':
        noise=fixed_noise(code.shape,sample_id,'code_perturbation',variant['seed']).to(code.device)
        changed=code+variant['epsilon']*noise
    else:raise ValueError('Unknown code intervention')
    error=float((changed.double()-code.double()).square().mean())
    return changed,dict(code_error_mse=error,code_clipped_fraction=fraction,code_range_radius=radius,
                        scale_side_information_bits=scale_bits,
                        nominal_code_bpp=3*variant['bits'] if kind=='quantize' else None)
