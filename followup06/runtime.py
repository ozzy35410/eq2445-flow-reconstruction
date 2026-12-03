"""New objectives and explicit-time integration, preserving archived models."""
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from flow_matching.path import CondOTProbPath
from eq2445.model import ConditionalUNet
from eq2445.evaluate import fixed_noise
from followup05.runtime import load_model as old_load
from .protocol import implementation_hash


def blur(value):
    return F.avg_pool2d(F.pad(value, (2,2,2,2), mode='replicate'), 5, stride=1)


def hole_mask(value):
    mask=torch.ones_like(value)
    h,w=value.shape[-2:]; mask[...,3*h//8:5*h//8,3*w//8:5*w//8]=0
    return mask


def condition_representation(observed, t, spec):
    kind=spec.get('condition','fixed')
    if kind=='fixed': return observed
    times=torch.as_tensor(t, device=observed.device, dtype=observed.dtype).expand(observed.shape[0])
    alpha=.4*(1-times) if kind=='time_blur' else torch.full_like(times,.4)
    if kind not in ('time_blur','static_blur'): raise ValueError('Unknown condition representation')
    # ||B||_infinity<=1 and alpha<=.4: (1-alpha)I+alpha B is injective.
    return observed+alpha[:,None,None,None]*(blur(observed)-observed)


def observation(clean, sigma, noise, kind='iid'):
    if kind=='inpaint': return clean*hole_mask(clean)
    if kind=='coloured':
        noise=blur(noise)
        noise=noise/noise.square().flatten(1).mean(1).sqrt()[:,None,None,None].clamp_min(1e-8)
    elif kind!='iid': raise ValueError('Unknown observation process')
    scale=torch.as_tensor(sigma,device=clean.device,dtype=clean.dtype).expand(clean.shape[0])
    return clean+scale[:,None,None,None]*noise


def load_model(path, device):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if 'followup06' not in state['config']:
        return old_load(path,device)
    if state['source_sha256']!=implementation_hash(): raise ValueError('Followup06 model source changed')
    model=ConditionalUNet(state['config']['base_channels']).to(device).eval()
    model.load_state_dict(state['model'])
    return model,state


def objective(state):
    cfg=state['config']
    if 'followup06' in cfg: return cfg['followup06']
    if cfg.get('followup05',{}).get('task')=='direct': return dict(task='direct')
    if cfg.get('research',{}).get('mode')=='conditional_observed':
        return dict(source='observed',tau=cfg.get('followup04',{}).get('source_jitter',0.))
    return dict(source='latent')


def training_pair(clean, low, high, spec, direct=None):
    if spec.get('task')=='reflow':
        source,obs,target=clean[:,:3],clean[:,3:6],clean[:,6:9]
        sigma=clean[:,9,0,0]
        t=torch.rand(clean.shape[0],device=clean.device)
        return CondOTProbPath().sample(x_0=source,x_1=target,t=t),obs,sigma
    sigma=torch.empty(clean.shape[0],device=clean.device).uniform_(low,high)
    eta=torch.randn_like(clean); z=torch.randn_like(clean); t=torch.rand(clean.shape[0],device=clean.device)
    kind=spec.get('observation','iid')
    obs=observation(clean,sigma,eta,kind)
    if kind=='inpaint': sigma=torch.zeros_like(sigma)
    if spec.get('task')=='direct':
        return SimpleNamespace(x_t=obs,t=torch.zeros_like(t),dx_t=clean-obs),obs,sigma
    source=initial(spec,obs,z,sigma,direct)[0]
    if spec.get('endpoint_mass',0):
        probability=spec['endpoint_mass']
        if not 0<=probability<=1: raise ValueError('Invalid endpoint mass')
        # Transform the existing uniform draw: preserve the observation RNG stream.
        t=torch.zeros_like(t) if probability==1 else torch.where(t<probability,torch.zeros_like(t),(t-probability)/(1-probability))
    path=CondOTProbPath().sample(x_0=source,x_1=clean,t=t)
    return path,condition_representation(obs,t,spec),sigma


@torch.no_grad()
def initial(spec, observed, z, sigma, direct=None):
    source=spec.get('source','latent')
    if source=='latent': return z,0
    tau=torch.as_tensor(sigma,device=z.device,dtype=z.dtype)*spec['tau'] if spec.get('relative_tau') else torch.as_tensor(spec.get('tau',0.),device=z.device,dtype=z.dtype)
    tau=tau.expand(z.shape[0])[:,None,None,None]
    if source=='observed': return observed+tau*z,0
    if source=='denoiser':
        if direct is None: raise ValueError('Frozen direct network required')
        centre=observed+direct(observed,0.,observed,sigma)
        return centre+tau*z,1
    raise ValueError('Unknown source')


def frozen_direct(state, device):
    spec=objective(state)
    if spec.get('source')!='denoiser': return None
    model,old=old_load(spec['direct_checkpoint'],device)
    if old['config'].get('followup05',{}).get('task')!='direct': raise ValueError('Source model is not direct restoration')
    return model.requires_grad_(False)


@torch.no_grad()
def integrate(model, value, observed, sigma, spec, steps=32, method='euler', start=0., end=1., intervention=None,geometry=None):
    if steps<1 or method not in ('euler','midpoint','rk4'): raise ValueError('Invalid integration setting')
    if start==end: return value.clone(),0
    v=value.clone(); calls=0; intervention=intervention or {}; injected=False
    path_length=torch.zeros(v.shape[0],device=v.device)
    h=(end-start)/steps
    def field(x,t):
        nonlocal calls
        calls+=1
        cond=condition_representation(observed,t,spec)
        window=intervention.get('condition_window')
        if window is not None and window[0]<=t<window[1]:
            cond=torch.zeros_like(cond) if intervention.get('condition_kind')=='zero' else blur(cond)
        return model(x,t,cond,sigma).float()
    for k in range(steps):
        t=start+k*h
        previous=v
        if 'state_time' in intervention and not injected and (t-intervention['state_time'])*h>=-1e-10:
            noise=intervention['noise']
            rms=v.square().flatten(1).mean(1).sqrt().clamp_min(1e-8)
            v=v+intervention.get('epsilon',.001)*rms[:,None,None,None]*noise
            injected=True
        k1=field(v,t)
        if method=='euler': v=v+h*k1
        elif method=='midpoint': v=v+h*field(v+h*k1/2,t+h/2)
        else:
            k2=field(v+h*k1/2,t+h/2); k3=field(v+h*k2/2,t+h/2); k4=field(v+h*k3,t+h)
            v=v+h*(k1+2*k2+2*k3+k4)/6
        if intervention.get('state_bf16'): v=v.to(torch.bfloat16).float()
        if geometry is not None: path_length+=(v-previous).square().flatten(1).mean(1).sqrt()
    if not torch.isfinite(v).all(): raise FloatingPointError('Nonfinite integrated state')
    if geometry is not None:
        displacement=(v-value).square().flatten(1).mean(1).sqrt()
        geometry.update(path_length_rms=float(path_length.mean()),displacement_rms=float(displacement.mean()),
                        path_length_ratio=float((path_length/displacement.clamp_min(1e-12)).mean()))
    return v,calls


@torch.no_grad()
def predict(model,state,observed,z,sigma,steps=8,method='euler',direct=None,intervention=None,geometry=None):
    spec=objective(state)
    if spec.get('task')=='direct': return observed+model(observed,0.,observed,sigma),1
    value,extra=initial(spec,observed,z,sigma,direct)
    result,calls=integrate(model,value,observed,sigma,spec,steps,method,intervention=intervention,geometry=geometry)
    return result,calls+extra


def noises(shape,image,seed,device):
    return fixed_noise(shape,image,'latent',seed).to(device)
