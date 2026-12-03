"""A direct residual baseline and frozen FM model inference."""
from types import SimpleNamespace
import torch
from eq2445.model import ConditionalUNet
from eq2445.flow import training_pair as baseline_pair
from followup04.runtime import load_model as load_frozen,solve
from .protocol import implementation_hash


def direct_pair(clean,low,high):
    # Match the baseline's observation draws and RNG consumption exactly.
    path,observed,sigma=baseline_pair(clean,low,high)
    return SimpleNamespace(x_t=observed,t=torch.zeros_like(path.t),dx_t=clean-observed),observed,sigma


def load_model(path,device):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if 'followup05' not in state['config']:return load_frozen(path,device)
    if state['source_sha256']!=implementation_hash():raise ValueError('Followup05 model implementation changed')
    task=state['config']['followup05']['task']
    if task not in ('direct','latent_flow'):raise ValueError('Unknown trained objective')
    model=ConditionalUNet(state['config']['base_channels']).to(device).eval()
    model.load_state_dict(state['model']);return model,state


@torch.no_grad()
def predict(model,state,observed,latent,sigma,variant):
    cfg=state['config'];task=cfg.get('followup05',{}).get('task','legacy_flow')
    if task=='direct':
        if variant['method']!='direct' or variant['ode_steps']!=0:raise ValueError('Direct restoration uses one network call')
        return observed+model(observed,0.,observed,sigma).float(),1
    mode=cfg.get('research',{}).get('mode','conditional_latent')
    if mode=='unconditional_latent':raise ValueError('Unconditional samples are not paired restoration')
    source=observed+cfg.get('followup04',{}).get('source_jitter',0.)*latent if mode=='conditional_observed' else latent
    return solve(model,source,observed,sigma,variant['method'],variant['ode_steps'],variant.get('grid','uniform'))
