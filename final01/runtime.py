"""Objectives with clean-mixture observations, arbitrary time grids and model loading."""
from types import SimpleNamespace

import torch
from flow_matching.path import CondOTProbPath

from followup06.runtime import load_model as archived_load, objective as archived_objective, initial
from .model import ScalableUNet
from .protocol import implementation_hash, time_grid

OBJECTIVES = ({'source': 'latent'}, {'source': 'observed', 'tau': 0.}, {'source': 'observed', 'tau': .1}, {'task': 'direct'})


def check_objective(spec):
    if spec not in OBJECTIVES:
        raise ValueError('Unsupported Final01 objective: '+str(spec))
    return spec


def training_pair(clean, sigma_min, sigma_max, spec):
    """Same RNG order as the archived samplers: sigma, (clean-mixture mask), observation noise, latent, time."""
    objective = check_objective(spec['objective'])
    p = spec['zero_probability']
    if not 0 <= p < 1:
        raise ValueError('zero_probability must be in [0,1)')
    sigma = torch.empty(clean.shape[0], device=clean.device).uniform_(sigma_min, sigma_max)
    if p:
        sigma = sigma.masked_fill(torch.rand_like(sigma) < p, 0.)
    observed = clean+sigma[:, None, None, None]*torch.randn_like(clean)
    if objective.get('task') == 'direct':
        return SimpleNamespace(x_t=observed, t=torch.zeros(clean.shape[0], device=clean.device),
                               dx_t=clean-observed), observed, sigma
    z = torch.randn_like(clean)
    t = torch.rand(clean.shape[0], device=clean.device)
    source = z if objective['source'] == 'latent' else observed+objective['tau']*z
    return CondOTProbPath().sample(x_0=source, x_1=clean, t=t), observed, sigma


def load_model(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if 'final01' not in state['config']:
        model, state = archived_load(path, device)
        spec = archived_objective(state)
        if spec.get('condition', 'fixed') != 'fixed' or spec.get('observation', 'iid') != 'iid' or spec.get('source') == 'denoiser':
            raise ValueError('Final01 evaluates only fixed-condition, iid-noise archived models')
        return model, state
    if state['source_sha256'] != implementation_hash():
        raise ValueError('Final01 model source changed')
    cfg = state['config']
    model = ScalableUNet(cfg['base_channels'], cfg['final01']['levels']).to(device).eval()
    model.load_state_dict(state['model'])
    return model, state


def objective(state):
    cfg = state['config']
    if 'final01' in cfg:
        return check_objective(cfg['final01']['objective'])
    return archived_objective(state)


@torch.no_grad()
def integrate(model, value, observed, sigma, times, method='euler'):
    if method not in ('euler', 'rk4') or len(times) < 2 or times[0] != 0. or times[-1] != 1.:
        raise ValueError('Invalid integration setting')
    v = value.clone()
    calls = 0

    def field(x, t):
        nonlocal calls
        calls += 1
        return model(x, t, observed, sigma).float()
    for start, end in zip(times[:-1], times[1:]):
        h = end-start
        k1 = field(v, start)
        if method == 'euler':
            v = v+h*k1
        else:
            k2 = field(v+h*k1/2, start+h/2)
            k3 = field(v+h*k2/2, start+h/2)
            k4 = field(v+h*k3, end)
            v = v+h*(k1+2*k2+2*k3+k4)/6
    if not torch.isfinite(v).all():
        raise FloatingPointError('Nonfinite integrated state')
    return v, calls


@torch.no_grad()
def predict(model, state, observed, z, sigma, steps=8, method='euler', grid='uniform'):
    spec = objective(state)
    if spec.get('task') == 'direct':
        return observed+model(observed, 0., observed, sigma).float(), 1
    value, extra = initial(spec, observed, z, sigma)
    result, calls = integrate(model, value, observed, sigma, time_grid(steps, grid), method)
    return result, calls+extra


def path_target(spec, clean, observed, z, t):
    """State on the straight training path and its per-example velocity target (no direct models)."""
    if spec.get('task') == 'direct':
        raise ValueError('The direct network has no time-dependent field')
    source = z if spec.get('source', 'latent') == 'latent' else observed+spec.get('tau', 0.)*z
    times = t[:, None, None, None]
    return (1-times)*source+times*clean, clean-source
