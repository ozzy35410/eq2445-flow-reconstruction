"""Loading Final02 checkpoints (raw or EMA weights) and sampling with the Final01 integrator."""
import torch

from followup06.runtime import initial
from final01.model import ScalableUNet
from final01.protocol import time_grid
from final01.runtime import check_objective, integrate, path_target  # noqa: F401  (path_target re-exported)
from .protocol import implementation_hash

WEIGHTS = ('ema', 'raw')


def load_model(path, device, weights='ema'):
    if weights not in WEIGHTS:
        raise ValueError('weights must be ema or raw')
    state = torch.load(path, map_location='cpu', weights_only=True)
    cfg = state['config']
    if 'final02' not in cfg:
        raise ValueError('Not a Final02 checkpoint')
    if state['source_sha256'] != implementation_hash():
        raise ValueError('Final02 model source changed')
    model = ScalableUNet(cfg['base_channels'], cfg['final02']['levels']).to(device).eval()
    model.load_state_dict(state['ema' if weights == 'ema' else 'model'])
    return model, state


def objective(state):
    return check_objective(state['config']['final02']['objective'])


@torch.no_grad()
def predict(model, state, observed, z, sigma, steps=8, method='euler', grid='uniform'):
    spec = objective(state)
    if spec.get('task') == 'direct':
        return observed+model(observed, 0., observed, sigma).float(), 1
    value, extra = initial(spec, observed, z, sigma)
    result, calls = integrate(model, value, observed, sigma, time_grid(steps, grid), method)
    return result, calls+extra
