"""States of a real FM round trip (archived unconditional 64 px model, one validation image) for the animation and figures.

Usage: python roundtrip_states.py <imagenette2-320 folder>      (needs torch; runs the network, no training, no test image)
Writes roundtrip_states.npz next to this file.
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from recon01 import core as C  # noqa: E402

INDEX = 4                      # same validation photo as the still images in the deck (church)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
C.exact_arithmetic()
images = C.images('val', 64, 10, Path(sys.argv[1]), ROOT/'server_files/final01_results/final01/datasets/full/manifest.json')
x, path = images[INDEX]
x = x[None].to(device)
model = C.load_unconditional64(device)
field = C.Field(model, torch.zeros_like(x), 0.)


@torch.no_grad()
def states(start, steps, method, direction):
    """All intermediate states; the same update rules as recon01.core.encode / decode."""
    u, h, out = start.clone(), 1./steps, [start.clone()]
    ks = range(steps, 0, -1) if direction == 'encode' else range(steps)
    s = -1 if direction == 'encode' else 1
    for k in ks:
        t = k/steps
        if method == 'euler':
            u = u+s*h*field(u, t)
        else:
            u = u+s*h*field(u+s*h/2*field(u, t), t+s*h/2)
        out.append(u.clone())
    return torch.cat(out)


result = dict(image=path, x=x[0].cpu().numpy())
for name, steps, method in (('fine', 64, 'midpoint'), ('coarse', 4, 'euler')):
    e = states(x, steps, method, 'encode')
    d = states(e[-1:], steps, method, 'decode')
    # must equal the functions used for every number in the deck
    assert torch.equal(e[-1:], C.encode(field, x, steps, method)) and torch.equal(d[-1:], C.decode(field, e[-1:], steps, method))
    mse = float((d[-1:].double()-x.double()).square().mean())
    result.update({name+'_encode': e.cpu().numpy(), name+'_decode': d.cpu().numpy(), name+'_mse': mse, name+'_steps': steps, name+'_method': method})
    print(name, method, steps, 'MSE %.3g' % mse)
# velocity error at t = 0.5 for the problem slide of Experiment 5
z = C.noise(x.shape[1:], path, 'latent').to(x)[None]
xt = .5*z+.5*x
with torch.no_grad():
    v = field(xt, .5)
result.update(v_xt=xt[0].cpu().numpy(), v_target=(x-z)[0].cpu().numpy(), v_pred=v[0].cpu().numpy(), v_mse=float((v-(x-z)).double().square().mean()))
print('velocity MSE at t = 0.5: %.4f' % result['v_mse'], path)
np.savez_compressed(HERE/'roundtrip_states.npz', **result)
