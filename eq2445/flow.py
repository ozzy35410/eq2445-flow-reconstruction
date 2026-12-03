"""Use Meta's path and ODE solver; count actual vector field evaluations."""
import torch
from flow_matching.path import CondOTProbPath
from flow_matching.solver import ODESolver


def training_pair(clean, sigma_min, sigma_max):
    sigma = torch.empty(clean.shape[0], device=clean.device).uniform_(sigma_min, sigma_max)
    condition = clean + sigma[:, None, None, None] * torch.randn_like(clean)
    latent = torch.randn_like(clean)  # independent of observation noise
    t = torch.rand(clean.shape[0], device=clean.device)
    path = CondOTProbPath().sample(x_0=latent, x_1=clean, t=t)
    return path, condition, sigma


@torch.no_grad()
def reconstruct(model, observed, sigma, initial, steps=32, method='euler'):
    """No clean target is accepted here: reconstruction cannot access it."""
    if steps < 1 or method not in ('euler', 'midpoint'):
        raise ValueError('Use positive steps and euler/midpoint')
    if observed.shape != initial.shape:
        raise ValueError('Observation and latent shapes differ')
    nfe = 0

    def velocity(x, t):
        nonlocal nfe
        nfe += 1
        return model(x, t, observed, sigma)

    result = ODESolver(velocity_model=velocity).sample(
        x_init=initial, step_size=1.0/steps, method=method,
        time_grid=torch.tensor([0., 1.], device=initial.device),
    )
    if not torch.isfinite(result).all():
        raise FloatingPointError('Non-finite reconstruction')
    return result, nfe

