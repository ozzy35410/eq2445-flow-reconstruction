"""Flow integration, deliberately lossy controls and checkpoint compatibility."""
from contextlib import nullcontext
import math
import torch
from flow_matching.path import CondOTProbPath
from flow_matching.solver import ODESolver
from eq2445.train import source_fingerprint
from .protocol import research_hash, validate_research, nfe


def training_pair(clean, sigma_min, sigma_max, spec):
    validate_research(spec)
    sigma = torch.empty(clean.shape[0], device=clean.device).uniform_(sigma_min, sigma_max)
    if spec['zero_probability']:
        sigma = sigma.masked_fill(torch.rand_like(sigma) < spec['zero_probability'], 0.)
    observation = clean + sigma[:, None, None, None]*torch.randn_like(clean)
    latent = torch.randn_like(clean)
    t = torch.rand(clean.shape[0], device=clean.device)
    initial = observation if spec['mode']=='conditional_observed' else latent
    path = CondOTProbPath().sample(x_0=initial, x_1=clean, t=t)
    if spec['mode']=='unconditional_latent':
        return path, torch.zeros_like(clean), torch.zeros_like(sigma)
    return path, observation, sigma


def check_checkpoint(state):
    expected = research_hash() if 'research' in state['config'] else source_fingerprint()
    if state['source_sha256'] != expected:
        raise ValueError('Checkpoint implementation fingerprint changed')
    if 'research' in state['config']:
        validate_research(state['config']['research'])


def arithmetic(device, precision):
    if precision == 'fp32':
        return nullcontext()
    if precision != 'bf16' or device.type != 'cuda' or not torch.cuda.is_bf16_supported():
        raise ValueError('BF16 case requires a CUDA device with BF16 support')
    return torch.autocast(device_type='cuda', dtype=torch.bfloat16)


@torch.no_grad()
def integrate(model, initial, condition, sigma, steps, method, precision='fp32', reverse=False):
    """Reverse via s↦1-s, so the public solver always integrates from 0 to 1.

    The state is never clipped along either trajectory. Only scored/displayed
    outputs are clipped by the evaluator.
    """
    expected = nfe(method, steps)
    calls = 0
    def velocity(x, t):
        nonlocal calls
        calls += 1
        value = model(x, 1-t if reverse else t, condition, sigma)
        return -value if reverse else value
    with arithmetic(initial.device, precision):
        result = ODESolver(velocity_model=velocity).sample(
            x_init=initial, step_size=1./steps, method=method,
            time_grid=torch.tensor([0., 1.], device=initial.device))
    if calls != expected or not torch.isfinite(result).all():
        raise FloatingPointError('Nonfinite ODE result or unexpected NFE')
    return result, calls


def symmetric_quantize(value, bits, clip=None):
    """Float simulation: no packed integer kernels or measured bitstream."""
    if not isinstance(bits, int) or not 2 <= bits <= 16:
        raise ValueError('bits must be an integer from 2 to 16')
    if not torch.isfinite(value).all():
        raise ValueError('Nonfinite quantizer input')
    radius = float(value.abs().max()) if clip is None else float(clip)
    if not math.isfinite(radius) or radius < 0 or (clip is not None and radius == 0):
        raise ValueError('Invalid quantization range')
    if radius == 0:
        return value.clone(), dict(step=0., clipped_fraction=0.)
    step = radius/(2**(bits-1)-1)
    clipped = value.clamp(-radius, radius)
    decoded = torch.round(clipped/step)*step
    return decoded, dict(step=step, clipped_fraction=float((value.abs()>radius).float().mean()))


@torch.no_grad()
def quantize_weights(model, bits):
    """Per-tensor symmetric quantization of learned weights/biases; buffers stay FP32."""
    squared, elements = 0., 0
    for parameter in model.parameters():
        changed, _ = symmetric_quantize(parameter, bits)
        squared += float((changed.double()-parameter.double()).square().sum())
        elements += parameter.numel()
        parameter.copy_(changed)
    return dict(bits=bits, parameters=elements, weight_mse=squared/elements,
                nominal_parameter_bits=elements*bits, actual_storage_dtype='float32',
                implementation='fake quantization; no storage/speed claim')
