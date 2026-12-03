"""Float RGB metrics. Required metric failures are never silently ignored."""
import torch


class ImageMetrics:
    def __init__(self, device, perceptual=True, lpips=False):
        self.dists = None
        self.lpips = None
        if perceptual:
            from DISTS_pytorch import DISTS
            self.dists = DISTS().to(device).eval().requires_grad_(False)
        if lpips:
            import lpips as lpips_package
            self.lpips = lpips_package.LPIPS(net='alex').to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, reference, prediction):
        if reference.shape != prediction.shape or reference.ndim != 4 or reference.shape[1] != 3:
            raise ValueError('Expected matching Bx3xHxW')
        for image in (reference, prediction):
            if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                raise ValueError('Metrics require finite [0,1] images')
        mse = (reference.double() - prediction.double()).square().flatten(1).mean(1)
        result = {'psnr': -10 * torch.log10(mse)}
        if self.dists is not None:
            result['dists'] = self.dists(reference, prediction).reshape(-1)
        if self.lpips is not None:
            result['lpips'] = self.lpips(2*reference-1, 2*prediction-1).reshape(-1)
        return {name: value.detach().cpu().tolist() for name, value in result.items()}

