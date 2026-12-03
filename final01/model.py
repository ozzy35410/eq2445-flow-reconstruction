"""U-Net with a configurable number of resolution levels.

levels=2 reproduces the archived ConditionalUNet topology exactly (same blocks, widths and parameter count);
extra levels keep the coarsest feature map at the same relative size for 128/256-pixel images.
"""
import torch
from torch import nn
from torch.nn import functional as F

from eq2445.model import FourierEmbedding, ResBlock


def level_widths(base_channels, levels):
    return [base_channels*min(2**i, 4) for i in range(levels)]


class ScalableUNet(nn.Module):
    def __init__(self, base_channels=32, levels=2):
        super().__init__()
        c = base_channels
        if c < 8 or c % 8:
            raise ValueError('base_channels must be a positive multiple of eight')
        if not 2 <= levels <= 5:
            raise ValueError('levels must be between 2 and 5')
        e = c*4
        widths = level_widths(c, levels)
        following = widths[1:]+[4*c]
        self.levels = levels
        self.fourier = FourierEmbedding(c)
        self.embedding = nn.Sequential(nn.Linear(c*2, e), nn.SiLU(), nn.Linear(e, e))
        self.input = nn.Conv2d(6, c, 3, padding=1)
        self.encoders = nn.ModuleList(ResBlock(w, w, e) for w in widths)
        self.downs = nn.ModuleList(nn.Conv2d(w, n, 4, stride=2, padding=1) for w, n in zip(widths, following))
        self.middle = ResBlock(4*c, 4*c, e)
        self.decoders = nn.ModuleList(ResBlock(n+w, w, e) for w, n in zip(widths, following))
        self.output = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, x, t, condition, sigma):
        if x.shape != condition.shape or x.ndim != 4 or x.shape[1] != 3:
            raise ValueError('Expected matching Bx3xHxW state and condition')
        factor = 2**self.levels
        if x.shape[-1] % factor or x.shape[-2] % factor:
            raise ValueError('Spatial dimensions must be divisible by %d' % factor)
        t = torch.as_tensor(t, device=x.device, dtype=x.dtype).expand(x.shape[0])
        sigma = torch.as_tensor(sigma, device=x.device, dtype=x.dtype).expand(x.shape[0])
        emb = self.embedding(torch.cat((self.fourier(t), self.fourier(sigma)), dim=1))
        h = self.input(torch.cat((x, condition), dim=1))
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            h = encoder(h, emb)
            skips.append(h)
            h = down(h)
        h = self.middle(h, emb)
        for decoder, skip in zip(reversed(self.decoders), reversed(skips)):
            h = F.interpolate(h, size=skip.shape[-2:], mode='nearest')
            h = decoder(torch.cat((h, skip), dim=1), emb)
        return self.output(h)


def from_archived_state(state_dict):
    """Rename an archived two-level ConditionalUNet state dict to ScalableUNet(levels=2) keys."""
    mapping = {'enc1.': 'encoders.0.', 'enc2.': 'encoders.1.', 'down1.': 'downs.0.', 'down2.': 'downs.1.',
               'dec1.': 'decoders.0.', 'dec2.': 'decoders.1.'}
    result = {}
    for key, value in state_dict.items():
        new = key
        for old, replacement in mapping.items():
            if key.startswith(old):
                new = replacement+key[len(old):]
        result[new] = value
    return result
