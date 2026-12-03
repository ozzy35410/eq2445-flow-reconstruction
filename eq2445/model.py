"""Compact U-Net with image, time and observation-noise conditioning."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class FourierEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer('frequency', torch.logspace(0, 3, width // 2))

    def forward(self, value):
        angles = 2 * math.pi * value[:, None] * self.frequency[None]
        return torch.cat((angles.sin(), angles.cos()), dim=1)


class ResBlock(nn.Module):
    def __init__(self, incoming, outgoing, embed_width):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, incoming)
        self.conv1 = nn.Conv2d(incoming, outgoing, 3, padding=1)
        self.embed = nn.Linear(embed_width, outgoing)
        self.norm2 = nn.GroupNorm(8, outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1)
        self.skip = nn.Conv2d(incoming, outgoing, 1) if incoming != outgoing else nn.Identity()

    def forward(self, x, embedding):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.embed(F.silu(embedding))[:, :, None, None]
        return self.skip(x) + self.conv2(F.silu(self.norm2(h)))


class ConditionalUNet(nn.Module):
    def __init__(self, base_channels=32):
        super().__init__()
        c = base_channels
        if c < 8 or c % 8:
            raise ValueError('base_channels must be a positive multiple of eight')
        e = c * 4
        self.fourier = FourierEmbedding(c)
        self.embedding = nn.Sequential(nn.Linear(c * 2, e), nn.SiLU(), nn.Linear(e, e))
        self.input = nn.Conv2d(6, c, 3, padding=1)
        self.enc1 = ResBlock(c, c, e)
        self.down1 = nn.Conv2d(c, 2*c, 4, stride=2, padding=1)
        self.enc2 = ResBlock(2*c, 2*c, e)
        self.down2 = nn.Conv2d(2*c, 4*c, 4, stride=2, padding=1)
        self.middle = ResBlock(4*c, 4*c, e)
        self.dec2 = ResBlock(6*c, 2*c, e)
        self.dec1 = ResBlock(3*c, c, e)
        self.output = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, x, t, condition, sigma):
        if x.shape != condition.shape or x.ndim != 4 or x.shape[1] != 3:
            raise ValueError('Expected matching Bx3xHxW state and condition')
        if x.shape[-1] % 4 or x.shape[-2] % 4:
            raise ValueError('Spatial dimensions must be divisible by four')
        t = torch.as_tensor(t, device=x.device, dtype=x.dtype).expand(x.shape[0])
        sigma = torch.as_tensor(sigma, device=x.device, dtype=x.dtype).expand(x.shape[0])
        emb = self.embedding(torch.cat((self.fourier(t), self.fourier(sigma)), dim=1))
        h1 = self.enc1(self.input(torch.cat((x, condition), dim=1)), emb)
        h2 = self.enc2(self.down1(h1), emb)
        h = self.middle(self.down2(h2), emb)
        h = F.interpolate(h, size=h2.shape[-2:], mode='nearest')
        h = self.dec2(torch.cat((h, h2), dim=1), emb)
        h = F.interpolate(h, size=h1.shape[-2:], mode='nearest')
        h = self.dec1(torch.cat((h, h1), dim=1), emb)
        return self.output(h)

