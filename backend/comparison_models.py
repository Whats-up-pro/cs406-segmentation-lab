"""Binary segmentation architectures for the matched CS406 comparison.

U-Net: Ronneberger et al., arXiv:1505.04597 (valid convolutions and crop skips).
EGE-UNet: Ruan et al., arXiv:2307.08473, official JCruan519/EGE-UNet
configuration (GHPA, five GABs, auxiliary mask heads). Both return logits.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def _center_crop(x, height, width):
    top = (x.shape[-2] - height) // 2
    left = (x.shape[-1] - width) // 2
    return x[..., top:top + height, left:left + width]


def _valid_block(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3), nn.ReLU(inplace=True),
                         nn.Conv2d(out_channels, out_channels, 3), nn.ReLU(inplace=True))


class OriginalUNet(nn.Module):
    """2015 topology with RGB input and one binary logit; no batch normalization."""
    def __init__(self):
        super().__init__()
        channels = (64, 128, 256, 512, 1024)
        self.encoder = nn.ModuleList(_valid_block(a, b) for a, b in zip((3,) + channels, channels))
        self.up = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, stride=2)
                                for a, b in reversed(list(zip(channels, channels[1:]))))
        self.decoder = nn.ModuleList(_valid_block(2 * a, a) for a in reversed(channels[:-1]))
        self.head = nn.Conv2d(channels[0], 1, 1)

    def forward_tile(self, x):
        skips = []
        for block in self.encoder[:-1]:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.encoder[-1](x)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            x = up(x)
            x = block(torch.cat((_center_crop(skip, *x.shape[-2:]), x), dim=1))
        return self.head(x)

    @staticmethod
    def tile_size(size):
        # A valid tile of size 16*k+12 emits 16*k-172 contiguous predictions.
        return 16 * math.ceil((size + 172) / 16) + 12

    def forward(self, x):
        height, width = x.shape[-2:]
        dw, dh = self.tile_size(width) - width, self.tile_size(height) - height
        # Index reflection works even for very small images and matches reflect padding.
        def mirror_indices(n, extra):
            if n == 1:
                return torch.zeros(n + extra, dtype=torch.long, device=x.device)
            idx = torch.arange(n + extra, device=x.device) - extra // 2
            idx = idx.remainder(2 * (n - 1))
            return torch.minimum(idx, 2 * (n - 1) - idx)
        tile = x.index_select(-2, mirror_indices(height, dh)).index_select(-1, mirror_indices(width, dw))
        return _center_crop(self.forward_tile(tile), height, width)


class ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


def _resize(x, hw):
    return F.interpolate(x, size=hw, mode='bilinear', align_corners=True)


class MultiAxisAttention(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        c = in_channels // 4
        self.maps = nn.ParameterList([
            nn.Parameter(torch.ones(1, c, 8, 8)),
            nn.Parameter(torch.ones(1, 1, c, 8)),
            nn.Parameter(torch.ones(1, 1, c, 8)),
        ])
        self.xy = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c), nn.GELU(), nn.Conv2d(c, c, 1))
        self.axes = nn.ModuleList(nn.Sequential(nn.Conv1d(c, c, 3, padding=1, groups=c),
                                                nn.GELU(), nn.Conv1d(c, c, 1)) for _ in range(2))
        self.local = nn.Sequential(nn.Conv2d(c, c, 1), nn.GELU(), nn.Conv2d(c, c, 3, padding=1, groups=c))
        self.norm = ChannelNorm(in_channels, eps=1e-6)
        self.merge = nn.Sequential(ChannelNorm(in_channels, eps=1e-6),
                                   nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels),
                                   nn.GELU(), nn.Conv2d(in_channels, out_channels, 1))

    def forward(self, x):
        xy, h, w, local = self.norm(x).chunk(4, dim=1)
        xy = xy * self.xy(_resize(self.maps[0], xy.shape[-2:]))
        h_gain = self.axes[0](_resize(self.maps[1], (h.shape[1], h.shape[2])).squeeze(0))
        w_gain = self.axes[1](_resize(self.maps[2], (w.shape[1], w.shape[3])).squeeze(0))
        return self.merge(torch.cat([xy, h * h_gain.unsqueeze(-1),
                                     w * w_gain.unsqueeze(-2), self.local(local)], dim=1))


class AggregationBridge(nn.Module):
    def __init__(self, high, low):
        super().__init__()
        self.projection = nn.Conv2d(high, low, 1)
        channels = low // 2 + 1
        self.parts = nn.ModuleList(nn.Sequential(ChannelNorm(channels, eps=1e-6),
            nn.Conv2d(channels, channels, 3, padding=d, dilation=d, groups=channels)) for d in (1, 2, 5, 7))
        self.merge = nn.Sequential(ChannelNorm(4 * channels, eps=1e-6), nn.Conv2d(4 * channels, low, 1))

    def forward(self, high, low, mask):
        high_parts = _resize(self.projection(high), low.shape[-2:]).chunk(4, dim=1)
        low_parts = low.chunk(4, dim=1)
        return self.merge(torch.cat([part(torch.cat((h, l, mask), dim=1))
                                     for part, h, l in zip(self.parts, high_parts, low_parts)], dim=1))


class EGEUNet(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (8, 16, 24, 32, 48, 64)
        self.encoder = nn.ModuleList()
        for i, (a, b) in enumerate(zip((3,) + channels, channels)):
            self.encoder.append(nn.Conv2d(a, b, 3, padding=1) if i < 3 else MultiAxisAttention(a, b))
        self.enorm = nn.ModuleList(nn.GroupNorm(4, c) for c in channels[:-1])
        self.decoder, self.dnorm, self.bridges, self.aux = (nn.ModuleList() for _ in range(4))
        for i, (a, b) in enumerate(reversed(list(zip(channels, channels[1:])))):
            self.decoder.append(MultiAxisAttention(b, a) if i < 3 else nn.Conv2d(b, a, 3, padding=1))
            self.dnorm.append(nn.GroupNorm(4, a))
            self.bridges.append(AggregationBridge(b, a))
            self.aux.append(nn.Conv2d(a, 1, 1))
        self.head = nn.Conv2d(8, 1, 1)
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Conv1d)):
                fan_out = math.prod(layer.kernel_size) * layer.out_channels
                if isinstance(layer, nn.Conv2d):
                    fan_out //= layer.groups
                    nn.init.zeros_(layer.bias)
                nn.init.normal_(layer.weight, std=math.sqrt(2 / fan_out))

    def forward(self, x, auxiliary=False):
        hw = x.shape[-2:]
        skips = []
        for block, norm in zip(self.encoder, self.enorm):
            x = F.gelu(F.max_pool2d(norm(block(x)), 2))
            skips.append(x)
        high = x = F.gelu(self.encoder[-1](x))
        masks = []
        for i, (skip, block, norm, bridge, head) in enumerate(zip(
                reversed(skips), self.decoder, self.dnorm, self.bridges, self.aux)):
            x = norm(block(x))
            if i:
                x = _resize(x, skip.shape[-2:])
            x = F.gelu(x)
            mask = head(x)
            high = bridge(high, skip, mask)
            x = x + high
            if auxiliary:
                masks.append(_resize(mask, hw))
        logits = _resize(self.head(x), hw)
        return (logits, masks) if auxiliary else logits


def build_model(name):
    return {'ege_unet': EGEUNet, 'unet2015': OriginalUNet}[name]()
