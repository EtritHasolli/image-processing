"""SRCNN (Dong et al., TPAMI 2016), 9-5-5 configuration with n1=64, n2=32 filters.

Operates on the Y channel of the bicubic-upsampled LR image. "Same" zero padding keeps the
output the same size as the input.
"""
from __future__ import annotations

import torch
from torch import nn


class SRCNN(nn.Module):
    def __init__(self, n1: int = 64, n2: int = 32, f1: int = 9, f2: int = 5, f3: int = 5):
        super().__init__()
        self.conv1 = nn.Conv2d(1, n1, f1, padding=f1 // 2)
        self.conv2 = nn.Conv2d(n1, n2, f2, padding=f2 // 2)
        self.conv3 = nn.Conv2d(n2, 1, f3, padding=f3 // 2)
        self.relu = nn.ReLU(inplace=True)
        # He init for the ReLU layers; small Gaussian for the linear reconstruction layer
        for m in (self.conv1, self.conv2):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
        nn.init.normal_(self.conv3.weight, std=1e-3)
        nn.init.zeros_(self.conv3.bias)

    # receptive-field radius: (9 - 1)/2 + (5 - 1)/2 + (5 - 1)/2 = 8
    HALO = 8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        return self.conv3(x)


@torch.no_grad()
def srcnn_forward_tiled(model: SRCNN, y: torch.Tensor, tile: int = 512) -> torch.Tensor:
    """Run SRCNN on a (1, 1, H, W) tensor in tiles; bit-for-bit equivalent to a full-image pass
    (each tile gets an 8-px halo of real context, and zero padding only at true image borders)."""
    _, _, h, w = y.shape
    if h <= tile and w <= tile:
        return model(y)
    out = torch.empty_like(y)
    p = SRCNN.HALO
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            ya, xa = max(y0 - p, 0), max(x0 - p, 0)
            yb, xb = min(y1 + p, h), min(x1 + p, w)
            o = model(y[..., ya:yb, xa:xb])
            out[..., y0:y1, x0:x1] = o[..., y0 - ya:y1 - ya, x0 - xa:x1 - xa]
    return out
