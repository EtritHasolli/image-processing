"""SRResNet generator (Ledig et al., CVPR 2017) exactly as defined in Lornatang/SRGAN-PyTorch
(model.py @ da74ea5). The same architecture is used for SRResNet (MSE-trained) and SRGAN
(perceptual + adversarial loss); only the weights differ.

Pre/post-processing in that repo's inference.py / imgproc.py:
  cv2.imread (BGR uint8) -> float32 / 255 -> BGR2RGB -> NCHW tensor in [0, 1]
  (no mean/std normalisation, no [-1, 1] scaling); the network clamps its output to [0, 1].
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn


class _ResidualConvBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.rcb = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return x + self.rcb(x)


class _UpsampleBlock(nn.Module):
    def __init__(self, channels: int, upscale_factor: int) -> None:
        super().__init__()
        self.upsample_block = nn.Sequential(
            nn.Conv2d(channels, channels * upscale_factor ** 2, 3, 1, 1),
            nn.PixelShuffle(upscale_factor),
            nn.PReLU(),
        )

    def forward(self, x):
        return self.upsample_block(x)


class SRResNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, channels=64, num_rcb=16, upscale=4):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels, channels, 9, 1, 4), nn.PReLU())
        self.trunk = nn.Sequential(*[_ResidualConvBlock(channels) for _ in range(num_rcb)])
        self.conv2 = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
                                   nn.BatchNorm2d(channels))
        self.upsampling = nn.Sequential(*[_UpsampleBlock(channels, 2)
                                          for _ in range(int(math.log2(upscale)))])
        self.conv3 = nn.Conv2d(channels, out_channels, 9, 1, 4)

    def forward(self, x):
        conv1 = self.conv1(x)
        x = self.conv2(self.trunk(conv1)) + conv1
        x = self.conv3(self.upsampling(x))
        return torch.clamp(x, 0.0, 1.0)


class TiledConv2d(nn.Module):
    """Evaluate a stride-1, 'same'-padded Conv2d in spatial tiles with a halo of real context.

    Mathematically identical to the wrapped conv (only float summation order may differ). Used
    on CPU only: PyTorch for macOS arm64 has no oneDNN and lowers convolutions to im2col; for the
    final 9x9 64->3 conv at 480x320 the ~3.2 GB im2col buffer thrashes an 8 GB machine
    (35-110 s per image instead of ~0.3 s)."""

    def __init__(self, conv: nn.Conv2d, tile: int = 80):
        super().__init__()
        assert conv.stride == (1, 1) and conv.padding[0] == conv.kernel_size[0] // 2
        self.conv, self.tile, self.halo = conv, tile, conv.kernel_size[0] // 2

    def forward(self, x):
        n, _, h, w = x.shape
        t, p = self.tile, self.halo
        if h <= t and w <= t:
            return self.conv(x)
        out = x.new_empty(n, self.conv.out_channels, h, w)
        for y0 in range(0, h, t):
            for x0 in range(0, w, t):
                y1, x1 = min(y0 + t, h), min(x0 + t, w)
                ya, xa, yb, xb = max(y0 - p, 0), max(x0 - p, 0), min(y1 + p, h), min(x1 + p, w)
                o = self.conv(x[..., ya:yb, xa:xb])
                out[..., y0:y1, x0:x1] = o[..., y0 - ya:y1 - ya, x0 - xa:x1 - xa]
        return out


def load_srresnet(weights: Path | str, device: torch.device) -> SRResNet:
    """Load a Lornatang checkpoint strictly (the upstream loader silently skips mismatched keys)."""
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}  # saved from a torch.compile'd model
    model = SRResNet(upscale=4)
    model.load_state_dict(sd, strict=True)
    if device.type == "cpu":
        model.conv3 = TiledConv2d(model.conv3)  # see TiledConv2d: CPU memory workaround, same maths
    return model.eval().to(device)
