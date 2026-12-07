"""SRCNN (Dong et al., TPAMI 2016), 9-5-5 configuration with n1=64, n2=32 filters.

Operates on the Y channel of the bicubic-upsampled LR image. "Same" zero padding keeps the
output the same size as the input.
"""
# =============================================================================
# WHAT THIS FILE DOES: defines SRCNN, the small 3-layer CNN that we train ourselves.
#   It does NOT enlarge the image: it sharpens the bicubic-enlarged image (Y channel only).
# MOST IMPORTANT PARTS (for the presentation):
#   - SRCNN.__init__: the 3 conv layers (9x9 -> 5x5 -> 5x5) and how weights start
#   - SRCNN.forward: conv + ReLU, conv + ReLU, conv  (about 57k parameters in total)
#   - srcnn_forward_tiled: runs big images in pieces, same result as one full pass
# =============================================================================
from __future__ import annotations

import torch
from torch import nn


# [SLIDE 6] The SRCNN network
class SRCNN(nn.Module):
    def __init__(self, n1: int = 64, n2: int = 32, f1: int = 9, f2: int = 5, f3: int = 5):
        super().__init__()
        # nn.Conv2d(in_channels, out_channels, kernel_size, padding)
        # padding = kernel // 2 ("same" padding) keeps the output the same size as the input
        # Layer 1 - patch extraction: 1 channel (Y) -> 64 feature maps, 9x9 filters
        self.conv1 = nn.Conv2d(1, n1, f1, padding=f1 // 2)
        # Layer 2 - non-linear mapping: 64 -> 32 feature maps, 5x5 filters
        self.conv2 = nn.Conv2d(n1, n2, f2, padding=f2 // 2)
        # Layer 3 - reconstruction: 32 -> 1 channel (the sharper Y image), 5x5 filters
        self.conv3 = nn.Conv2d(n2, 1, f3, padding=f3 // 2)
        self.relu = nn.ReLU(inplace=True)  # ReLU = max(0, x), the non-linearity
        # He init for the ReLU layers; small Gaussian for the linear reconstruction layer
        # (He / Kaiming init picks starting weights that suit ReLU, so training starts stable)
        for m in (self.conv1, self.conv2):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
        nn.init.normal_(self.conv3.weight, std=1e-3)
        nn.init.zeros_(self.conv3.bias)

    # receptive-field radius: (9 - 1)/2 + (5 - 1)/2 + (5 - 1)/2 = 8
    # (each output pixel depends on input pixels up to 8 px away -> used as the tile "halo")
    HALO = 8

    # forward() = what happens to an image when it goes through the network
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))  # step 1: extract features
        x = self.relu(self.conv2(x))  # step 2: map them to high-res features
        return self.conv3(x)          # step 3: rebuild the image (no ReLU on the last layer)


# Processes big images in tiles to save memory. Each tile gets 8 extra pixels of real
# neighbours (the halo), so the result is exactly the same as running the whole image at once.
@torch.no_grad()  # no gradients needed: we only run the model, we don't train it here
def srcnn_forward_tiled(model: SRCNN, y: torch.Tensor, tile: int = 512) -> torch.Tensor:
    """Run SRCNN on a (1, 1, H, W) tensor in tiles; bit-for-bit equivalent to a full-image pass
    (each tile gets an 8-px halo of real context, and zero padding only at true image borders)."""
    _, _, h, w = y.shape
    if h <= tile and w <= tile:  # small image: just run it in one go
        return model(y)
    out = torch.empty_like(y)
    p = SRCNN.HALO
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            # (y0, x0)-(y1, x1) = the tile we want; (ya, xa)-(yb, xb) = tile + halo around it
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            ya, xa = max(y0 - p, 0), max(x0 - p, 0)
            yb, xb = min(y1 + p, h), min(x1 + p, w)
            o = model(y[..., ya:yb, xa:xb])
            # keep only the centre of the result (throw the halo away)
            out[..., y0:y1, x0:x1] = o[..., y0 - ya:y1 - ya, x0 - xa:x1 - xa]
    return out
