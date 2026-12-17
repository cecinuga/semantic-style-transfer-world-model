"""Building blocks shared by the trained modules. No attention anywhere.

Two design rules shape every block here:

* Equivariance to motion. Everything is a convolution or a per-position operation,
  and downsampling is blurred first (Zhang, 2019): a bare stride-2 convolution
  aliases, so a sub-pixel camera move changes the output by more than a sub-pixel
  move, and texture "swims".
* Small Lipschitz constant. No hard decisions (argmax, thresholds): a small change
  of the input must give a small change of the output, or frames flicker.

LayerNorm2d normalises each position over its channels only. GroupNorm or
BatchNorm would mix statistics across the whole frame, which makes the output of a
pixel depend on what happens elsewhere in that frame, a source of flicker.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """LayerNorm over channels, independently at every position of a (B, C, H, W) map."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # One fused kernel on a channels-last view: the same normalisation as the textbook
        # mean / variance / divide sequence, but it keeps only the per-position mean and
        # 1/std for the backward pass instead of five full-size intermediate tensors. On a
        # channels-last input (the decoder) the permutes are free; the result keeps that layout.
        return F.layer_norm(x.permute(0, 2, 3, 1), x.shape[1:2], self.weight, self.bias, self.eps).permute(0, 3, 1, 2)


class BlurPool(nn.Module):
    """Anti-aliased stride-2 subsampling: a fixed [1 2 1] x [1 2 1] / 16 low-pass, then every other pixel."""

    def __init__(self, channels: int):
        super().__init__()
        k = torch.tensor([1.0, 2.0, 1.0])
        k = (k[:, None] * k[None, :]) / 16.0
        self.register_buffer("kernel", k.expand(channels, 1, 3, 3).clone(), persistent=False)
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(x, self.kernel, stride=2, groups=self.channels)


class ConvNeXtBlock(nn.Module):
    """Depthwise 7x7 -> LayerNorm -> pointwise expand -> GELU -> pointwise project, residual.

    The depthwise convolution mixes space, the pointwise layers mix channels: the
    ConvNeXt split, which costs about 8 C^2 parameters instead of 9 C^2 per 3x3 conv
    pair while seeing a 7x7 neighbourhood. With cin > dim the pointwise layers read extra
    channels next to the depthwise output.
    """

    def __init__(self, dim: int, expand: int = 4, layer_scale: float = 1e-6, kernel: int = 7, cin: int | None = None):
        super().__init__()
        cin = cin or dim
        self.dw = nn.Conv2d(dim, dim, kernel, padding=kernel // 2, groups=dim, padding_mode="reflect")
        self.norm = LayerNorm2d(cin)
        self.pw1 = nn.Conv2d(cin, expand * dim, 1)
        self.pw2 = nn.Conv2d(expand * dim, dim, 1)
        self.gamma = nn.Parameter(torch.full((dim,), layer_scale)) if layer_scale > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))
        if self.gamma is not None:
            h = h * self.gamma[:, None, None]
        return x + h


class Downsample(nn.Module):
    """LayerNorm -> 3x3 conv (change width) -> blurred stride 2."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.norm = LayerNorm2d(cin)
        self.conv = nn.Conv2d(cin, cout, 3, padding=1, padding_mode="reflect")
        self.pool = BlurPool(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.conv(self.norm(x)))


class FastGRN(nn.Module):
    """Drop-in for timm's GlobalResponseNorm (the GRN layer of ConvNeXt-V2), same maths, faster on a CPU.

    GRN scales each channel by its L2 norm over the frame divided by the mean of those norms.
    timm takes the norm with x.norm(dim=(H, W)) on a channels-last tensor; eager PyTorch runs
    that strided reduction slowly (about half of the frozen encoder's time at 480p). Squaring,
    summing and taking the square root gives the same value about 3.5x faster. The sum is done
    in float32 whatever the input type: in float16 a sum of tens of thousands of squares
    overflows (above 65504) as soon as the values average about 1.6, which norm() avoids by
    accumulating in float32 itself. Shares the original's weight and bias parameters.
    """

    def __init__(self, grn: nn.Module):
        super().__init__()
        self.weight, self.bias, self.eps = grn.weight, grn.bias, grn.eps
        self.spatial_dim, self.channel_dim, self.wb_shape = grn.spatial_dim, grn.channel_dim, grn.wb_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        g = (xf * xf).sum(dim=self.spatial_dim, keepdim=True).sqrt()
        n = (g / (g.mean(dim=self.channel_dim, keepdim=True) + self.eps)).to(x.dtype)
        return x + torch.addcmul(self.bias.view(self.wb_shape), self.weight.view(self.wb_shape), x * n)


def swap_grn(module: nn.Module) -> int:
    """Replace every timm GlobalResponseNorm inside `module` with a FastGRN (same weights). Returns how many.

    Only modules that have the attributes FastGRN reads are swapped, so a future timm that
    changes the class leaves its own (slower, still correct) layer in place.
    """
    try:
        from timm.layers.grn import GlobalResponseNorm
    except ImportError:
        return 0
    needed = ("weight", "bias", "eps", "spatial_dim", "channel_dim", "wb_shape")
    swaps = [(parent, name, child) for parent in module.modules() for name, child in parent.named_children()
             if isinstance(child, GlobalResponseNorm) and all(hasattr(child, a) for a in needed)]
    for parent, name, child in swaps:
        setattr(parent, name, FastGRN(child))
    return len(swaps)


def count_params(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)
