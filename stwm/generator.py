"""The generator G: kept coarse bands + world code -> the detail the shape predicts, and how much texture to leave.
No attention, no noise inside.

    input   s (C ch) + guide maps (log cutoff, outlines, fixed cells)  --1x1-->  width
    body    ConvNeXt blocks (7x7 depthwise, LayerNorm, FiLM from the world code, pointwise MLP)
            at one or more resolutions: level i runs at 1/2^i of the latent grid
    head    LayerNorm, then two 1x1 convolutions to C channels:
                mean m    zero-initialised       the part of the detail that follows from the shape and the world
                gain a    initialised to 1       how much of the world's texture t fills the rest, per cell and channel

    the detail G writes is  m + a t,  t a random texture of the world, made of its own pieces (world.world_texture)

At step 0 (m = 0, a = 1) the output is the kept bands plus a full-strength texture of the target world: the best answer
known without training, which G then improves. It has to learn only what no statistic of the world can know: which
detail this shape implies. Where the shape decides nothing the best it can do is a = 1, and where it decides
everything, a = 0.

Why the texture is added at the end and never enters G: t is noise to G's prediction, and one pass of G then serves any
number of samples (they differ in t alone), which training needs (scores.energy_score) and video likes: the only random
thing in a clip is a map drawn once and carried along the motion.

FiLM (Perez et al., 2018): after each block's LayerNorm, x <- (1 + gamma(w)) x + beta(w), with gamma
and beta from a small MLP of the world code. Code and texture are the only ways the world enters, and neither can
carry layout (the code is an orderless statistic, the texture's pieces come from random places), so the same G serves
every world.

Levels make the generator general across resolutions. The receptive field of one level of n blocks
of k x k is 1 + n (k - 1) cells; at 128 px training crops (16 x 16 cells) one level of 6 blocks
(37 cells) already sees the whole crop. Higher-resolution training needs the field to grow with the
frame, so a deeper config adds a level: blocks = [2, 4] runs 2 blocks at full grid resolution, then
a blurred stride-2 step and 4 blocks at half resolution, then bilinear upsampling with a skip. The
receptive field then doubles for the blocks below.

Older checkpoints: version 1.1 had noise channels at the input and no texture, version 1.0 had neither. Both still load
(noise_channels, texture=False) and run at inference.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from stwm_utils.nn import ConvNeXtBlock, Downsample, LayerNorm2d

from .world import GUIDE_CHANNELS


class FiLMBlock(ConvNeXtBlock):
    """A ConvNeXt block whose normalised features are scaled and shifted by the world code."""

    def forward(self, x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        u = self.norm(self.dw(x)) * (1 + gamma[..., None, None]) + beta[..., None, None]
        h = self.pw2(F.gelu(self.pw1(u)))
        if self.gamma is not None:
            h = h * self.gamma[:, None, None]
        return x + h


class Generator(nn.Module):
    """widths[i] channels and blocks[i] FiLM blocks at level i (1/2^i of the latent grid)."""

    def __init__(self, channels: int, code_dim: int, widths=(128,), blocks=(6,), expand: int = 4, kernel: int = 7,
                 film_hidden: int = 128, layer_scale: float = 0.1, noise_channels: int = 0, texture: bool = True):
        super().__init__()
        assert len(widths) == len(blocks) and len(widths) >= 1, "one width and one block count per level"
        self.channels, self.code_dim, self.noise_channels, self.texture = channels, code_dim, noise_channels, texture
        self.widths, self.blocks = list(widths), list(blocks)
        self.stem = nn.Conv2d(channels + GUIDE_CHANNELS + noise_channels, widths[0], 1)
        self.levels = nn.ModuleList(
            nn.ModuleList(FiLMBlock(wd, expand, layer_scale, kernel) for _ in range(n))
            for wd, n in zip(widths, blocks))
        self.down = nn.ModuleList(Downsample(widths[i], widths[i + 1]) for i in range(len(widths) - 1))
        self.up = nn.ModuleList(nn.Conv2d(widths[i + 1], widths[i], 1) for i in range(len(widths) - 1))
        n_film = sum(2 * wd * n for wd, n in zip(widths, blocks))
        self.film = nn.Sequential(nn.Linear(code_dim, film_hidden), nn.GELU(), nn.Linear(film_hidden, n_film))
        nn.init.zeros_(self.film[2].weight)  # start as plain blocks; the world's influence is learned
        nn.init.zeros_(self.film[2].bias)
        self.head = nn.Sequential(LayerNorm2d(widths[0]), nn.Conv2d(widths[0], channels, 1))
        nn.init.zeros_(self.head[1].weight)
        nn.init.zeros_(self.head[1].bias)
        if texture:
            self.gain = nn.Conv2d(widths[0], channels, 1)  # after the head's LayerNorm, beside its convolution
            nn.init.zeros_(self.gain.weight)
            nn.init.ones_(self.gain.bias)

    def receptive_field(self) -> int:
        """Theoretical receptive field in latent cells (the blocks only; 1x1 layers add nothing)."""
        k = self.levels[0][0].dw.kernel_size[0] if self.blocks[0] else 7
        rf, scale = 1, 1
        for i, n in enumerate(self.blocks):
            rf += n * (k - 1) * scale
            if i < len(self.blocks) - 1:
                rf += 4 * scale  # the downsampling step: a 3x3 convolution, then the 3x3 blur before stride 2
                scale *= 2
        return rf

    def noise(self, b: int, h: int, w: int, gen: torch.Generator | None = None,
              device: torch.device | str = "cpu") -> torch.Tensor:
        """A standard Gaussian noise map (b, noise_channels, h, w), drawn from `gen`."""
        return torch.randn(b, self.noise_channels, h, w, generator=gen).to(device)

    def forward(self, s: torch.Tensor, guide: torch.Tensor, code: torch.Tensor,
                noise: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """s (B, C, h, w) kept bands, guide (B, 3, h, w), code (B, code_dim) -> (mean, gain), both (B, C, h, w); gain is
        None in a G without texture. noise (B, noise_channels, h, w): older checkpoints only (None = zeros)."""
        if noise is None:
            noise = s.new_zeros(s.shape[0], self.noise_channels, *s.shape[-2:])
        film = self.film(code)
        chunks, i = [], 0
        for wd, n in zip(self.widths, self.blocks):
            for _ in range(n):
                chunks.append((film[:, i:i + wd], film[:, i + wd:i + 2 * wd]))
                i += 2 * wd
        x = self.stem(torch.cat([s, guide, noise], 1))
        skips, j = [], 0
        for lv, blocks in enumerate(self.levels):
            if lv > 0:
                skips.append(x)
                x = self.down[lv - 1](x)
            for blk in blocks:
                x = blk(x, *chunks[j])
                j += 1
        for lv in range(len(self.levels) - 1, 0, -1):
            skip = skips.pop()
            x = F.interpolate(self.up[lv - 1](x), size=skip.shape[-2:], mode="bilinear", align_corners=False) + skip
        x = self.head[0](x)
        return self.head[1](x), self.gain(x) if self.texture else None
