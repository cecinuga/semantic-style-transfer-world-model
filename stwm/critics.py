"""The critic. It exists only during training; inference never runs it.

World critic C(s, d, guide, w): is d a real detail for these kept bands s, in world w? A conditional projection
critic (Miyato and Koyama, 2018) that sees the condition and the answer side by side.

Why conditional, and why inside one world. The generator keeps the coarse bands s of its content and writes only
the detail d above each entity's cutoff. A critic that compares whole generated latents with latents of another
image can always tell them apart by their coarse layout, which G cannot change: that game has no equilibrium G can
reach (docs/loss-analysis.md). Here every real and every generated example shares the same s: the real detail is
the content's own (s, d_true) and G's sample is (s, d_G), both with the content's own world code. The only thing
that can separate them is whether d fits s and w, which is exactly what G controls.

Two kinds of negatives teach the critic to read the condition, not only the detail (the matching-aware
discriminator of Reed et al., 2016):

    wrong place   (s, d of another crop of the same image, w): real detail of the right world that does not fit s
    wrong world   (s, d_true, w2): the right detail with another image's code (counted only when the codes are far)

The ideal logit is the log density ratio, and with the condition drawn the same way for both sides Bayes splits it:

    log p(d | s, w) / q(d | s, w) = psi(h)  +  <E w, h>

with h the critic's features at each cell of [s, d, guide]. Scores are made per cell, then averaged, so the critic
judges local plausibility everywhere instead of one global verdict.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stwm_utils.nn import BlurPool, ConvNeXtBlock


class WorldCritic(nn.Module):
    """1x1 stem over in_channels (kept bands, detail and guide maps stacked), then for each level blocks[i] ConvNeXt
    blocks of widths[i] (blurred stride 2 between levels), then the per-cell projection score psi(h) + <E w, h>,
    averaged over cells."""

    def __init__(self, in_channels: int, code_dim: int, widths=(128, 192), blocks=(2, 2), expand: int = 2):
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(in_channels, widths[0], 1)]
        for i, (wd, n) in enumerate(zip(widths, blocks)):
            if i > 0:
                layers += [BlurPool(widths[i - 1]), nn.Conv2d(widths[i - 1], wd, 1)]
            layers += [ConvNeXtBlock(wd, expand, layer_scale=0.0) for _ in range(n)]
        self.body = nn.Sequential(*layers)
        self.psi = nn.Conv2d(widths[-1], 1, 1)
        self.embed = nn.Linear(code_dim, widths[-1], bias=False)

    def forward(self, x: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
        """(B, in_channels, h, w), (B, code_dim) -> (B,) logits."""
        h = self.body(x)
        score = self.psi(h)[:, 0] + (h * self.embed(code)[..., None, None]).sum(1)
        return score.mean((1, 2))
