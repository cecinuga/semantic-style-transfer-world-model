"""The two critics. They exist only during training; inference never runs them.

World critic C(z, w): is this latent a real latent of world w? A projection critic (Miyato and
Koyama, 2018). The ideal logit is the log density ratio, and when w is drawn the same way for real
and generated latents Bayes splits it in two:

    log p(z | w) / q(z | w) = log p(z) / q(z)  +  log p(w | z) / q(w | z)
                            =    psi(h(z))      +       <E w, h(z)>

with h(z) the critic's features at each cell. Scores are made per cell, then averaged, so the
critic judges local plausibility everywhere instead of one global verdict.

Patch critic P: does this patch belong with these patches of the reference image? The
co-occurrence critic of Swapping Autoencoder (Park et al., 2020). The world code only knows the kind
of world (probe 3 of the design doc: it cannot tell one painting from another); P compares patches
with the actual reference, so it can pull the generator toward that image's motifs.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stwm_utils.nn import BlurPool, ConvNeXtBlock


class WorldCritic(nn.Module):
    """1x1 stem, then for each level blocks[i] ConvNeXt blocks of widths[i] (blurred stride 2 between levels),
    then the per-cell projection score psi(h) + <E w, h>, averaged over cells."""

    def __init__(self, channels: int, code_dim: int, widths=(128, 192), blocks=(2, 2), expand: int = 2):
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(channels, widths[0], 1)]
        for i, (wd, n) in enumerate(zip(widths, blocks)):
            if i > 0:
                layers += [BlurPool(widths[i - 1]), nn.Conv2d(widths[i - 1], wd, 1)]
            layers += [ConvNeXtBlock(wd, expand, layer_scale=0.0) for _ in range(n)]
        self.body = nn.Sequential(*layers)
        self.psi = nn.Conv2d(widths[-1], 1, 1)
        self.embed = nn.Linear(code_dim, widths[-1], bias=False)

    def forward(self, z: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
        """(B, C, h, w), (B, code_dim) -> (B,) logits."""
        h = self.body(z)
        score = self.psi(h)[:, 0] + (h * self.embed(code)[..., None, None]).sum(1)
        return score.mean((1, 2))


class PatchCritic(nn.Module):
    """Patches (patch x patch cells) -> features f; logit = MLP([f(patch), mean of f over reference patches]).

    Blocks alternate with blurred stride-2 steps while the map is larger than 2 x 2 (an 8-cell patch:
    8, 4, 2); each depthwise kernel is as large as the map allows (7, then 7, then 3)."""

    def __init__(self, channels: int, patch: int = 8, width: int = 128, blocks: int = 3, expand: int = 2,
                 hidden: int = 256):
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(channels, width, 1)]
        size = patch
        for i in range(blocks):
            layers.append(ConvNeXtBlock(width, expand, layer_scale=0.0, kernel=max(1, min(7, 2 * size - 1))))
            if i < blocks - 1 and size >= 4:
                layers.append(BlurPool(width))
                size = (size + 1) // 2
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(2 * width, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, 1))

    def features(self, patches: torch.Tensor) -> torch.Tensor:
        """(N, C, p, p) -> (N, width)."""
        return self.body(patches).mean((2, 3))

    def forward(self, patches: torch.Tensor, refs: torch.Tensor) -> torch.Tensor:
        """patches (B, n, C, p, p) to judge, refs (B, r, C, p, p) from the reference -> (B, n) logits."""
        b, n = patches.shape[:2]
        f = self.features(patches.flatten(0, 1)).view(b, n, -1)
        r = self.features(refs.flatten(0, 1)).view(b, refs.shape[1], -1).mean(1, keepdim=True)
        return self.head(torch.cat([f, r.expand_as(f)], -1))[..., 0]


def random_patches(z: torch.Tensor, n: int, size: int, gen: torch.Generator | None = None) -> torch.Tensor:
    """n random size x size crops of each item: (B, C, h, w) -> (B, n, C, size, size)."""
    b, _, h, w = z.shape
    ys = torch.randint(0, h - size + 1, (b, n), generator=gen).tolist()
    xs = torch.randint(0, w - size + 1, (b, n), generator=gen).tolist()
    return torch.stack([torch.stack([z[i, :, y:y + size, x:x + size] for y, x in zip(ys[i], xs[i])])
                        for i in range(b)])
