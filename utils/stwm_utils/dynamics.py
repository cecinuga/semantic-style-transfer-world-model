"""P_dyn, the world model proper: predict the next latent map from the last two.

    s_{t+1} = s_t + R([s_{t-1}, s_t])      R: 1x1 in, 4 ConvNeXt blocks at 256 channels, 1x1 out

The output layer starts at zero, so an untrained P_dyn is exactly the "copy the last
latent" baseline, and every bit of training is measured against it: the
`dynamics/gain_over_copy` metric is the error of copying divided by the error of
predicting (above 1 means the model knows something about motion).

With a frozen pretrained encoder (the STWM default), P_dyn is optional: the
transfer step never calls it. It is trained in `train.py jepa` (where it is what
makes the encoder a JEPA), and on its own in `train.py dynamics` as a probe of how
predictable the frozen latent is, and for the planned energy-minimisation transfer,
where it stands in for optical flow where flow fails.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .nn import ConvNeXtBlock


class Dynamics(nn.Module):
    def __init__(self, channels: int, width: int = 256, blocks: int = 4, history: int = 2):
        super().__init__()
        self.history = history
        self.inp = nn.Conv2d(history * channels, width, 1)
        self.blocks = nn.Sequential(*[ConvNeXtBlock(width, layer_scale=1e-2) for _ in range(blocks)])
        self.out = nn.Conv2d(width, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, hist: torch.Tensor) -> torch.Tensor:
        """hist: (B, history, C, h, w), oldest first -> predicted next latent (B, C, h, w)."""
        b, k, c, h, w = hist.shape
        assert k == self.history
        return hist[:, -1] + self.out(self.blocks(self.inp(hist.reshape(b, k * c, h, w))))

    def rollout_pairs(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """For a clip of latents (B, T, C, h, w): predictions, targets and the copy-last baseline
        for every t that has a full history, each (B, T - history, C, h, w)."""
        k = self.history
        preds = [self.forward(s[:, t - k:t]) for t in range(k, s.shape[1])]
        return torch.stack(preds, 1), s[:, k:], s[:, k - 1:-1]
