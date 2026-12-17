"""The decoder D: standardised latents at 1/8 resolution -> RGB frames. Trained here (stage 'decoder').

It is causal and convolutional. Each block sees the current frame's features plus
the same block's features from the previous frame:

    h_t = depthwise7x7(x_t);  x_t <- x_t + pw2(GELU(pw1(LN([h_t, h_{t-1}]))))

That is a temporal convolution over *inputs* (the previous frame's latent, never
the previous output frame), so the system stays non-autoregressive: an error in
frame t cannot feed back into frame t+1. It lets the decoder render steady texture
across frames, which a per-frame decoder cannot do (the TAEHV video decoder uses
the same trick). For the first frame, "previous" is the frame itself, so a still
image is exactly a video that does not move.

Upsampling is a 1x1 convolution at the low resolution, bilinear x2, then a
depthwise 3x3: no transposed convolutions (no checkerboard artefacts), and most of
the arithmetic stays at the low resolution.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .nn import ConvNeXtBlock, LayerNorm2d


class TemporalBlock(ConvNeXtBlock):
    """A ConvNeXt block whose pointwise layers also read the previous frame's depthwise features."""

    def __init__(self, dim: int, expand: int = 2, temporal: bool = True, layer_scale: float = 1e-2, kernel: int = 7):
        super().__init__(dim, expand, layer_scale, kernel, cin=2 * dim if temporal else dim)
        self.temporal = temporal

    def forward(self, x: torch.Tensor, prev: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """x: this frame's features; prev: the previous frame's h (None on the first frame).
        Returns the block's output and h, the state the next frame reads."""
        h = self.dw(x)
        u = torch.cat([h, h if prev is None else prev], 1) if self.temporal else h
        y = self.pw2(F.gelu(self.pw1(self.norm(u))))
        return x + self.gamma[:, None, None] * y, h


class CausalDecoder(nn.Module):
    """widths[i] channels, blocks[i] TemporalBlocks with kernels[i] x kernels[i] depthwise filters,
    at 1/8, 1/4, 1/2 and full resolution."""

    def __init__(self, in_ch: int, widths=(192, 128, 64, 32), blocks=(4, 2, 2, 0), expand: int = 2,
                 temporal: bool = True, kernels=(7, 7, 3, 3)):
        super().__init__()
        assert len(widths) == len(blocks) == len(kernels) == 4, "one value per resolution: 1/8, 1/4, 1/2, 1"
        self.inp = nn.Conv2d(in_ch, widths[0], 1)
        # 7x7 where the map is small; 3x3 at half resolution, where a 7x7 depthwise convolution would
        # cost more than everything else together on a CPU and the earlier stages already see far
        self.stages = nn.ModuleList(
            nn.ModuleList(TemporalBlock(w, expand, temporal, kernel=k) for _ in range(n))
            for w, n, k in zip(widths, blocks, kernels)
        )
        # upsampling, cheap version: change width with a 1x1 at the LOW resolution, then bilinear x2,
        # then a depthwise 3x3 to sharpen; about 10x fewer multiply-adds than a full 3x3 at the high resolution
        self.ups = nn.ModuleList(
            nn.ModuleDict({
                "pw": nn.Conv2d(widths[i], widths[i + 1], 1),
                "dw": nn.Conv2d(widths[i + 1], widths[i + 1], 3, padding=1, groups=widths[i + 1], padding_mode="reflect"),
            })
            for i in range(3)
        )
        self.head = nn.Sequential(LayerNorm2d(widths[-1]), nn.Conv2d(widths[-1], 3, 3, padding=1, padding_mode="reflect"))
        nn.init.zeros_(self.head[1].weight)
        nn.init.constant_(self.head[1].bias, 0.5)  # start from flat grey, the mean image

    def step(self, z: torch.Tensor, state: list[torch.Tensor] | None = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Decode one frame. state: the previous frame's per-block features (None for the first frame)."""
        # Channels-last (NHWC) all the way: the CPU convolutions are about 1.5x faster on it than on NCHW, and
        # LayerNorm2d already works in it. A no-op when z is channels-last already (the encoder's output is).
        x = self.inp(z.contiguous(memory_format=torch.channels_last))
        new_state: list[torch.Tensor] = []
        for i, stage in enumerate(self.stages):
            for block in stage:
                x, h = block(x, None if state is None else state[len(new_state)])
                new_state.append(h)
            if i < 3:
                up = self.ups[i]
                x = F.interpolate(up["pw"](x), scale_factor=2, mode="bilinear", align_corners=False)
                x = F.gelu(up["dw"](x))
        return self.head(x).contiguous(), new_state  # plain NCHW frames, whatever layout was used inside

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """(B, T, C, h, w) -> (B, T, 3, 8h, 8w). Frames are decoded in order, carrying the block features."""
        if z.dim() == 4:
            return self.step(z)[0]
        out, state = [], None
        for t in range(z.shape[1]):
            x, state = self.step(z[:, t], state)
            out.append(x)
        return torch.stack(out, 1)
