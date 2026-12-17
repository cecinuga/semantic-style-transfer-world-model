"""Methods the benchmark compares STWM with: three anchors and AdaIN, all run in-process.

Every method is a callable (source frames, style image) -> stylised frames, all RGB uint8 with the
frames (T, H, W, 3) at the size they came in. Other published methods (Linear, ReReVST, MCCNet,
CCPL, CAP-VSTNet) run with their authors' code and are read back from folders by benchmark.py.

  input       the source unchanged: content ceiling, and the floor of the time scores
  colour      MKL colour transfer alone (Pitie and Kokaram, 2007), STWM's own colour finish: how much of a
              style score is colour only
  stwm-a0     STWM at alpha 0 with no colour finish: encoder then decoder, the decoder's own losses
              (model_method, which wraps any STWM version)
  adain       AdaIN (Huang and Belongie, ICCV 2017), frame by frame: matches each VGG channel's mean and
              standard deviation, i.e. STWM's Gaussian transport restricted to diagonal covariances
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .judges import _batches, fetch, vgg_normalised
from .colour import mkl_colour_uint8


def identity(src: np.ndarray, style: np.ndarray) -> np.ndarray:
    return src


def colour_only(src: np.ndarray, style: np.ndarray) -> np.ndarray:
    return mkl_colour_uint8(src, style, beta=1.0)


def model_method(model, alpha: float, colour: float | None = None, **options):
    """An STWM model (any version) at one alpha: colour finish as in stylize.py (None = same as alpha), and
    the version's own options (v0.1: bands; v0.2: entities, ...) passed on to its `stylize`."""
    def run(src: np.ndarray, style: np.ndarray) -> np.ndarray:
        return model.stylize(src, style, alpha=alpha, colour=colour, **options).frames
    return run


def adain_decoder(pretrained: bool = True) -> nn.Sequential:
    """The AdaIN decoder, laid out as decoder.pth so its weights load by index: relu4_1 (512 ch, 1/8) -> RGB."""
    layers: list[nn.Module] = []
    for c in [(512, 256), "U", (256, 256), (256, 256), (256, 256), (256, 128), "U", (128, 128), (128, 64), "U",
              (64, 64), (64, 3)]:
        layers += [nn.Upsample(scale_factor=2, mode="nearest")] if c == "U" else \
            [nn.ReflectionPad2d(1), nn.Conv2d(*c, 3), nn.ReLU()]
    net = nn.Sequential(*layers[:-1])  # no ReLU after the last convolution
    if pretrained:
        net.load_state_dict(fetch("adain_decoder"))
    return net.eval().requires_grad_(False)


class AdaIN:
    """Per-frame AdaIN with the authors' released weights: VGG19 to relu4_1 (3.5M), decoder (3.5M)."""

    def __init__(self, alpha: float = 1.0, pretrained: bool = True, batch: int = 2):
        self.enc, self.dec = vgg_normalised("relu4_1", pretrained), adain_decoder(pretrained)
        self.alpha, self.batch = alpha, batch

    @staticmethod
    def _mean_std(f: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
        n, c = f.shape[:2]
        flat = f.reshape(n, c, -1)
        return flat.mean(2)[..., None, None], (flat.var(2) + eps).sqrt()[..., None, None]

    @torch.no_grad()
    def __call__(self, src: np.ndarray, style: np.ndarray) -> np.ndarray:
        ms, ss = self._mean_std(self.enc(next(_batches(style[None], 1))))
        h, w = src.shape[1:3]
        out = []
        for x in _batches(src, self.batch):
            fc = self.enc(x)
            mc, sc = self._mean_std(fc)
            t = (fc - mc) / sc * ss + ms
            y = self.dec(self.alpha * t + (1 - self.alpha) * fc)[..., :h, :w]
            out.append((y.clamp(0, 1) * 255 + 0.5).byte().permute(0, 2, 3, 1).numpy())
        return np.concatenate(out)
