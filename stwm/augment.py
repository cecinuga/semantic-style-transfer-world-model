"""Augmenting what the critic sees, so it cannot memorise a small set of images.

With a few thousand images a critic learns its real set by heart within a few thousand steps and
its gradients turn into noise: the main way GANs fail on small data (Karras et al., 2020, ADA;
Zhao et al., 2020, DiffAugment). The cure is to show the critic augmented latents, real and
generated alike, so it learns the augmented distribution; as long as each augmentation is applied
with probability p < 0.8, the generator is not pushed to produce augmented-looking latents.

Only operations that do not change which world a latent belongs to are safe here:

    shift    move the crop by up to `shift` cells (reflect at the edges)
    cutout   blank (set to the standardised mean, 0) one `cutout` x `cutout` square

Colour jitter would mean changing the world, and flips are not safe either: the encoder's channels
are not mirror-symmetric, so a mirrored latent is not the latent of a mirrored image.

p adapts as in ADA: r = E[sign(C(real))] measures how sure the critic is on real latents; p rises
while r stays above the target (0.6) and falls when it drops below.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def augment(z: torch.Tensor, p: float, shift: int, cutout: int, gen: torch.Generator | None = None) -> torch.Tensor:
    """Each item of z (B, C, h, w) is shifted with probability p and cut out with probability p."""
    if p <= 0:
        return z
    b, _, h, w = z.shape
    out = z
    if shift > 0:
        do = torch.rand(b, generator=gen) < p
        if do.any():
            dy = torch.randint(-shift, shift + 1, (b,), generator=gen)
            dx = torch.randint(-shift, shift + 1, (b,), generator=gen)
            pad = F.pad(out, (shift, shift, shift, shift), mode="reflect")
            rows = []
            for i in range(b):
                y0, x0 = (shift + int(dy[i]), shift + int(dx[i])) if do[i] else (shift, shift)
                rows.append(pad[i, :, y0:y0 + h, x0:x0 + w])
            out = torch.stack(rows)
    if cutout > 0:
        do = torch.rand(b, generator=gen) < p
        if do.any():
            keep = torch.ones(b, 1, h, w, device=z.device, dtype=z.dtype)
            ys = torch.randint(0, max(1, h - cutout + 1), (b,), generator=gen)
            xs = torch.randint(0, max(1, w - cutout + 1), (b,), generator=gen)
            for i in torch.nonzero(do).flatten().tolist():
                keep[i, :, ys[i]:ys[i] + cutout, xs[i]:xs[i] + cutout] = 0
            out = out * keep
    return out


class AdaptiveP:
    """ADA's controller: nudges p so that the critic's mean sign on real latents, r, stays near `target`."""

    def __init__(self, p: float = 0.2, target: float = 0.6, speed: float = 0.01, p_max: float = 0.8):
        self.p, self.target, self.speed, self.p_max = p, target, speed, p_max
        self._signs: list[float] = []

    def observe(self, real_logits: torch.Tensor) -> None:
        self._signs.append(float(torch.sign(real_logits.detach()).mean()))

    def update(self) -> float:
        """Apply the accumulated evidence; returns r, the mean sign seen since the last update."""
        if not self._signs:
            return float("nan")
        r = sum(self._signs) / len(self._signs)
        self._signs.clear()
        step = self.speed if r > self.target else -self.speed
        self.p = min(self.p_max, max(0.0, self.p + step))
        return r

    def state_dict(self) -> dict:
        """p and the evidence gathered since the last update, so a resumed run moves p exactly as an uninterrupted
        one would."""
        return {"p": self.p, "signs": list(self._signs)}

    def load_state_dict(self, state: dict) -> None:
        self.p = float(state.get("p", self.p))
        self._signs = [float(v) for v in state.get("signs", [])]
