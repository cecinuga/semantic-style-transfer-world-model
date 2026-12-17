"""SIGReg: keep embeddings spread out like an isotropic Gaussian, the anti-collapse term of LeJEPA.

A JEPA trained only to predict its own next latent can cheat by making every latent
the same constant: the prediction error is then zero. SIGReg (Balestriero and LeCun,
2025) forbids that without an EMA target or a stop-gradient. The idea in three steps:

1. Pick M random unit directions a_m. Project the batch onto each: x_m = Z a_m.
   (Cramer-Wold: if every 1D projection is N(0, 1), the whole cloud is N(0, I).)
2. Test each 1D sample against N(0, 1) with the Epps-Pulley statistic, which compares
   the empirical characteristic function with the Gaussian one, exp(-t^2 / 2):

       EP = N * integral over t of |mean_n exp(i t x_n) - exp(-t^2 / 2)|^2 w(t) dt

   with w(t) = exp(-t^2 / 2), integrated with the trapezoid rule on [0, 3] (the
   integrand is even, so [0, 3] with doubled interior weights covers [-3, 3]).
3. Average over directions. Fresh directions every call, so no direction can be gamed.

A collapsed batch (all equal) has mean exp(i t x) of modulus 1 and scores in the
hundreds; a standard Gaussian batch sits at the finite-sample noise floor, about 1
(the N in front makes the statistic not shrink with the batch size). Weight 0.09 and 1,024 directions are
the LeWorldModel defaults.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SIGReg(nn.Module):
    def __init__(self, num_proj: int = 1024, knots: int = 17, t_max: float = 3.0):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0.0, t_max, knots)
        dt = t_max / (knots - 1)
        trap = torch.full((knots,), 2 * dt)
        trap[0] = trap[-1] = dt
        gauss_cf = torch.exp(-0.5 * t**2)
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("gauss_cf", gauss_cf, persistent=False)
        self.register_buffer("weights", trap * gauss_cf, persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (..., N, D) groups of N samples in D dims (e.g. (T, B, D)). Returns the mean statistic."""
        d = z.shape[-1]
        a = torch.randn(d, self.num_proj, device=z.device, dtype=z.dtype)
        a = a / a.norm(dim=0, keepdim=True)
        x = (z @ a).unsqueeze(-1) * self.t                   # (..., N, M, K)
        real = torch.cos(x).mean(-3) - self.gauss_cf          # mean over the N samples
        imag = torch.sin(x).mean(-3)
        err = real.square() + imag.square()                   # (..., M, K)
        stat = (err @ self.weights) * z.shape[-2]             # (..., M)
        return stat.mean()


def effective_rank(z: torch.Tensor, eps: float = 1e-7) -> float:
    """RankMe (Garrido et al., 2023): exp(entropy of the normalised singular values) of an (N, D) matrix.

    D means every direction is used equally; 1 means total collapse. A JEPA's latents
    should keep it high; it is the first gate of stage 'jepa'.
    """
    s = torch.linalg.svdvals(z.float() - z.float().mean(0, keepdim=True))
    p = s / (s.sum() + eps) + eps
    return float(torch.exp(-(p * p.log()).sum()))
