"""Style transfer as closed-form optimal transport between Gaussians in latent space. Zero weights.

The theory in short:

* Model the clip's content latents as a Gaussian N(mu_c, S_c) and the style
  image's latents as N(mu_s, S_s), both clip-level (all frames pooled).
* The map that turns the first into the second while moving every vector as
  little as possible (the Monge map, Gaussian case) is affine:

      T(z) = mu_s + A (z - mu_c),   A = S_c^-1/2 (S_c^1/2 S_s S_c^1/2)^1/2 S_c^-1/2

* The knob slides along the straight transport path (McCann interpolation):
  T_alpha(z) = (1 - alpha) z + alpha T(z). With content measured as "how far the
  latents moved" and style as squared W2 distance, minimising L_v + lambda L_s gives
  exactly this path at alpha = lambda / (1 + lambda). Along it the remaining style
  distance is (1 - alpha) W, so the "fraction of style distance closed" rho
  (W2^2 sense) is 1 - (1 - alpha)^2, and alpha = 1 - sqrt(1 - rho).
* The map is one affine function applied at every position of every frame, so it
  commutes with any warp: if the content latents move coherently, so do the
  stylised ones. Coherence comes for free, with no optical flow.
* Noise gain (optional, ``max_gain``): the linear part of the path is
  P = (1 - alpha) I + alpha A. A direction the clip barely uses but the style uses a
  lot gets a large singular value in P, and whatever small frame-to-frame noise the
  clip has along it comes out that many times larger: flicker. Clipping the singular
  values of P at max_gain bounds that, and keeps the moved mean exactly where it was.

Used by every STWM version: v0.1 applies one map per clip (or per band), v0.2 one per entity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


def lam_to_alpha(lam: float) -> float:
    """The trade-off weight lambda of L_v + lambda L_s -> the position alpha on the transport path."""
    return lam / (1.0 + lam)


def rho_to_alpha(rho: float) -> float:
    """The share rho of the (squared) style distance to close -> alpha."""
    return 1.0 - math.sqrt(max(0.0, 1.0 - rho))


def _sym_sqrt(S: torch.Tensor, inverse: bool = False, floor: float = 1e-10) -> torch.Tensor:
    """S^1/2 (or S^-1/2) of a symmetric PSD matrix, eigenvalues floored for stability."""
    w, V = torch.linalg.eigh(S)
    w = w.clamp_min(floor)
    d = w.rsqrt() if inverse else w.sqrt()
    return (V * d) @ V.T


@dataclass
class GaussianOT:
    """The fitted map (float64): T(z) = mu_s + A (z - mu_c)."""

    mu_c: torch.Tensor
    mu_s: torch.Tensor
    A: torch.Tensor
    w2: float  # Wasserstein-2 distance between the two Gaussians

    def apply(self, z: torch.Tensor, alpha: float, max_gain: float | None = None) -> torch.Tensor:
        """z: (..., C, h, w) standardised latents -> moved by alpha along the transport path.

        max_gain: cap on the singular values of the path's linear part (see `path_matrix`);
        None (the default) applies the path as it is.
        """
        if alpha == 0:
            return z
        c = z.shape[-3]
        flat = z.movedim(-3, -1).reshape(-1, c).double()
        if max_gain is None:
            moved = self.mu_s + (flat - self.mu_c) @ self.A.T
            out = flat + alpha * (moved - flat)
        else:
            out = self.mu_c + alpha * (self.mu_s - self.mu_c) + (flat - self.mu_c) @ self.path_matrix(alpha, max_gain).T
        return out.to(z.dtype).reshape(*z.movedim(-3, -1).shape).movedim(-1, -3)

    def path_matrix(self, alpha: float, max_gain: float | None = None) -> torch.Tensor:
        """The linear part of the path at alpha, P = (1 - alpha) I + alpha A, singular values capped at max_gain."""
        return cap_gain((1 - alpha) * torch.eye(self.A.shape[0], dtype=self.A.dtype) + alpha * self.A, max_gain)

    def gain(self, alpha: float) -> float:
        """Largest singular value of the path's linear part: how much frame-to-frame noise can grow."""
        return float(torch.linalg.matrix_norm(self.path_matrix(alpha), ord=2))


def cap_gain(P: torch.Tensor, max_gain: float | None) -> torch.Tensor:
    """P with its singular values clipped at max_gain (None or inf: P itself)."""
    if max_gain is None or math.isinf(max_gain):
        return P
    U, s, Vh = torch.linalg.svd(P)
    return (U * s.clamp_max(max_gain)) @ Vh


def fit_gaussian(z: torch.Tensor, max_points: int = 200_000, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and covariance (float64) of a latent cloud given as (..., C, h, w): every position is a sample."""
    c = z.shape[-3]
    x = z.movedim(-3, -1).reshape(-1, c).double()
    if x.shape[0] > max_points:
        g = torch.Generator().manual_seed(seed)
        x = x[torch.randperm(x.shape[0], generator=g)[:max_points]]
    mu = x.mean(0)
    xc = x - mu
    return mu, (xc.T @ xc) / max(1, x.shape[0] - 1)


def w2_gaussian(mu1, S1, mu2, S2) -> float:
    """Closed-form W2 between Gaussians: |mu1 - mu2|^2 + tr(S1 + S2 - 2 (S1^1/2 S2 S1^1/2)^1/2)."""
    r1 = _sym_sqrt(S1)
    cross = _sym_sqrt(r1 @ S2 @ r1)
    val = (mu1 - mu2).square().sum() + torch.trace(S1 + S2 - 2 * cross)
    return float(val.clamp_min(0).sqrt())


def ot_from_stats(mu_c: torch.Tensor, S_c: torch.Tensor, mu_s: torch.Tensor, S_s: torch.Tensor,
                  eps: float = 1e-3) -> GaussianOT:
    """The Gaussian Monge map from (mu_c, S_c) to (mu_s, S_s), all float64.

    eps regularises both covariances (S + eps I): with a few thousand samples in a
    couple of hundred dimensions the smallest eigenvalues are noise, and their
    inverse square roots would amplify it.
    """
    eye = torch.eye(S_c.shape[0], dtype=S_c.dtype)
    S_c, S_s = S_c + eps * eye, S_s + eps * eye
    rc, rci = _sym_sqrt(S_c), _sym_sqrt(S_c, inverse=True)
    A = rci @ _sym_sqrt(rc @ S_s @ rc) @ rci
    return GaussianOT(mu_c=mu_c, mu_s=mu_s, A=A, w2=w2_gaussian(mu_c, S_c, mu_s, S_s))


def fit_ot(content: torch.Tensor, style: torch.Tensor, eps: float = 1e-3) -> GaussianOT:
    """Fit the clip-level map from the content latents (all frames) to the style latents."""
    mu_c, S_c = fit_gaussian(content)
    mu_s, S_s = fit_gaussian(style)
    return ot_from_stats(mu_c, S_c, mu_s, S_s, eps)


class StreamingGaussian:
    """Running mean and covariance of latent vectors, accumulated in float64."""

    def __init__(self, c: int):
        self.n = 0
        self.s1 = torch.zeros(c, dtype=torch.float64)
        self.s2 = torch.zeros(c, c, dtype=torch.float64)

    def add(self, z: torch.Tensor) -> None:
        """Count every position of latent maps (..., C, h, w) as one C-dimensional sample."""
        x = z.movedim(-3, -1).reshape(-1, z.shape[-3]).double()
        self.n += x.shape[0]
        self.s1 += x.sum(0)
        self.s2 += x.T @ x

    def result(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean (C,) and unbiased covariance (C, C), symmetrised against rounding."""
        mu = self.s1 / self.n
        S = (self.s2 - self.n * torch.outer(mu, mu)) / max(1, self.n - 1)
        return mu, (S + S.T) / 2
