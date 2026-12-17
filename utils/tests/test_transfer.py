import math

import numpy as np
import torch
import torch.nn.functional as F

from stwm_utils.colour import mkl_colour, rgb_to_lab
from stwm_utils.transfer import (StreamingGaussian, cap_gain, fit_gaussian, fit_ot, lam_to_alpha, ot_from_stats,
                                 rho_to_alpha, w2_gaussian)


def gaussian_map(c=8, h=32, w=32, seed=0, scale=1.0, shift=0.0):
    g = torch.Generator().manual_seed(seed)
    L = torch.randn(c, c, generator=g) * 0.3 + torch.eye(c) * scale
    z = torch.randn(1, c, h, w, generator=g)
    return (torch.einsum("ij,bjhw->bihw", L, z) + shift)


def test_full_transport_matches_target_statistics():
    content, style = gaussian_map(seed=1), gaussian_map(seed=2, scale=2.0, shift=1.5)
    ot = fit_ot(content, style, eps=1e-6)
    moved = ot.apply(content, 1.0)
    mu_m, S_m = fit_gaussian(moved)
    mu_s, S_s = fit_gaussian(style)
    assert torch.allclose(mu_m, mu_s, atol=1e-4)
    assert torch.allclose(S_m, S_s, atol=1e-3)


def test_alpha_zero_is_identity_and_path_is_linear_in_w2():
    content, style = gaussian_map(seed=3), gaussian_map(seed=4, scale=1.7, shift=-1.0)
    ot = fit_ot(content, style, eps=1e-6)
    assert torch.equal(ot.apply(content, 0.0), content)
    mu_s, S_s = fit_gaussian(style)
    full = ot.w2
    for a in (0.25, 0.5, 0.75):
        mu, S = fit_gaussian(ot.apply(content, a))
        # along the McCann path the remaining distance to the style is (1 - alpha) W
        assert math.isclose(w2_gaussian(mu, S, mu_s, S_s), (1 - a) * full, rel_tol=2e-2, abs_tol=1e-3)


def test_transport_commutes_with_warps():
    """The coherence argument: a pointwise affine map commutes with any bilinear warp."""
    content, style = gaussian_map(seed=5), gaussian_map(seed=6, shift=0.7)
    ot = fit_ot(content, style)
    theta = torch.tensor([[[0.98, -0.05, 0.03], [0.05, 0.98, -0.02]]])
    grid = F.affine_grid(theta, content.shape, align_corners=False)
    warp = lambda z: F.grid_sample(z, grid, mode="bilinear", padding_mode="border", align_corners=False)  # noqa: E731
    a = ot.apply(warp(content), 0.6)
    b = warp(ot.apply(content, 0.6))
    assert torch.allclose(a, b, atol=1e-4)


def test_knob_conversions():
    assert lam_to_alpha(1.0) == 0.5
    assert math.isclose(lam_to_alpha(3.0), 0.75)
    for a in (0.0, 0.3, 0.6, 1.0):
        rho = 1 - (1 - a) ** 2
        assert math.isclose(rho_to_alpha(rho), a, abs_tol=1e-9)


def test_streaming_statistics_equal_batch_statistics():
    z = gaussian_map(seed=7)
    acc = StreamingGaussian(z.shape[1])
    acc.add(z[..., :16])
    acc.add(z[..., 16:])
    mu, S = acc.result()
    mu2, S2 = fit_gaussian(z)
    assert torch.allclose(mu, mu2, atol=1e-8) and torch.allclose(S, S2, atol=1e-8)
    ot1, ot2 = ot_from_stats(mu, S, mu2, S2), fit_ot(z, z)
    assert torch.allclose(ot1.A, torch.eye(z.shape[1], dtype=torch.float64), atol=1e-4)
    assert torch.allclose(ot2.A, ot1.A, atol=1e-6)


def test_mkl_colour_full_strength_gives_style_lab_statistics():
    rng = np.random.default_rng(0)
    frames = rng.uniform(0.2, 0.6, (3, 16, 16, 3)).astype(np.float32)
    style = np.clip(rng.normal([0.7, 0.4, 0.2], 0.08, (32, 32, 3)), 0, 1).astype(np.float32)
    out = mkl_colour(frames, style, beta=1.0)
    lo, ls = rgb_to_lab(out).reshape(-1, 3), rgb_to_lab(style).reshape(-1, 3)
    assert np.allclose(lo.mean(0), ls.mean(0), atol=1.5)
    assert np.allclose(mkl_colour(frames, style, beta=0.0), frames)


def test_gain_cap_bounds_the_path_and_keeps_the_moved_mean():
    content, style = gaussian_map(seed=1, scale=0.3), gaussian_map(seed=2, scale=2.0, shift=1.5)
    ot = fit_ot(content, style)
    alpha = 0.7
    assert ot.gain(alpha) > 2.0                                   # the style is much wider than the clip
    free, capped = ot.apply(content, alpha), ot.apply(content, alpha, max_gain=2.0)
    P = ot.path_matrix(alpha, max_gain=2.0)
    assert float(torch.linalg.matrix_norm(P, ord=2)) <= 2.0 + 1e-9
    # the mean moves exactly as without the cap; only the spread around it is limited
    mean = lambda z: z.double().mean(dim=(0, 2, 3))  # noqa: E731
    assert torch.allclose(mean(capped), mean(free), atol=1e-5)
    # a cap above the largest gain changes nothing, and None is the uncapped path itself
    assert torch.allclose(ot.apply(content, alpha, max_gain=ot.gain(alpha) + 1), free, atol=1e-5)
    assert torch.equal(ot.apply(content, alpha, max_gain=None), free)
    assert torch.equal(cap_gain(P, None), P) and torch.equal(cap_gain(P, math.inf), P)
