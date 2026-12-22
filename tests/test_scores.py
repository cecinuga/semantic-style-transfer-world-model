"""The two distances (stwm/scores.py): values worked out by hand, what they reward, and where their gradients push."""

from __future__ import annotations

import math

import pytest
import torch

from stwm.scores import EPS, energy_distance, energy_score, patch_norm


def test_patch_norm_is_the_root_mean_square_of_a_patch():
    e = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
    assert patch_norm(e, 1).shape == (2, 4, 5) and patch_norm(e, 3).shape == (2, 2, 3)
    torch.testing.assert_close(patch_norm(e, 3)[1, 1, 2], e[1, :, 1:4, 2:5].square().mean().add(EPS).sqrt())


def test_energy_score_by_hand():
    """One channel, one cell, samples 1 and 4, truth 2: (1 + 2) / 2 - 3 / 2 = 0; samples 3 and 3: 1 - 0 = 1; one
    sample 5: 3."""
    def one(*v):
        return torch.tensor(v, dtype=torch.float32).reshape(-1, 1, 1, 1, 1)

    x = one(2.0)[0]
    assert energy_score(one(1.0, 4.0), x, sizes=(1,)).item() == pytest.approx(0, abs=1e-3)
    assert energy_score(one(3.0, 3.0), x, sizes=(1,)).item() == pytest.approx(1, abs=1e-3)
    assert energy_score(one(5.0), x, sizes=(1,)).item() == pytest.approx(3, abs=1e-3)


def test_energy_score_is_lowest_for_the_true_distribution():
    """Strictly proper: for a truth drawn from N(0, 1), samples from N(0, 1) score better than samples that are too
    quiet, too loud or off centre, and than the best single answer (0). For C channels at once it is close to
    1 / sqrt(2) of the score of saying nothing: the number the "fits the shape" gate starts from."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 64, 32, 32, generator=g)

    def score(scale, bias=0.0):
        s = scale * torch.randn(4, 4, 64, 32, 32, generator=torch.Generator().manual_seed(1)) + bias
        return energy_score(s, x, sizes=(1,)).mean().item()

    best = score(1.0)
    assert all(best < score(*other) for other in ((0.0,), (0.7,), (1.3,), (1.0, 0.3)))
    assert best / score(0.0) == pytest.approx(1 / math.sqrt(2), rel=0.01)


def test_energy_score_learns_the_spread_that_best_of_two_loses():
    """The fault of version 1.1's anchor on a toy of the real problem: 35% of the detail's variance is decided by an
    input u, the rest is not. G is a scale and shift of noise, x = a u + b n. The energy score finds the truth
    (a = sqrt(0.35), b = sqrt(0.65)); the closer of two samples under L1 shrinks the noise."""
    def fit(loss):
        g = torch.Generator().manual_seed(0)
        p = torch.tensor([0.1, 0.5], requires_grad=True)
        opt = torch.optim.Adam([p], lr=0.02)
        for _ in range(400):
            u, eps = torch.randn(2, 8, 16, 16, 16, generator=g)
            x = 0.35 ** 0.5 * u + 0.65 ** 0.5 * eps
            samples = p[0] * u + p[1] * torch.randn(2, 8, 16, 16, 16, generator=g)
            opt.zero_grad()
            loss(samples, x).backward()
            opt.step()
        return p.detach().abs().tolist()

    a, b = fit(lambda s, x: energy_score(s, x).mean())
    assert a == pytest.approx(0.35 ** 0.5, abs=0.05) and b == pytest.approx(0.65 ** 0.5, abs=0.05)
    a, b = fit(lambda s, x: (s - x).abs().mean((2, 3, 4)).min(0).values.mean())
    assert b < 0.4


def test_energy_distance_by_hand():
    """One channel, 1 x 1 patches: x = {0, 2}, y = {1, 5}. 2 E|x - y| = 2 (1 + 5 + 1 + 3) / 4 = 5, E|x - x'| = 2,
    E|y - y'| = 4 over pairs of different points: 5 - 2 - 4 = -1 (the unbiased estimate may be negative)."""
    x, y = torch.tensor([0.0, 2.0]).reshape(1, 1, 1, 2), torch.tensor([1.0, 5.0]).reshape(1, 1, 1, 2)
    assert energy_distance(x, y, sizes=(1,)).item() == pytest.approx(-1, abs=1e-3)
    # 3 x 3 patches, against the definition: every patch as a vector, every pair of vectors
    x, y = torch.randn(2, 3, 6, 7), torch.randn(2, 3, 5, 8) + 1
    p, q = (torch.nn.functional.unfold(v, 3).transpose(1, 2) / 27 ** 0.5 for v in (x, y))
    within = [torch.stack([torch.pdist(v).mean() for v in vs]) for vs in (p, q)]
    want = 2 * torch.cdist(p, q).mean((1, 2)) - within[0] - within[1]
    torch.testing.assert_close(energy_distance(x, y, sizes=(3,)), want, atol=1e-4, rtol=1e-4)


def test_energy_distance_tells_distributions_apart_and_not_arrangements():
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(8, 16, 16, 16, generator=g), torch.randn(8, 16, 16, 16, generator=g)
    assert energy_distance(x, y).mean().abs() < 0.01            # the same distribution: 0
    assert energy_distance(x, 1.5 * y).mean() > 0.05            # louder
    row = y[:, :, :, :1].expand(-1, -1, -1, 16)                 # right cells, repeated along the rows
    assert energy_distance(x, row, sizes=(3,)).mean() > 0.05    # 3 x 3 patches see it
    perm = torch.randperm(256, generator=g)
    torch.testing.assert_close(energy_distance(x, y.flatten(2)[..., perm].view_as(y), sizes=(1,)),
                               energy_distance(x, y, sizes=(1,)))


@pytest.mark.parametrize("scale", [0.0, 1e-4, 1.0, 1e3])
def test_gradients_are_finite_and_point_to_the_target(scale):
    """At every scale, also where samples meet exactly (the square root's slope at 0): one step against the gradient
    lowers the loss."""
    g = torch.Generator().manual_seed(0)
    x = (scale * torch.randn(1, 2, 4, 5, 5, generator=g)).expand(2, -1, -1, -1, -1).clone().requires_grad_(True)
    y = scale * torch.randn(2, 4, 5, 5, generator=g) + scale
    for loss in (lambda x: energy_score(x, y).sum(), lambda x: energy_distance(x[0], y).sum()):
        before = loss(x)
        grad, = torch.autograd.grad(before, x)
        assert before.isfinite() and grad.isfinite().all()
        if scale > 0.1:
            assert loss(x - 0.05 * scale * grad / grad.norm()) < before
