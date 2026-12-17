"""The trained modules: shapes, initial state, receptive field, sizes; and the critics' augmentation."""

from __future__ import annotations

import pytest
import torch

from stwm.augment import AdaptiveP, augment
from stwm.critics import PatchCritic, WorldCritic, random_patches
from stwm.generator import Generator
from stwm.world import GUIDE_CHANNELS
from stwm_utils.nn import count_params


def randomise_head(G: Generator) -> None:
    torch.manual_seed(0)
    torch.nn.init.normal_(G.head[1].weight, std=0.1)


@pytest.mark.parametrize("widths,blocks", [([32], [2]), ([32, 48], [1, 2])])
def test_generator_writes_nothing_at_init(widths, blocks):
    G = Generator(16, 32, widths, blocks)
    s, code = torch.randn(2, 16, 12, 10), torch.randn(2, 32)
    out = G(s, torch.randn(2, GUIDE_CHANNELS, 12, 10), code)
    assert out.shape == s.shape and out.abs().max() == 0


@pytest.mark.parametrize("widths,blocks", [([16], [2]), ([16, 16], [1, 1])])
def test_generator_receptive_field(widths, blocks):
    """The impulse response of a randomised G spreads exactly as far as receptive_field() says."""
    G = Generator(4, 8, widths, blocks).eval()
    randomise_head(G)
    n = 41
    s = torch.zeros(1, 4, n, n)
    guide, code = torch.zeros(1, GUIDE_CHANNELS, n, n), torch.zeros(1, 8)
    base = G(s, guide, code)
    s[..., n // 2, n // 2] = 1
    diff = (G(s, guide, code) - base).abs().sum(1)[0] > 0
    cols = torch.nonzero(diff.any(0)).flatten()
    reach = int(cols.max() - cols.min()) + 1
    assert reach == G.receptive_field()


def test_world_code_enters_only_once_film_learns():
    G = Generator(8, 16, [16], [2]).eval()
    randomise_head(G)
    s, guide = torch.randn(1, 8, 8, 8), torch.randn(1, GUIDE_CHANNELS, 8, 8)
    a, b = G(s, guide, torch.randn(1, 16)), G(s, guide, torch.randn(1, 16))
    assert torch.equal(a, b)                                    # FiLM's last layer starts at zero
    torch.nn.init.normal_(G.film[2].weight, std=0.1)
    assert not torch.allclose(G(s, guide, torch.randn(1, 16)), G(s, guide, torch.randn(1, 16)))


def test_default_sizes():
    """The parameter counts the README quotes (192 encoder channels, code 384)."""
    assert count_params(Generator(192, 384)) == 1_128_512
    assert count_params(Generator(192, 384, [128, 192], [2, 4])) == 2_111_104
    assert count_params(WorldCritic(192, 384)) == 584_577
    assert count_params(PatchCritic(192)) == 303_361


def test_critic_shapes():
    C = WorldCritic(16, 32, [16, 24], [1, 1])
    assert C(torch.randn(3, 16, 8, 8), torch.randn(3, 32)).shape == (3,)
    P = PatchCritic(16, patch=4, width=16, blocks=2, hidden=16)
    z = torch.randn(3, 16, 8, 8)
    patches = random_patches(z, 5, 4, torch.Generator().manual_seed(0))
    assert patches.shape == (3, 5, 16, 4, 4)
    assert P(patches, torch.randn(3, 2, 16, 4, 4)).shape == (3, 5)


def test_random_patches_are_crops():
    z = torch.arange(2 * 1 * 6 * 6.0).reshape(2, 1, 6, 6)
    p = random_patches(z, 3, 2, torch.Generator().manual_seed(1))
    for i in range(2):
        for j in range(3):
            hits = [(y, x) for y in range(5) for x in range(5) if torch.equal(z[i, :, y:y + 2, x:x + 2], p[i, j])]
            assert hits


def test_augment():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(64, 2, 8, 8, generator=g)
    assert augment(z, 0.0, 2, 4, g) is z
    out = augment(z, 1.0, 0, 3, g)
    zeros = (out == 0).all(1).sum((1, 2))
    assert (zeros == 9).all()                                   # one 3 x 3 square per item
    shifted = augment(z, 1.0, 2, 0, g)
    assert shifted.shape == z.shape and not torch.equal(shifted, z)


def test_adaptive_p_moves_toward_the_target():
    ada = AdaptiveP(p=0.2, target=0.6, speed=0.1)
    ada.observe(torch.ones(8))                                  # the critic is sure of every real latent
    assert ada.update() == 1.0 and abs(ada.p - 0.3) < 1e-9
    ada.observe(-torch.ones(8))
    ada.update()
    assert abs(ada.p - 0.2) < 1e-9
    for _ in range(20):
        ada.observe(torch.ones(4))
        ada.update()
    assert ada.p == 0.8                                         # capped at p_max
