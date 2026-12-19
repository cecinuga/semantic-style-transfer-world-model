"""The trained modules: shapes, initial state, receptive field, noise input, sizes; and the critic's augmentation."""

from __future__ import annotations

import pytest
import torch

from stwm.augment import AdaptiveP, augment
from stwm.critics import WorldCritic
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


def test_noise_enters_once_g_learns():
    """G's noise map is one of its inputs: no effect at initialisation (zero head), different samples once trained;
    noise None is the all-zero map, the noise's mean."""
    G = Generator(8, 16, [16], [2], noise_channels=4).eval()
    s, guide, code = torch.randn(2, 8, 8, 8), torch.randn(2, GUIDE_CHANNELS, 8, 8), torch.randn(2, 16)
    assert torch.equal(G(s, guide, code, torch.randn(2, 4, 8, 8)), G(s, guide, code))
    randomise_head(G)
    a, b = G(s, guide, code, torch.randn(2, 4, 8, 8)), G(s, guide, code, torch.randn(2, 4, 8, 8))
    assert not torch.allclose(a, b)
    assert torch.equal(G(s, guide, code), G(s, guide, code, torch.zeros(2, 4, 8, 8)))
    gen = torch.Generator().manual_seed(3)
    n = G.noise(5, 6, 7, gen)
    assert n.shape == (5, 4, 6, 7) and torch.equal(n, G.noise(5, 6, 7, torch.Generator().manual_seed(3)))


def test_generator_without_noise():
    """noise_channels 0 is a deterministic G, the layout of a v1.0 checkpoint."""
    G = Generator(8, 16, [16], [1], noise_channels=0)
    assert G.stem.in_channels == 8 + GUIDE_CHANNELS
    assert G(torch.randn(1, 8, 6, 6), torch.randn(1, GUIDE_CHANNELS, 6, 6), torch.randn(1, 16)).shape == (1, 8, 6, 6)


def test_default_sizes():
    """The parameter counts the README quotes (192 encoder channels, code 384, 8 noise channels)."""
    assert count_params(Generator(192, 384)) == 1_129_536
    assert count_params(Generator(192, 384, [128, 192], [2, 4])) == 2_112_128
    assert count_params(WorldCritic(2 * 192 + GUIDE_CHANNELS, 384)) == 609_537


def test_critic_shapes():
    C = WorldCritic(2 * 16 + GUIDE_CHANNELS, 32, [16, 24], [1, 1])
    assert C(torch.randn(3, 2 * 16 + GUIDE_CHANNELS, 8, 8), torch.randn(3, 32)).shape == (3,)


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


def test_adaptive_p_state_holds_the_pending_evidence():
    """A run resumed between two updates of p must move p as the uninterrupted run would (AGENTS.md, R2)."""
    ada = AdaptiveP(p=0.2, target=0.6, speed=0.1)
    ada.observe(torch.ones(4))
    again = AdaptiveP(p=0.5, target=0.6, speed=0.1)
    again.load_state_dict(ada.state_dict())
    again.observe(-torch.ones(4))
    ada.observe(-torch.ones(4))
    assert again.update() == ada.update() == 0.0 and again.p == ada.p
