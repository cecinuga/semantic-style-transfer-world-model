"""The generator: shapes, initial state, receptive field, how the world enters, sizes, and the older layouts."""

from __future__ import annotations

import pytest
import torch

from stwm.generator import Generator
from stwm.world import GUIDE_CHANNELS
from stwm_utils.nn import count_params


def randomise_head(G: Generator) -> None:
    torch.manual_seed(0)
    torch.nn.init.normal_(G.head[1].weight, std=0.1)


@pytest.mark.parametrize("widths,blocks", [([32], [2]), ([32, 48], [1, 2])])
def test_generator_predicts_nothing_and_leaves_all_the_texture_at_init(widths, blocks):
    """mean 0 and gain 1: the output at step 0 is the untrained answer, kept bands plus the texture."""
    G = Generator(16, 32, widths, blocks)
    s, code = torch.randn(2, 16, 12, 10), torch.randn(2, 32)
    mean, gain = G(s, torch.randn(2, GUIDE_CHANNELS, 12, 10), code)
    assert mean.shape == gain.shape == s.shape
    assert mean.abs().max() == 0 and torch.equal(gain, torch.ones_like(gain))


@pytest.mark.parametrize("widths,blocks", [([16], [2]), ([16, 16], [1, 1])])
def test_generator_receptive_field(widths, blocks):
    """The impulse response of a randomised G spreads exactly as far as receptive_field() says."""
    G = Generator(4, 8, widths, blocks).eval()
    randomise_head(G)
    n = 41
    s = torch.zeros(1, 4, n, n)
    guide, code = torch.zeros(1, GUIDE_CHANNELS, n, n), torch.zeros(1, 8)
    base = G(s, guide, code)[0]
    s[..., n // 2, n // 2] = 1
    diff = (G(s, guide, code)[0] - base).abs().sum(1)[0] > 0
    cols = torch.nonzero(diff.any(0)).flatten()
    reach = int(cols.max() - cols.min()) + 1
    assert reach == G.receptive_field()


def test_world_code_enters_only_once_film_learns():
    G = Generator(8, 16, [16], [2]).eval()
    randomise_head(G)
    torch.nn.init.normal_(G.gain.weight, std=0.1)
    s, guide = torch.randn(1, 8, 8, 8), torch.randn(1, GUIDE_CHANNELS, 8, 8)
    a, b = G(s, guide, torch.randn(1, 16)), G(s, guide, torch.randn(1, 16))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])   # FiLM's last layer starts at zero
    torch.nn.init.normal_(G.film[2].weight, std=0.1)
    a, b = G(s, guide, torch.randn(1, 16)), G(s, guide, torch.randn(1, 16))
    assert not torch.allclose(a[0], b[0]) and not torch.allclose(a[1], b[1])


def test_a_v1_1_generator_reads_noise_and_has_no_texture():
    """The layout of a v1.1 checkpoint: a noise map at the input (None = all zeros, the noise's mean), one output."""
    G = Generator(8, 16, [16], [2], noise_channels=4, texture=False).eval()
    s, guide, code = torch.randn(2, 8, 8, 8), torch.randn(2, GUIDE_CHANNELS, 8, 8), torch.randn(2, 16)
    assert not hasattr(G, "gain")
    randomise_head(G)
    a, gain = G(s, guide, code, torch.randn(2, 4, 8, 8))
    assert gain is None and not torch.allclose(a, G(s, guide, code, torch.randn(2, 4, 8, 8))[0])
    assert torch.equal(G(s, guide, code)[0], G(s, guide, code, torch.zeros(2, 4, 8, 8))[0])
    gen = torch.Generator().manual_seed(3)
    n = G.noise(5, 6, 7, gen)
    assert n.shape == (5, 4, 6, 7) and torch.equal(n, G.noise(5, 6, 7, torch.Generator().manual_seed(3)))


def test_a_v1_0_generator_is_deterministic():
    """noise_channels 0 and no texture: the layout of a v1.0 checkpoint."""
    G = Generator(8, 16, [16], [1], noise_channels=0, texture=False)
    assert G.stem.in_channels == 8 + GUIDE_CHANNELS
    out, gain = G(torch.randn(1, 8, 6, 6), torch.randn(1, GUIDE_CHANNELS, 6, 6), torch.randn(1, 16))
    assert out.shape == (1, 8, 6, 6) and gain is None


def test_default_sizes():
    """The parameter counts docs/version-1.2.md quotes (192 encoder channels, code 384), and v1.1's."""
    assert count_params(Generator(192, 384)) == 1_153_280
    assert count_params(Generator(192, 384, [128, 192], [2, 4])) == 2_135_872
    assert count_params(Generator(192, 384, noise_channels=8, texture=False)) == 1_129_536
