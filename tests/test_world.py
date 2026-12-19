"""The zero-weight parts (stwm/world.py) on inputs whose answer is known in closed form."""

from __future__ import annotations

import math

import torch

from stwm.world import (blur, carry, crop_code, fixed_map, lowpass, outline, project, random_entities, shift,
                        split_code, warp, world_code)


def halves(b: int = 1, h: int = 12, w: int = 16) -> torch.Tensor:
    """Two hard entities: the left and right halves of the grid, (b, 2, h, w)."""
    m = torch.zeros(b, 2, h, w)
    m[:, 0, :, : w // 2] = 1
    m[:, 1, :, w // 2:] = 1
    return m


def test_world_code_is_mean_and_log_std():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(2, 3, 64, 64, generator=g) * torch.tensor([0.5, 1.0, 2.0])[:, None, None] + 3.0
    mean, std = split_code(world_code(z))
    assert torch.allclose(mean, z.mean((2, 3)), atol=1e-6)
    assert torch.allclose(std, z.std((2, 3), unbiased=False), rtol=1e-3)


def test_world_code_weight_equals_code_of_the_masked_cells():
    z = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(1))
    weight = torch.zeros(1, 1, 8, 8)
    weight[..., :, :3] = 1
    sub = z[..., :, :3].reshape(1, 4, 1, 24)
    assert torch.allclose(world_code(z, weight), world_code(sub), atol=1e-6)


def test_shift_gives_the_target_code():
    g = torch.Generator().manual_seed(2)
    z = torch.randn(2, 5, 16, 16, generator=g) * 2 + 1
    dst = world_code(torch.randn(2, 5, 16, 16, generator=g) * 0.3 - 2)
    out = shift(z, world_code(z), dst)
    m_out, s_out = split_code(world_code(out))
    m_dst, s_dst = split_code(dst)
    assert torch.allclose(m_out, m_dst, atol=1e-5)
    assert torch.allclose(s_out, s_dst, rtol=1e-3)   # the 1e-4 variance floor of world_code


def test_blur_sigma_zero_is_identity_and_mass_is_kept_inside():
    x = torch.zeros(2, 1, 31, 31)
    x[:, :, 15, 15] = 1
    out = blur(x, torch.tensor([0.0, 2.0]))
    assert torch.equal(out[0], x[0])
    assert math.isclose(float(out[1].sum()), 1.0, rel_tol=1e-5)
    assert float(out[1, 0, 15, 15]) < 0.1                       # spread out


def test_lowpass_keeps_constants_and_does_not_leak_across_entities():
    m = halves()
    z = torch.zeros(1, 3, 12, 16)
    z[..., :8] = 2.0
    z[..., 8:] = -1.0
    out = lowpass(z, m, torch.tensor([[3.0, 5.0]]))
    assert torch.allclose(out, z, atol=1e-5)                    # each half is constant: nothing to remove


def test_lowpass_removes_detail_finer_than_the_cutoff():
    z = torch.zeros(1, 1, 32, 32)
    z[..., ::2, :] = 1.0                                        # stripes of period 2 cells, mean 0.5
    out = lowpass(z, torch.ones(1, 1, 32, 32), torch.tensor([[3.0]]))
    assert (out[..., 8:-8, 8:-8] - 0.5).abs().max() < 1e-3
    same = lowpass(z, torch.ones(1, 1, 32, 32), torch.tensor([[0.0]]))
    assert torch.allclose(same, z)                              # cutoff 0 keeps everything


def test_projection_at_init_is_the_kept_bands():
    g = torch.Generator().manual_seed(3)
    s = torch.randn(2, 4, 12, 16, generator=g)
    m, sig = halves(2), torch.tensor([[2.0, 3.0], [1.0, 4.0]])
    for slack in (0, 1):
        assert torch.equal(project(s, torch.zeros_like(s), m, sig, fixed_map(m, slack)), s)


def test_projection_cannot_change_an_entity_mean():
    s = torch.randn(1, 4, 12, 16, generator=torch.Generator().manual_seed(4))
    m, sig = halves(), torch.tensor([[2.0, 3.0]])
    g = torch.zeros_like(s)
    g[..., :8] = 5.0                                            # constant inside each entity: frequency 0 only
    g[..., 8:] = -3.0
    out = project(s, g, m, sig, torch.ones(1, 1, 12, 16))
    assert torch.allclose(out, s, atol=1e-4)


def test_projection_writes_everything_in_the_slack_band():
    s = torch.zeros(1, 2, 12, 16)
    g = torch.full_like(s, 1.5)
    out = project(s, g, halves(), torch.tensor([[2.0, 2.0]]), torch.zeros(1, 1, 12, 16))
    assert torch.allclose(out, g)


def test_outline_of_two_halves():
    edge = outline(halves())[0, 0]
    assert torch.equal(edge[:, 7:9], torch.ones(12, 2))
    assert edge[:, :7].abs().max() == 0 and edge[:, 9:].abs().max() == 0
    assert outline(torch.full((1, 2, 5, 5), 0.5)).abs().max() == 0


def test_outline_moves_little_when_masks_move_little():
    m = halves()
    d = 0.01 * torch.randn(m.shape, generator=torch.Generator().manual_seed(5))
    assert (outline(m + d) - outline(m)).abs().max() <= 2 * d.abs().max() * 2 + 1e-6


def test_fixed_map_band():
    m = halves()
    assert torch.equal(fixed_map(m, 0), torch.ones(1, 1, 12, 16))
    f = fixed_map(m, 1)[0, 0]
    assert f[:, 6:10].abs().max() == 0                          # outline columns 7-8, widened by 1
    assert torch.equal(f[:, :6], torch.ones(12, 6)) and torch.equal(f[:, 10:], torch.ones(12, 6))


def test_random_entities():
    g = torch.Generator().manual_seed(6)
    masks, sig = random_entities(64, 3, 10, 12, 2.0, 0.2, (0.5, 4.0), g)
    assert masks.shape == (64, 3, 10, 12) and sig.shape == (64, 3)
    assert torch.allclose(masks.sum(1), torch.ones(64, 10, 12), atol=1e-5)
    used = masks.amax((2, 3)) > 0
    assert used[:, 0].all() and (~used).any()                  # 1 to 3 entities; unused ones are all zero
    assert float(sig.min()) >= 0.5 and float(sig.max()) <= 4.0
    again, _ = random_entities(64, 3, 10, 12, 2.0, 0.2, (0.5, 4.0), torch.Generator().manual_seed(6))
    assert torch.equal(masks, again)


def test_warp_follows_a_known_shift():
    x = torch.arange(48.0).reshape(1, 1, 6, 8)
    assert torch.allclose(warp(x, torch.zeros(1, 2, 6, 8)), x)
    back = torch.zeros(1, 2, 6, 8)
    back[:, 1] = -1                                             # content moved one cell to the right
    out = warp(x, back)
    assert torch.allclose(out[..., 1:], x[..., :-1]) and torch.allclose(out[..., 0], x[..., 0])


def test_crop_code_of_a_crop_sized_map_is_its_world_code():
    z = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(7))
    torch.testing.assert_close(crop_code(z, 8), world_code(z))
    torch.testing.assert_close(crop_code(z, 16), world_code(z))   # a map smaller than a crop: the whole map


def test_crop_code_sits_below_the_whole_image_code():
    """Law of total variance: over a map whose halves differ in mean, the whole-map std also holds the variance
    between the halves; a typical crop's does not. Training sees crop codes, so inference must measure those."""
    g = torch.Generator().manual_seed(8)
    z = torch.randn(1, 4, 16, 32, generator=g)
    z[..., 16:] += 3.0
    whole, crops = split_code(world_code(z))[1], split_code(crop_code(z, 8))[1]
    assert (whole > 1.5).all() and (crops < 1.4).all()       # sqrt(1 + 1.5^2) = 1.8 against about 1 (+ the seam)
    # the means agree up to the tiling, which counts border cells in fewer crops than inner ones
    torch.testing.assert_close(split_code(crop_code(z, 8))[0], split_code(world_code(z))[0], atol=0.05, rtol=0)


def test_carry_moves_noise_without_mixing_it():
    """A whole-cell pan: each cell takes exactly the noise of the cell it came from (no bilinear averaging, which
    would shrink its variance), and zero motion carries the noise unchanged."""
    n = torch.randn(1, 3, 6, 9, generator=torch.Generator().manual_seed(9))
    back = torch.zeros(1, 2, 6, 9)
    assert torch.equal(carry(n, back), n)
    back[:, 1] = -2                                             # each cell came from two cells to its left
    out = carry(n, back)
    assert torch.equal(out[..., 2:], n[..., :-2])
    half = back.clone()
    half[:, 1] = -0.4                                           # sub-cell motion: values move whole, never mix
    vals = set(n.flatten().tolist())
    assert set(carry(n, half).flatten().tolist()) <= vals
