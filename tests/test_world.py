"""The zero-weight parts (stwm/world.py) on inputs whose answer is known in closed form."""

from __future__ import annotations

import math

import torch

from stwm.world import (blur, carry, crop_correlation, crop_tiles, fill, fixed_map, lowpass, mean_code, outline, project,
                        random_entities, shift, split_code, transport, warp, world_code, world_texture)


def crop_code(z: torch.Tensor, crop: int) -> torch.Tensor:
    """The code inference gives a clip z (N, C, h, w): over the crops of its frames."""
    return mean_code(crop_tiles(x, crop) for x in z)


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


def test_crop_tiles_cover_the_map():
    x = torch.arange(6 * 9, dtype=torch.float32).reshape(1, 6, 9)
    t = crop_tiles(x, 4)                                        # stride 2: rows 0, 2; columns 0, 2, 4
    assert t.shape == (6, 1, 4, 4) and torch.equal(t[4], x[:, 2:6, 2:6])
    assert crop_tiles(x, 8).shape == (1, 1, 6, 8)               # a side smaller than a crop: the whole of it


def test_transport_moves_mean_spread_and_correlation():
    """Two channels, independent in the source, 0.8 correlated in the target: after the transport the content has the
    target's statistics, correlation included; after the shift it still has its own."""
    g = torch.Generator().manual_seed(0)
    z = torch.randn(4, 2, 32, 32, generator=g)
    n = torch.randn(4, 2, 32, 32, generator=g)
    t = torch.stack([2 * n[:, 0] + 1, 0.8 * n[:, 0] + 0.6 * n[:, 1]], 1)
    ws, wt = (world_code(x).mean(0, keepdim=True) for x in (z, t))
    rs, rt = crop_correlation([z], 0.0), crop_correlation([t], 0.0)
    assert abs(rt[0, 1] - 0.8) < 0.03
    out = transport(z, ws, wt, rs, rt)
    torch.testing.assert_close(world_code(out).mean(0, keepdim=True), wt, atol=0.02, rtol=0)
    assert abs(crop_correlation([out], 0.0)[0, 1] - rt[0, 1]) < 0.02
    assert abs(crop_correlation([shift(z, ws, wt)], 0.0)[0, 1]) < 0.05


def test_transport_without_correlations_is_the_shift():
    """Shrinkage 1 forgets how the channels go together: what is left is AdaIN."""
    g = torch.Generator().manual_seed(0)
    z, t = torch.randn(1, 5, 16, 16, generator=g), 3 * torch.randn(1, 5, 16, 16, generator=g) - 1
    r = crop_correlation([z], 1.0)
    torch.testing.assert_close(r, torch.eye(5, dtype=r.dtype))
    torch.testing.assert_close(transport(z, world_code(z), world_code(t), r, crop_correlation([t], 1.0)),
                               shift(z, world_code(z), world_code(t)), atol=1e-4, rtol=1e-4)


def test_transport_of_few_samples_stays_bounded():
    """Fewer cells than channels: the raw correlation is singular, the shrunk one is not, and the map stays finite and
    moderate (one crop of 16 x 16 cells in 300 channels)."""
    g = torch.Generator().manual_seed(0)
    z, t = torch.randn(1, 300, 16, 16, generator=g), torch.randn(1, 300, 16, 16, generator=g)
    out = transport(z, world_code(z), world_code(t), crop_correlation([z]), crop_correlation([t]))
    assert out.isfinite().all() and out.abs().max() < 10 * z.abs().max()


def test_texture_is_made_of_pieces_of_the_crops():
    """Every 2 x 2 tile of the texture is a 2 x 2 piece of one of the crops, minus that crop's mean: crop n holds
    100 n + 0..29, row by row, and every channel comes from the same cell."""
    ref = (torch.arange(30.0).view(5, 6) + 100 * torch.arange(3)[:, None, None])[None, :, None]  # (1, 3, 1, 5, 6)
    ref = torch.cat([ref, -ref], 2)
    for seed in range(4):
        t = world_texture(ref, 7, 9, 2, torch.Generator().manual_seed(seed))
        assert t.shape == (2, 1, 2, 7, 9) and torch.equal(t[:, :, 0], -t[:, :, 1])
        for x in t[:, 0, 0]:
            cell = x + 14.5                                     # back to 0..29: the place in its crop
            assert cell.min() >= 0 and cell.max() <= 29
            right, down = (cell[:, 1:] - cell[:, :-1]) == 1, (cell[1:] - cell[:-1]) == 6
            # inside a tile neighbours stay neighbours: every second pair of columns, and of rows, whatever the phase
            assert right[:, 0::2].all() or right[:, 1::2].all()
            assert down[0::2].all() or down[1::2].all()


def test_texture_has_the_cells_and_the_grain_of_its_crops():
    """Over a large map: the channel covariance of the crops exactly as measured on them, neighbours half as correlated
    as in the crops (half of the neighbours share a tile of side 2), and nothing two cells apart. The crops: channel 1
    is channel 0 plus noise, and neighbours along a row go together."""
    g = torch.Generator().manual_seed(0)
    base = torch.randn(1, 40, 1, 16, 17, generator=g)
    first = base[..., 1:] + base[..., :-1]
    ref = 3 + torch.cat([first, base[..., 1:] + 0.5 * torch.randn(1, 40, 1, 16, 16, generator=g)], 2)
    t = world_texture(ref, 256, 256, 4, g)[:, 0]
    x = ref[0] - ref[0].mean((2, 3), keepdim=True)
    assert t.mean().abs() < 0.05                                # the crops' mean 3 is not in it
    for i, j in ((0, 0), (0, 1), (1, 1)):
        assert abs((t[:, i] * t[:, j]).mean() - (x[:, i] * x[:, j]).mean()) < 0.05
    lag = [(v[..., 0, :, :-d] * v[..., 0, :, d:]).mean() for v in (x, t) for d in (1, 2)]
    assert abs(lag[2] - lag[0] / 2) < 0.05 and abs(lag[3]) < 0.05


def test_texture_keeps_nothing_of_the_layout():
    """A crop with one bright column gives textures with no column of their own place: averaged over many draws,
    every cell looks the same."""
    ref = torch.zeros(1, 1, 1, 8, 8)
    ref[..., 3] = 1
    t = world_texture(ref, 8, 8, 4000, torch.Generator().manual_seed(0))[:, 0, 0]
    assert (t.mean(0) - t.mean()).abs().max() < 0.05
    assert (t.var(0) / t.var() - 1).abs().max() < 0.2
    a, b = (world_texture(ref, 8, 8, 1, torch.Generator().manual_seed(s)) for s in (1, 1))
    assert torch.equal(a, b)                                    # drawn from the generator alone


def test_fill_adds_the_prediction_and_the_share_of_texture():
    """gain None: the prediction alone, as before version 1.2. Gain 1 and no prediction: the texture's own detail,
    projected. Neither moves an entity's mean on fixed cells."""
    g = torch.Generator().manual_seed(0)
    masks, sig = halves(), torch.tensor([[1.0, 2.0]])
    s, m, t = (torch.randn(1, 3, 12, 16, generator=g) for _ in range(3))
    fixed = fixed_map(masks, 0)
    assert torch.equal(fill(s, m, None, None, masks, sig, fixed), project(s, m, masks, sig, fixed))
    ones = torch.ones_like(m)
    got = fill(s, 0 * m, ones, t, masks, sig, fixed)
    torch.testing.assert_close(got, project(s, t - lowpass(t, masks, sig), masks, sig, fixed))
    assert torch.equal(fill(s, m, 0 * ones, t, masks, sig, fixed), project(s, m, masks, sig, fixed))
