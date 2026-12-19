"""Inference: entity sizes and cutoffs with known answers, then the whole pipeline on a synthetic clip."""

from __future__ import annotations

import operator

import numpy as np
import pytest
import torch
from conftest import blobs_clip

from stwm.config import StylizeCfg
from stwm.generator import Generator
from stwm.pipeline import (SemanticSTWM, background_entity, clip_noise, cutoff_bounds, cutoffs, in_order, thickness,
                           worker_count)
from stwm_utils.decoder import CausalDecoder
from stwm_utils.encoders import LatentStats, build_encoder
from stwm_utils.testing import texture

SMALL = dict(window=4, overlap=1, walk_steps=4, min_cells=4, max_entities=4)


@pytest.fixture(scope="module")
def model():
    """A random atto encoder, a small decoder with a non-flat head, and G with a random head."""
    torch.manual_seed(0)
    E = build_encoder("convnextv2", variant="convnextv2_atto.fcmae", pretrained=False)
    c = E.info.channels
    D = CausalDecoder(c, widths=(32, 16, 16, 8), blocks=(1, 1, 1, 0))
    G = Generator(c, 2 * c, [16], [1], noise_channels=4)
    with torch.no_grad():
        D.head[1].weight.normal_(0, 0.1)
        G.head[1].weight.normal_(0, 0.1)
    return SemanticSTWM(E, LatentStats(c), D, G, StylizeCfg(**SMALL), scales=[64], crop=32, cutoff_range=(0.5, 3.0))


def test_thickness_of_a_square():
    labels = np.zeros((2, 20, 20), np.int64)
    labels[:, 5:15, 5:15] = 1
    th = thickness(labels, 3)
    assert abs(th[1] - 10) <= 1                                 # a 10-cell square is 10 cells thick
    assert th[0] > 0 and th[2] == 0                             # the frame around it; entity 2 never appears


def test_background_is_the_entity_on_the_frame_border():
    labels = np.ones((3, 12, 12), np.int64)
    labels[:, 3:9, 3:9] = 0                                     # entity 0 is larger but never touches the border
    labels[:, 4:8, 4:8] = 2
    assert background_entity(labels, 3) == 1


def test_cutoffs():
    labels = np.zeros((1, 40, 40), np.int64)
    labels[0, 10:30, 10:30] = 1
    th = thickness(labels, 2)
    assert th[1] == 20 and 10 <= th[0] <= 12                    # a ring 10 cells wide, a little more in its corners
    sig, bg = cutoffs(labels, 2, StylizeCfg(cutoff_fraction=0.1, background_fraction=0.5))
    assert bg == 0
    assert abs(sig[1] - 0.1 * th[1]) < 1e-6 and abs(sig[0] - 0.5 * th[0]) < 1e-6
    big, _ = cutoffs(labels, 2, StylizeCfg(cutoff_fraction=0.01, background_fraction=2.0, cutoff_max=8.0))
    assert big[0] == 8.0 and big[1] == 0.5                      # clamped to [cutoff_min, cutoff_max]
    same, _ = cutoffs(labels, 2, StylizeCfg(cutoff_fraction=0.1, background_fraction=-1))
    assert abs(same[0] - 0.1 * thickness(labels, 2)[0]) < 1e-5


def test_cutoffs_default_to_the_trained_range():
    """cutoff_min / cutoff_max 0 mean the range G was trained on (saved in the checkpoint), so inference never asks G
    for a cutoff it never saw unless told to."""
    assert cutoff_bounds(StylizeCfg(), (0.5, 6.0)) == (0.5, 6.0)
    assert cutoff_bounds(StylizeCfg(cutoff_max=4.0), (0.5, 6.0)) == (0.5, 4.0)
    labels = np.zeros((1, 40, 40), np.int64)
    labels[0, 10:30, 10:30] = 1
    sig, _ = cutoffs(labels, 2, StylizeCfg(cutoff_fraction=0.5), trained=(0.5, 6.0))
    assert sig.max() == 6.0


def test_cutoffs_outside_the_trained_range_warn(model):
    clip, style = blobs_clip(2, 64, 96), texture(80, 96, seed=3)
    prep = model.prepare(clip, [style])
    with pytest.warns(UserWarning, match="trained on"):
        model.render(prep, cutoff_max=8.0)


def test_noise_is_drawn_once_and_carried():
    """A clip panning one cell per frame: every frame's noise is the first frame's, moved along, never redrawn."""
    G = Generator(4, 8, [8], [1], noise_channels=3)
    back = np.zeros((4, 2, 6, 10), np.float32)
    back[1:, 1] = -1
    n = clip_noise(G, back, seed=2)
    assert n.shape == (4, 3, 6, 10)
    for t in range(1, 4):
        assert torch.equal(n[t][..., t:], n[0][..., :-t])
    assert torch.equal(n, clip_noise(G, back, seed=2)) and not torch.equal(n, clip_noise(G, back, seed=3))


def test_another_seed_gives_another_detail(model):
    clip, style = blobs_clip(2, 64, 96), texture(80, 96, seed=3)
    prep = model.prepare(clip, [style])
    a, b = model.render(prep, seed=0), model.render(prep, seed=1)
    assert not np.array_equal(a.frames, b.frames)
    assert np.array_equal(a.frames, model.render(prep, seed=0).frames)


def test_world_code_is_the_crop_code_at_the_training_scales(model):
    """The reference's code is measured as training measures codes: on crops, at every training scale."""
    from stwm.world import crop_code

    from stwm_utils.data import crop_to_multiple, resize_short

    style = texture(80, 96, seed=3)
    z = model.encode(crop_to_multiple(resize_short(style, 64)[None], 8))
    assert z.shape[-1] > model.crop                             # several crops, not one code over the whole image
    torch.testing.assert_close(model.world([style]), crop_code(z, model.crop))


def test_a_v1_0_checkpoint_still_runs(smoke_ckpts, tmp_path):
    """v1.0 checkpoints (no noise input, no saved cutoff range or crop) load as a deterministic G trained on cutoffs
    up to 6 cells (AGENTS.md, S7)."""
    _, _, sem = smoke_ckpts
    ck = torch.load(sem, weights_only=False)
    args = {k: v for k, v in ck["generator_args"].items() if k != "noise_channels"}
    old = Generator(ck["code_dim"] // 2, ck["code_dim"], noise_channels=0, **args)
    ck.update(generator=old.state_dict(), generator_args=args)
    for k in ("cutoff_range", "crop", "version"):
        ck.pop(k)
    torch.save(ck, tmp_path / "v1_0.pt")
    m = SemanticSTWM.load(tmp_path / "v1_0.pt", StylizeCfg(**SMALL))
    assert m.G.noise_channels == 0 and m.cutoff_range == (0.5, 6.0) and m.crop == 16
    r = m.stylize(blobs_clip(2, 64, 96), [texture(80, 96, seed=3)])
    assert r.frames.shape == (2, 80, 120, 3)                    # processed at the largest training scale, 80 px


def test_stylize_a_clip(model):
    clip, style = blobs_clip(8, 64, 96), texture(80, 96, seed=3)
    r = model.stylize(clip, [style])
    T, K = 8, r.memberships.shape[1]
    assert r.frames.shape == r.source.shape == (T, 64, 96, 3) and r.frames.dtype == np.uint8
    assert r.memberships.shape == (T, K, 8, 12) and K >= 2
    assert np.allclose(r.memberships.sum(1), 1, atol=1e-5)
    assert r.cutoffs.shape == (K,) and 0 <= r.background < K
    again = model.stylize(clip, [style])
    assert np.array_equal(r.frames, again.frames)               # deterministic


def test_strength_zero_without_shift_is_the_decoded_input(model):
    clip, style = blobs_clip(4, 64, 96), texture(80, 96, seed=3)
    r = model.stylize(clip, [style], strength=0.0, shift=False)
    z = model.encode(r.source)
    state, ref = None, []
    with torch.no_grad():
        for t in range(len(z)):
            x, state = model.D.step(z[t:t + 1], state)
            ref.append((x.clamp(0, 1) * 255 + 0.5).byte().permute(0, 2, 3, 1).numpy()[0])
    assert np.array_equal(r.frames, np.stack(ref))


def test_knobs_change_the_output_and_prepare_is_reused(model):
    clip, style = blobs_clip(4, 64, 96), texture(80, 96, seed=3)
    prep = model.prepare(clip, [style])
    a = model.render(prep, cutoff_fraction=0.05)
    b = model.render(prep, cutoff_fraction=0.5)
    c = model.render(prep, cutoff_fraction=0.05, slack=1)
    assert not np.array_equal(a.frames, b.frames) and not np.array_equal(a.frames, c.frames)
    assert np.array_equal(a.frames, model.stylize(clip, [style], cutoff_fraction=0.05).frames)


def test_an_image_and_several_references(model):
    img = blobs_clip(1, 64, 96)
    r = model.stylize(img, [texture(80, 96, seed=1), texture(64, 64, seed=2)], colour=0.5)
    assert r.frames.shape == (1, 64, 96, 3)
    with pytest.raises(ValueError, match="reference"):
        model.stylize(img, [])


def test_worker_processes_give_the_same_labels(model):
    clip = blobs_clip(12, 64, 96)                               # window 4, overlap 1: four windows to link
    z = model.encode(clip)
    one = model.labels(z, clip, model.with_options(workers=1))
    two = model.labels(z, clip, model.with_options(workers=2))
    assert one.max() >= 1 and np.array_equal(one, two)


def test_in_order_keeps_the_order_and_hands_out_at_most_workers_jobs():
    read = []

    def jobs():
        for i in range(7):
            read.append(i)
            yield i, 10

    for r, out in enumerate(in_order(operator.mul, jobs(), 3)):
        assert out == 10 * r and len(read) <= r + 3             # result r arrives before job r + 3 is even read
    assert list(in_order(operator.mul, jobs(), 1)) == [10 * i for i in range(7)]


def test_worker_count():
    assert worker_count(1, 5) == 1 and worker_count(4, 2) == 2 and worker_count(3, 0) == 1
    assert 1 <= worker_count(0, 64) <= 64 and worker_count(0, 1) == 1
