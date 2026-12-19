"""The latent cache and the crop sampler, on procedural files and a random-weight encoder."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from conftest import ROOT, smoke_overrides

from stwm.config import load_config
from stwm.latents import CropSampler, _flow_cells, build_bank, fingerprint, split
from stwm_utils.encoders import LatentStats, build_encoder
from stwm_utils.testing import panning_clip


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bank")
    cfg = load_config(ROOT / "configs" / "smoke.toml", smoke_overrides(tmp))
    torch.manual_seed(0)
    E = build_encoder("convnextv2", variant="convnextv2_atto.fcmae", pretrained=False)
    stats = LatentStats(E.info.channels)
    spec = {"kind": "convnextv2", "variant": "convnextv2_atto.fcmae", "pretrained": False}
    return cfg, E, stats, spec, build_bank(E, stats, spec, cfg, "cpu")


def test_bank_layout(bank):
    cfg, E, _, _, b = bank
    arts = [e for e in b.entries if e.kind == "art"]
    vids = [e for e in b.entries if e.kind == "video"]
    assert {e.category for e in arts} == {"synthetic-a", "synthetic-b"}
    assert {e.scale for e in b.entries} == set(cfg.latents.scales)
    assert len(arts) == 24 * len(cfg.latents.scales)
    for e in b.entries[:5] + vids[:5]:
        lat = b.latent(b.entries.index(e))
        assert lat.dtype == np.float16 and lat.shape == (E.info.channels, e.h, e.w)
        assert min(e.h, e.w) * 8 == e.scale
    last = [e for e in vids if e.next < 0]
    assert len(last) == 4 * len(cfg.latents.scales)            # one last frame per video and scale
    first = vids[0]
    assert b.entries[first.next].group == first.group and first.flow is not None
    assert b.flow(b.entries.index(first)).shape == (3, first.h, first.w)


def test_bank_is_not_recomputed(bank):
    cfg, E, stats, spec, b = bank
    before = {e.path: e.path.stat().st_mtime_ns for e in b.entries}
    again = build_bank(E, stats, spec, cfg, "cpu")
    assert [e.path for e in again.entries] == [e.path for e in b.entries]
    assert all(e.path.stat().st_mtime_ns == before[e.path] for e in again.entries)


def test_fingerprint_follows_the_statistics():
    stats = LatentStats(8)
    other = LatentStats(8)
    other.mean += 1
    spec = {"kind": "x"}
    assert fingerprint(spec, stats) == fingerprint(spec, LatentStats(8))
    assert fingerprint(spec, stats) != fingerprint(spec, other)
    assert fingerprint(spec, stats) != fingerprint({"kind": "y"}, stats)


def test_split_keeps_every_scale_and_frame_of_a_source_together(bank):
    _, _, _, _, b = bank
    tr, va = split(b, 0.2, 1, seed=0)
    assert sorted(tr + va) == list(range(len(b)))
    g_tr, g_va = {b.entries[i].group for i in tr}, {b.entries[i].group for i in va}
    assert g_tr.isdisjoint(g_va)
    assert {g.split("/")[1] for g in g_va if g.startswith("art/")} == {"synthetic-a", "synthetic-b"}
    assert any(g.startswith("video/") for g in g_va)            # 4 videos >= 1 + 3


def test_flow_cells_of_a_known_pan():
    frames, _ = panning_clip(t=2, h=64, w=96, dx=8)
    fl = _flow_cells(frames[0], frames[1], 8).astype(np.float32)
    inner = (slice(2, -2), slice(2, -2))
    assert np.allclose(fl[0][inner], 0, atol=0.15)              # dy
    assert np.allclose(fl[1][inner], -1, atol=0.15)             # dx: the next frame's cell came from one cell left
    assert fl[2][inner].mean() > 0.9                            # visible


def test_sampler_items(bank):
    _, E, _, _, b = bank
    tr, _ = split(b, 0.05, 2, seed=0)
    s = CropSampler(b, tr, 8, 1.0, 0.5, temporal=True)
    batch = s.batch(np.random.default_rng(0), 6)
    C = E.info.channels
    assert batch["z"].shape == (6, C, 8, 8) and batch["z"].dtype == torch.float32
    assert batch["away"].shape == (6,) and "refs" not in batch
    assert batch["back"].shape == (6, 2, 8, 8) and batch["valid"].shape == (6, 1, 8, 8)
    assert batch["video"].min() == 1                            # content_video_ratio 1
    assert batch["has_next"].sum() >= 1
    stream = s.stream(2, seed=1)
    assert next(stream)["z"].shape == (2, C, 8, 8)


def test_stream_resumes_at_any_step(bank):
    """Step t's batch depends on (seed, t) only: a stream started at step 3 gives the 4th batch of one started at 0."""
    _, _, _, _, b = bank
    tr, _ = split(b, 0.05, 2, seed=0)
    s = CropSampler(b, tr, 8, 0.5, 0.5, temporal=True)
    it = s.stream(2, seed=5)
    first = [next(it) for _ in range(4)][-1]
    later = next(s.stream(2, seed=5, start=3))
    assert first.keys() == later.keys() and all(torch.equal(first[k], later[k]) for k in first)


def test_code_crop_sits_away_from_the_content_crop(bank):
    """The second crop of the content image (its world code, and the critic's "wrong place" detail) is the farthest
    of a few random places, so it rarely lands on the content crop itself."""
    _, _, _, _, b = bank
    tr, _ = split(b, 0.05, 2, seed=0)
    s = CropSampler(b, tr, 4, 0.5, 0.5, temporal=False)
    away = s.batch(np.random.default_rng(1), 64)["away"]
    assert (away >= 2).float().mean() > 0.8
