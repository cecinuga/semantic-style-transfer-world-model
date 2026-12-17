import numpy as np
import torch

from stwm_utils.config import load_config
from stwm_utils.data import ClipSampler, fixed_clips, make_synthetic, move_still, split_data


def test_synthetic_split_and_clips(tmp_path):
    vids, pnts = make_synthetic(tmp_path, n_videos=3, n_frames=12, n_paintings=6, size=96)
    split = split_data(vids, pnts, val_videos=1, val_paintings=0.2)
    assert split.train_videos and split.val_videos and split.val_paintings
    s = ClipSampler(split.train_videos, split.train_paintings, clip_len=4, crop=48)
    rng = np.random.default_rng(0)
    for kind in ("video", "painting"):
        clip, k = s.sample(rng, kind)
        assert k == kind and clip.shape == (4, 48, 48, 3) and clip.dtype == np.uint8
    batch = fixed_clips(s, 2, "video", seed=1)
    assert batch.shape == (2, 4, 3, 48, 48) and 0 <= batch.min() and batch.max() <= 1
    assert torch.equal(batch, fixed_clips(s, 2, "video", seed=1))  # deterministic validation set


def test_moving_still_moves_smoothly():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:96, 0:96] / 96
    region = torch.from_numpy(np.stack([np.sin(20 * xx), np.cos(17 * yy), xx * yy]).astype(np.float32))[None] * 0.5 + 0.5
    frames = move_still(region, 5, 64, rng)
    assert frames.shape == (5, 3, 64, 64)
    d = [(frames[t + 1] - frames[t]).abs().mean().item() for t in range(4)]
    assert all(x > 0 for x in d) and max(d) < 0.2  # it moves, and not too much per frame


def test_config_overrides(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[decoder]\nsteps = 7\n[data]\nsynthetic = true\n')
    cfg = load_config(p, ["decoder.lr=2e-4", "data.strides=[1, 3]", "encoder.kind=jepa", "data.workers=0"])
    assert cfg.decoder.steps == 7 and cfg.decoder.lr == 2e-4 and cfg.data.strides == [1, 3]
    assert cfg.encoder.kind == "jepa" and cfg.data.synthetic is True and cfg.data.workers == 0
