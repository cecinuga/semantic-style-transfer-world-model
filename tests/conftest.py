"""Shared fixtures: the smoke checkpoints (procedural data, random atto encoder) and a synthetic clip."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "utils"))
sys.path.insert(0, str(ROOT.parent / "training-dashboard" / "python"))


def smoke_overrides(tmp: Path) -> list[str]:
    """Send every file the smoke config writes into tmp."""
    return [f"run.logdir={tmp / 'runs'}", f"run.ckpt_dir={tmp / 'ck'}", f"data.cache_dir={tmp / 'cache'}",
            f"latents.cache_dir={tmp / 'cache' / 'latents'}"]


@pytest.fixture(scope="session")
def smoke_ckpts(tmp_path_factory):
    """(tmp folder, decoder checkpoint, semantic checkpoint) from the smoke config: both stages, a few steps."""
    from stwm.config import load_config
    from stwm.semantic import train_semantic
    from stwm_utils.training import train_decoder

    tmp = tmp_path_factory.mktemp("smoke")
    over = smoke_overrides(tmp)
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        train_decoder(load_config("configs/smoke.toml", over + ["decoder.steps=4", "decoder.eval_every=2",
                                                                 "decoder.sample_every=2", "decoder.ckpt_every=2"]))
        dec = tmp / "ck" / "decoder.pt"
        sem = train_semantic(load_config("configs/smoke.toml", over), str(dec))
    finally:
        os.chdir(cwd)
    return tmp, dec, sem


def blobs_clip(t: int = 12, h: int = 64, w: int = 96, seed: int = 0) -> np.ndarray:
    """A textured background with two coloured discs moving across it, RGB uint8 (t, h, w, 3)."""
    from stwm_utils.testing import texture

    rng = np.random.default_rng(seed)
    bg = texture(h, w + 2 * t, seed)
    yy, xx = np.mgrid[0:h, 0:w]
    out = []
    for k in range(t):
        f = bg[:, k:k + w].copy()
        for (cy, cx, r, col) in [(h * 0.35, 20 + 2 * k, 12, (220, 40, 40)), (h * 0.65, w - 25 - k, 14, (30, 60, 220))]:
            f[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = col
        out.append(f)
    return np.stack(out) + rng.integers(0, 3, (t, h, w, 3), dtype=np.uint8)
