"""Synthetic inputs with known answers, for the tests of utils and of every version.

Nothing here downloads anything: textures are random, clips pan by a known amount (so their exact
flow is known), and the Sintel zips are miniatures named as on the server, so that the downloader
reads them from its cache folder. Needs the utils folder itself (an editable install or the source
tree), because the Sintel miniatures use the downloader in utils/scripts.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np

from .flow import ClipFlow

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"   # the dataset downloaders


def texture(h: int, w: int, seed: int = 0) -> np.ndarray:
    """A smooth random RGB texture, uint8."""
    import cv2

    rng = np.random.default_rng(seed)
    small = rng.random((h // 8 + 2, w // 8 + 2, 3)).astype(np.float32)
    return (cv2.resize(small, (w + 16, h + 16), interpolation=cv2.INTER_CUBIC)[8:8 + h, 8:8 + w].clip(0, 1) * 255).astype(np.uint8)


def panning_clip(t: int = 8, h: int = 48, w: int = 64, dx: int = 2, seed: int = 0) -> tuple[np.ndarray, ClipFlow]:
    """A texture panning dx px to the right per frame, with its exact flow: content at x in frame t is at x + dx
    in frame t + 1; the dx columns entering on the left are new."""
    big = texture(h, w + dx * t, seed)
    frames = np.stack([big[:, dx * (t - k):dx * (t - k) + w] for k in range(t)])
    flow = np.zeros((h, w, 2), np.float32)
    flow[..., 0] = dx
    valid = np.ones((h, w), bool)
    valid[:, w - dx:] = False                     # these leave the frame
    return frames, ClipFlow([flow] * (t - 1), [valid] * (t - 1), "exact")


def get_sintel():
    """The downloader module utils/scripts/get_sintel.py."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    import get_sintel

    return get_sintel


def fake_sintel_zips(cache: Path, seqs=("alley_9", "cave_9"), t: int = 6, h: int = 80, w: int = 96) -> None:
    """Sintel's two training zips in miniature, named as on the server, so get_sintel.py reads them from --cache."""
    import cv2

    gs = get_sintel()
    cache.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(cache / gs.IMAGES, "w") as zi, zipfile.ZipFile(cache / gs.EXTRAS, "w") as ze:
        for s, seq in enumerate(seqs):
            frames, cf = panning_clip(t, h, w, seed=s)
            for k in range(t):
                for p in ("final", "clean"):
                    zi.writestr(f"training/{p}/{seq}/frame_{k + 1:04d}.png",
                                cv2.imencode(".png", cv2.cvtColor(frames[k], cv2.COLOR_RGB2BGR))[1].tobytes())
                if k < t - 1:
                    tmp = cache / "tmp.flo"
                    gs.write_flo(tmp, cf.flows[k])
                    ze.writestr(f"training/flow/{seq}/frame_{k + 1:04d}.flo", tmp.read_bytes())
                    occ = (~cf.valid[k]).astype(np.uint8) * 255
                    ze.writestr(f"training/occlusions/{seq}/frame_{k + 1:04d}.png", cv2.imencode(".png", occ)[1].tobytes())
                    ze.writestr(f"training/invalid/{seq}/frame_{k + 1:04d}.png",
                                cv2.imencode(".png", np.zeros((h, w), np.uint8))[1].tobytes())
    (cache / "tmp.flo").unlink()
