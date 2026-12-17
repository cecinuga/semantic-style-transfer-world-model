"""Synthetic inputs with known answers, for the tests.

Nothing here downloads anything: textures are random, and clips pan by a known amount, so their
exact flow is known.
"""

from __future__ import annotations

import numpy as np

from .flow import ClipFlow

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
