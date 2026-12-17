"""Optical flow for the time scores and for linking entities across frames: DIS flow, warping, visibility.

Every function takes RGB uint8 frames (H, W, 3) and flows (H, W, 2) in pixels, where flow[y, x]
says where pixel (x, y) of the first frame lands in the second. DIS (Kroeger et al., ECCV 2016)
is OpenCV's fast classical flow: no weights, a few milliseconds per 480p pair.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_DIS = None


def dis_flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """DIS optical flow from RGB frame a to b, (H, W, 2) in pixels."""
    import cv2

    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    return _DIS.calc(ga, gb, None)


def warp(img: np.ndarray, fl: np.ndarray, nearest: bool = False) -> np.ndarray:
    """Sample img where the flow points: out[y, x] = img[y + fl_y, x + fl_x] (bilinear or nearest, edges replicated)."""
    import cv2

    h, w = fl.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def inside(x: np.ndarray, y: np.ndarray, w: int, h: int) -> np.ndarray:
    """Which landing points (x, y) fall inside a w x h frame."""
    return (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)


def visible(f_ab: np.ndarray, f_ba: np.ndarray) -> np.ndarray:
    """Pixels where forward and backward flow agree and the flow lands inside the frame (not occluded)."""
    back = warp(f_ba, f_ab)
    lhs = ((f_ab + back) ** 2).sum(-1)
    rhs = 0.01 * ((f_ab**2).sum(-1) + (back**2).sum(-1)) + 0.5
    h, w = f_ab.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return (lhs < rhs) & inside(gx + f_ab[..., 0], gy + f_ab[..., 1], w, h)


def source_flows(src: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
    """(forward flow t -> t+1, visibility mask) for each neighbouring pair of RGB uint8 source frames."""
    out = []
    for t in range(len(src) - 1):
        f_ab, f_ba = dis_flow(src[t], src[t + 1]), dis_flow(src[t + 1], src[t])
        out.append((f_ab, visible(f_ab, f_ba)))
    return out


@dataclass
class ClipFlow:
    """Flow between neighbouring frames of a source clip: flows[t] moves frame t to t + 1 (pixels, (H, W, 2)),
    valid[t] marks the pixels of frame t that stay visible in t + 1 with a trustworthy flow."""
    flows: list[np.ndarray]
    valid: list[np.ndarray]
    source: str
    _chains: dict = field(default_factory=dict, repr=False)

    def chain(self, gap: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """For each t, the flow from frame t to t + gap and its visible pixels, by chaining one-frame flows.

        Step j samples flow j at where step j - 1 landed (bilinear) and adds it; a pixel drops out as
        soon as it lands on an occluded or invalid pixel (nearest) or leaves the frame. Cached per gap.
        """
        if gap not in self._chains:
            out = []
            h, w = self.flows[0].shape[:2]
            gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            for t in range(len(self.flows) - gap + 1):
                fl, ok = self.flows[t].astype(np.float32), self.valid[t].copy()
                for j in range(1, gap):
                    nxt = self.flows[t + j].astype(np.float32)
                    x, y = gx + fl[..., 0], gy + fl[..., 1]
                    ok &= inside(x, y, w, h)
                    ok &= warp(self.valid[t + j].astype(np.float32), fl, nearest=True) > 0.5
                    fl = fl + warp(nxt, fl)
                ok &= inside(gx + fl[..., 0], gy + fl[..., 1], w, h)
                out.append((fl, ok))
            self._chains[gap] = out
        return self._chains[gap]


def dis_clip_flow(src: np.ndarray) -> ClipFlow:
    """DIS flow of an RGB uint8 clip with the forward-backward visibility check (the flicker metric's flow)."""
    pairs = source_flows(list(src))
    return ClipFlow([f for f, _ in pairs], [m for _, m in pairs], "DIS")
