"""Measurements: reconstruction quality (PSNR, SSIM), flicker, style and edge scores.

The flicker metric is the one calibrated in the world-diffusion-model experiment: flow-warped
error of the output relative to the source's own, each divided by its gradient
energy so that a sharper output is not counted as flicker. 1.0 means "as steady as
the input"; the gate is 1.3 (doubling contrast scores about 1.1, per-frame noise 1.6+).
Flow always comes from the source clip, never from the output.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .colour import rgb_to_lab
from .flow import source_flows, warp


def psnr(x: torch.Tensor, y: torch.Tensor) -> float:
    """Images in [0, 1]. +3 dB = half the mean squared error."""
    mse = F.mse_loss(x.clamp(0, 1), y.clamp(0, 1)).item()
    return 10 * np.log10(1.0 / max(mse, 1e-10))


def _gauss_window(size: int = 11, sigma: float = 1.5, channels: int = 3, device=None, dtype=None):
    """A normalised 2D Gaussian kernel, one copy per channel, for a depthwise convolution."""
    g = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(g**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()


def ssim(x: torch.Tensor, y: torch.Tensor, size: int = 11) -> torch.Tensor:
    """Mean SSIM (Wang et al., 2004) of (N, C, H, W) images in [0, 1]; differentiable."""
    c = x.shape[1]
    w = _gauss_window(size, 1.5, c, x.device, x.dtype)
    pad = size // 2
    mu_x = F.conv2d(F.pad(x, [pad] * 4, mode="reflect"), w, groups=c)
    mu_y = F.conv2d(F.pad(y, [pad] * 4, mode="reflect"), w, groups=c)
    sxx = F.conv2d(F.pad(x * x, [pad] * 4, mode="reflect"), w, groups=c) - mu_x**2
    syy = F.conv2d(F.pad(y * y, [pad] * 4, mode="reflect"), w, groups=c) - mu_y**2
    sxy = F.conv2d(F.pad(x * y, [pad] * 4, mode="reflect"), w, groups=c) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2))
    return s.mean()


def sliced_w2(a: np.ndarray, b: np.ndarray, n_dir: int = 64, n: int = 8192, seed: int = 0) -> float:
    """Sliced Wasserstein-2 distance between two point clouds (N, D): project, sort, compare."""
    rng = np.random.default_rng(seed)
    a = a[rng.choice(len(a), min(n, len(a)), replace=False)]
    b = b[rng.choice(len(b), min(n, len(b)), replace=False)]
    m = min(len(a), len(b))
    d = rng.normal(size=(a.shape[1], n_dir))
    d /= np.linalg.norm(d, axis=0, keepdims=True)
    pa = np.sort(a @ d, axis=0)
    pb = np.sort(b @ d, axis=0)
    qa = pa[np.linspace(0, len(pa) - 1, m).astype(int)]
    qb = pb[np.linspace(0, len(pb) - 1, m).astype(int)]
    return float(np.sqrt(((qa - qb) ** 2).mean()))


def lab_cloud(rgb: np.ndarray) -> np.ndarray:
    """RGB pixels (..., 3), uint8 or float in [0, 1] -> (N, 3) Lab points."""
    return rgb_to_lab(rgb.astype(np.float32) / 255 if rgb.dtype == np.uint8 else rgb).reshape(-1, 3)


def colour_closed(out: np.ndarray, src: np.ndarray, style: np.ndarray) -> float:
    """Share of the colour distance to the style that `out` closed, compared with `src` (all RGB):
    1 - SWD(out, style) / SWD(src, style), sliced Wasserstein on Lab pixels."""
    s = lab_cloud(style)
    return 1 - sliced_w2(lab_cloud(out), s) / max(sliced_w2(lab_cloud(src), s), 1e-6)


def edge_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation of Sobel edge magnitudes of two RGB uint8 images: 1 = same edges."""
    import cv2

    def mag(im):
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).ravel()

    ma, mb = mag(a), mag(b)
    return float(np.corrcoef(ma, mb)[0, 1]) if ma.std() > 0 and mb.std() > 0 else 0.0


def transfer_scores(out: np.ndarray, src: np.ndarray, style: np.ndarray) -> tuple[float, float, float]:
    """STWM's checks on a stylised clip, all RGB uint8 with src the same size as out:
    (flicker relative to src, edges kept as the mean edge_corr of every 4th frame, colour distance closed)."""
    edges = float(np.mean([edge_corr(a, b) for a, b in zip(out[::4], src[::4])]))
    return rel_warp(list(out), list(src)), edges, colour_closed(out, src, style)


# ---------------------------------------------------------------------------- flicker (OpenCV, flow.py)


def _warp_stats(frames, flows) -> tuple[float, float]:
    """Mean flow-warped error between neighbouring frames and mean gradient energy, on visible pixels."""
    errs, grads = [], []
    for t, (f_ab, m) in enumerate(flows):
        if not m.any():
            continue
        a = frames[t].astype(np.float32)
        back = warp(frames[t + 1].astype(np.float32), f_ab)
        errs.append(float(((a - back) ** 2).mean(-1)[m].mean()))
        gy, gx = np.gradient(a, axis=(0, 1))
        grads.append(float((gx**2 + gy**2).mean(-1)[m].mean()))
    if not errs:
        return 0.0, 0.0
    return float(np.mean(errs)), float(np.mean(grads))


def rel_warp(frames: list[np.ndarray], src: list[np.ndarray], flows=None) -> float:
    """Contrast-normalised flicker of `frames` relative to `src` (both RGB uint8, same size). 1.0 = as steady."""
    flows = flows if flows is not None else source_flows(src)
    e_out, g_out = _warp_stats(frames, flows)
    e_src, g_src = _warp_stats(src, flows)
    return (e_out / max(g_out, 1e-6)) / max(e_src / max(g_src, 1e-6), 1e-9)
