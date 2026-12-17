"""The colour finish: the Monge-Kantorovich linear (MKL) map between Lab colour distributions.

The same idea as the latent transport, in 3D: model the output clip's Lab colours and the
style image's Lab colours as Gaussians and apply the Gaussian Monge map between them, blended
with the input by beta (Pitie and Kokaram, 2007). One global map per clip, so it cannot add flicker.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _cvt(x: np.ndarray, code: str) -> np.ndarray:
    """An OpenCV colour conversion (cv2.<code>) on float32 pixels of any shape (..., 3)."""
    import cv2

    return cv2.cvtColor(x.reshape(-1, 1, 3).astype(np.float32), getattr(cv2, code)).reshape(x.shape)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """float RGB in [0, 1], (..., 3) -> Lab (L in [0, 100])."""
    return _cvt(rgb, "COLOR_RGB2LAB")


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Lab (..., 3) -> float RGB, clipped to [0, 1]."""
    return np.clip(_cvt(lab, "COLOR_LAB2RGB"), 0, 1)


def _sqrtm(S: np.ndarray, inv: bool = False) -> np.ndarray:
    """S^1/2 (or S^-1/2) of a symmetric PSD 3x3 matrix, eigenvalues floored for stability."""
    w, V = np.linalg.eigh(S)
    w = np.clip(w, 1e-10, None)
    return (V * (w ** (-0.5 if inv else 0.5))) @ V.T


@dataclass
class LabMap:
    """The colour finish as one affine map in Lab, the blend beta folded in: lab -> M lab + c."""

    M: np.ndarray  # (3, 3) float64
    c: np.ndarray  # (3,) float64

    def apply(self, rgb: np.ndarray) -> np.ndarray:
        """Float RGB in [0, 1], (..., 3) -> mapped float32 RGB, clipped to [0, 1]."""
        lab = rgb_to_lab(rgb).reshape(-1, 3).astype(np.float64)
        return lab_to_rgb((lab @ self.M.T + self.c).reshape(rgb.shape).astype(np.float32))


def fit_mkl(chunks, style: np.ndarray, beta: float = 1.0, eps: float = 1e-4) -> LabMap:
    """Fit the Monge-Kantorovich linear colour map from a clip to a style image, in Lab.

    chunks: the clip as an iterable of float RGB arrays in [0, 1], (..., 3), e.g. a few frames
    at a time: the Lab mean and covariance are accumulated in float64 (around the first
    chunk's mean, so the sums do not cancel), and only one chunk is converted at a time.
    style: (h, w, 3) float RGB. beta blends with the input: 0 = identity, 1 = the style's Lab
    mean and covariance exactly. T(x) = mu_y + A (x - mu_x) with A the Gaussian Monge map, and
    x + beta (T(x) - x) = M x + c.
    """
    n, s1, s2, shift = 0, np.zeros(3), np.zeros((3, 3)), None
    for chunk in chunks:
        x = rgb_to_lab(chunk).reshape(-1, 3).astype(np.float64)
        shift = x.mean(0) if shift is None else shift
        x -= shift
        n, s1, s2 = n + len(x), s1 + x.sum(0), s2 + x.T @ x
    if not n:
        raise ValueError("fit_mkl needs at least one pixel")
    d = s1 / n
    mu_x = shift + d
    Sx = (s2 - n * np.outer(d, d)) / max(1, n - 1) + eps * np.eye(3)
    ref = rgb_to_lab(style).reshape(-1, 3).astype(np.float64)
    mu_y, Sy = ref.mean(0), np.cov(ref, rowvar=False) + eps * np.eye(3)
    rx, rxi = _sqrtm(Sx), _sqrtm(Sx, inv=True)
    A = rxi @ _sqrtm(rx @ Sy @ rx) @ rxi
    return LabMap(M=(1 - beta) * np.eye(3) + beta * A, c=beta * (mu_y - A @ mu_x))


def mkl_colour(frames: np.ndarray, style: np.ndarray, beta: float = 1.0, eps: float = 1e-4,
               chunk: int = 8) -> np.ndarray:
    """Monge-Kantorovich linear colour transfer in Lab, one map fitted on the whole clip.

    frames: (T, H, W, 3) float RGB in [0, 1]; style: (h, w, 3). beta blends with the input
    (0 = unchanged, 1 = the style's Lab mean and covariance exactly). One global map per
    clip, so it cannot add flicker. Fitted and applied `chunk` frames at a time, so the
    working memory does not grow with the clip (whole-clip float64 Lab copies cost about
    40 MB per 480p frame).
    """
    if beta <= 0:
        return frames
    lab_map = fit_mkl((frames[i:i + chunk] for i in range(0, len(frames), chunk)), style, beta, eps)
    out = np.empty(frames.shape, np.float32)
    for i in range(0, len(frames), chunk):
        out[i:i + chunk] = lab_map.apply(frames[i:i + chunk])
    return out


def mkl_colour_uint8(frames: np.ndarray, style: np.ndarray, beta: float = 1.0, eps: float = 1e-4,
                     chunk: int = 8) -> np.ndarray:
    """mkl_colour for uint8 frames (T, H, W, 3) and style (h, w, 3), returning uint8 frames.

    The same result as converting the clip to float, calling mkl_colour and rounding back,
    but only `chunk` frames are ever in float at once.
    """
    if beta <= 0:
        return frames.copy()
    to_float = lambda a: a.astype(np.float32) / 255  # noqa: E731
    lab_map = fit_mkl((to_float(frames[i:i + chunk]) for i in range(0, len(frames), chunk)), to_float(style),
                      beta, eps)
    out = np.empty_like(frames)
    for i in range(0, len(frames), chunk):
        out[i:i + chunk] = (lab_map.apply(to_float(frames[i:i + chunk])) * 255 + 0.5).astype(np.uint8)
    return out
