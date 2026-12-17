"""Soft memberships: how much each latent cell belongs to each entity.

Hard labels from a cut change in 8-pixel steps when a cell switches entity, and a per-entity map
blended with hard weights jumps with them. Two zero-weight steps soften that without blurring
across real edges:

* Random walk (on the latent grid). w_k(x) is the probability that a lazy random walk of t steps
  from cell x ends inside entity k. Each step crosses an edge with probability falling with how
  different the two cells are (or how badly one predicts the other), so near a strong boundary the
  walk rarely crosses and the blend stays sharp; it widens only where the boundary is weak. Walk
  length works as a scale (Markov stability, Delvenne et al. 2010).
* Temporal average (on the latent grid). The previous frame's memberships, carried along the
  optical flow, are blended in, so a cell that wavers between two entities does not flip each frame.
  It uses only earlier input frames, never earlier outputs.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .tree import grid_edges


def edge_weights(dist: np.ndarray) -> np.ndarray:
    """Edge distances (E,) -> walk weights exp(-d / median d): scale-free, 1/e at the median edge."""
    med = float(np.median(dist)) if len(dist) else 1.0
    return np.exp(-dist / (med if med > 0 else 1.0))


def feature_distances(z: np.ndarray) -> np.ndarray:
    """Latent cells (C, h, w) -> squared distance across every grid edge, in grid_edges order (right, then down)."""
    c, h, w = z.shape
    right = ((z[:, :, 1:] - z[:, :, :-1]) ** 2).sum(0).ravel()
    down = ((z[:, 1:, :] - z[:, :-1, :]) ** 2).sum(0).ravel()
    return np.concatenate([right, down])


def walk(labels: np.ndarray, k: int, dist: np.ndarray, steps: int) -> np.ndarray:
    """Hard labels (h, w) in 0..k-1 -> memberships (k, h, w) after `steps` steps of a lazy random walk whose edge
    weights fall with `dist` (one value per grid edge, grid_edges order). steps = 0 gives the hard labels."""
    h, w = labels.shape
    onehot = np.zeros((h * w, k), np.float64)
    onehot[np.arange(h * w), labels.ravel()] = 1.0
    if steps > 0 and h * w > 1:
        e = grid_edges(h, w)
        wt = edge_weights(dist)
        W = sparse.coo_matrix((np.r_[wt, wt], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(h * w,) * 2)
        W = W.tocsr()
        deg = np.asarray(W.sum(1)).ravel()
        P = sparse.diags(0.5 / np.maximum(deg, 1e-12)) @ W          # half the time step to a neighbour,
        for _ in range(steps):                                       # half the time stay (a lazy walk)
            onehot = 0.5 * onehot + P @ onehot
    return onehot.T.reshape(k, h, w).astype(np.float32)


def carry(prev: np.ndarray, back: np.ndarray) -> np.ndarray:
    """Memberships of the previous frame (k, h, w) moved onto this frame: sampled where this frame's cells come
    from, back[y, x] = (dy, dx) in cells (bilinear, edges replicated)."""
    import cv2

    k, h, w = prev.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx, my = xx + back[..., 1], yy + back[..., 0]
    out = np.stack([cv2.remap(np.ascontiguousarray(p), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    for p in prev])
    return out


def smooth_in_time(cur: np.ndarray, prev: np.ndarray | None, back: np.ndarray | None, weight: float) -> np.ndarray:
    """(1 - weight) * cur + weight * prev carried along the flow, renormalised; no prev (first frame): cur."""
    if prev is None or weight <= 0:
        return cur
    out = (1 - weight) * cur + weight * carry(prev, back)
    return out / np.maximum(out.sum(0, keepdims=True), 1e-12)
