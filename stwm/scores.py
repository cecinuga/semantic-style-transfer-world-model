"""How far G's samples are from the truth: one distance, |a - b| between patches, read in two ways. Zero weights.

Both come from one identity. For independent X, X' from a distribution Q and Y, Y' from P,

    2 E|X - Y| - E|X - X'| - E|Y - Y'|  >= 0,   and = 0 only when Q = P          (Szekely and Rizzo, 2013)

    energy score      paired, the training loss: G draws k samples X_j for one input whose true answer x is known.
                      ES = mean_j |X_j - x| - 1/2 mean_{i != j} |X_i - X_j|. Strictly proper (Gneiting and Raftery,
                      2007): its expected value is lowest only when G samples p(detail | shape, world) itself.
    energy distance   unpaired, for validation only: G's detail for a world whose pictures never show this content,
                      against real detail of that world, both as sets of patches.

Why not L1, or the best of k samples. The minimiser of E|X - x| over one answer is the conditional median: quiet, the
same for every noise. Keeping the closest of k (IMLE) only delays that: the samples it does not pick get no gradient,
so nothing pays G for spreading them. In the energy score the second term pays exactly what spread costs in the first,
so the best G is neither quiet nor collapsed: its samples are as far from each other as from the truth.

Why not a critic. A critic is a learned distance that has to stay ahead of G without crushing it. This one is fixed:
the loss cannot win, saturate or forget, and its value means the same at step 100 and at step 50,000. The price is
sensitivity: |a - b| on patches sees the distribution of patches of the sizes given, nothing larger.

Patches. |a - b| is the Euclidean norm over a size x size patch of cells and all channels, divided by the root of the
number of values, so every size has the unit of one standardised channel. Size 1 judges single cells (channels
together), larger sizes judge how neighbouring cells go together.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

EPS = 1e-6  # added to squared norms: |a - b| has no gradient at 0, and samples do meet there (G at initialisation)


def patch_norm(e: torch.Tensor, size: int) -> torch.Tensor:
    """(B, C, h, w) -> (B, h - size + 1, w - size + 1): the root mean square of e over each size x size patch and all
    channels. O(B C h w) for any size: a patch's squared norm is a box sum of its cells' squared norms."""
    sq = e.square().mean(1, keepdim=True)
    if size > 1:
        sq = F.avg_pool2d(sq, size, stride=1)
    return (sq[:, 0] + EPS).sqrt()


def energy_score(samples: torch.Tensor, target: torch.Tensor, sizes: Sequence[int] = (1, 3)) -> torch.Tensor:
    """(k, B, C, h, w) samples of G and the true answer (B, C, h, w) -> (B,) energy scores, averaged over patch
    positions and sizes, with the unbiased estimate of E|X - X'| (pairs i != j only). k = 1 is the plain distance (the
    score of a G that always gives one answer). O(k^2 B C h w) time."""
    k = samples.shape[0]
    assert samples.shape[1:] == target.shape, f"samples {tuple(samples.shape)}, target {tuple(target.shape)}"
    out = target.new_zeros(target.shape[0])
    for size in sizes:
        skill = torch.stack([patch_norm(x - target, size).mean((1, 2)) for x in samples]).mean(0)
        if k > 1:
            pairs = [patch_norm(samples[i] - samples[j], size).mean((1, 2)) for i in range(k) for j in range(i)]
            skill = skill - 0.5 * torch.stack(pairs).mean(0)
        out = out + skill
    return out / len(sizes)


def cell_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(B, C, h, w), (B, C, h', w') -> (B, h, w, h', w'): the mean square difference between every cell of a and every
    cell of b, over the channels."""
    p, q = a.flatten(2).transpose(1, 2), b.flatten(2)
    # |p - q|^2 = |p|^2 + |q|^2 - 2 pq: one matrix product, no (cells, cells, C) intermediate
    sq = p.square().sum(2)[:, :, None] + q.square().sum(1)[:, None] - 2 * p @ q
    return (sq / a.shape[1]).view(len(a), *a.shape[-2:], *b.shape[-2:])


def _patch_distance(sq: torch.Tensor, size: int, same: bool) -> torch.Tensor:
    """Mean distance (B,) between the size x size patches of two maps, over pairs of different patches when they are one
    map (`same`), from their cell_distances: two patches' square distance is the mean of the square distances of their
    cells, position by position, so no patch is ever built."""
    h, w, h2, w2 = (n - size + 1 for n in sq.shape[1:])
    box = sum(sq[:, i:i + h, j:j + w, i:i + h2, j:j + w2] for i in range(size) for j in range(size)) / size ** 2
    d = (box.clamp_min(0) + EPS).sqrt().flatten(3).flatten(1, 2)
    if not same:
        return d.mean((1, 2))
    n = d.shape[1]
    off = 1 - torch.eye(n, device=d.device, dtype=d.dtype)
    return (d * off).sum((1, 2)) / (n * (n - 1))


def energy_distance(x: torch.Tensor, y: torch.Tensor, sizes: Sequence[int] = (1, 3)) -> torch.Tensor:
    """(B, C, h, w), (B, C, h', w') -> (B,): the energy distance between the patches of x[i] and the patches of y[i],
    averaged over sizes. 0 when both sets follow one distribution (the estimate is unbiased, so it may dip below), and
    its gradient does not depend on how the patches are arranged in y. For N and M cells: O(N M C) time once, plus
    O(N M size^2) per size, and O(N M) memory (256 and 256 for 16 x 16 cells)."""
    assert x.shape[:2] == y.shape[:2], f"x {tuple(x.shape)}, y {tuple(y.shape)}"
    xy, xx, yy = cell_distances(x, y), cell_distances(x, x), cell_distances(y, y)
    out = x.new_zeros(x.shape[0])
    for size in sizes:
        out = out + 2 * _patch_distance(xy, size, False) - _patch_distance(xx, size, True) \
            - _patch_distance(yy, size, True)
    return out / len(sizes)
