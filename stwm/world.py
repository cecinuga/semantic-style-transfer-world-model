"""The zero-weight parts of semantic STWM v1.1: world code, shift, per-entity low-pass, projection, shape slack.

Every function works on standardised latents (B, C, h, w) and on entities given as soft masks
(B, K, h, w) that sum to 1 over K at every cell (an unused entity is all zeros).

    world code      w = [mean, log std] of each latent channel: 2C numbers, orderless, no layout
    shift           z~ = std_w (z - mean_z) / std_z + mean_w   (AdaIN, the diagonal case of Gaussian OT)
    low-pass        L z = sum_k m_k (g_k * (m_k z)) / (g_k * m_k)  (normalised convolution in each entity)
    projection      z' = s + g - L g  on fixed cells; z' = s + g in the slack band around outlines, where G may
                    change every scale, the outline included

Why the shift comes first: L keeps every entity's local mean (it is a weighted local average), and
I - L has zero response at frequency 0, so the generator cannot change an entity's mean at all.
Means are half of the world code. Moving them first, in closed form, leaves the generator the part
it can do: the structure finer than the cutoff.

Why normalised convolution: a plain blur mixes the background into the object near its outline
and the outline melts; dividing by the blurred mask averages only over cells of the same entity,
so the outline stays where the mask puts it (probe 2 in the design doc: silhouette IoU 0.93 to 0.98).

What "exact" means: away from the slack band, z' - s = (I - L) g has no component at frequency 0
and a response 1 - exp(-sigma^2 w^2 / 2) below the cutoff: scales well above sigma come only from
the source. Near the cutoff the generator can still move the kept band by up to a quarter of
what it writes there (L - L^2 peaks at 1/4).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------------------------- world code


def world_code(z: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-4) -> torch.Tensor:
    """(B, C, h, w) latents -> (B, 2C) codes [mean, log std] per channel over every cell, or weighted by
    `weight` (B, 1, h, w) (e.g. one entity's mask)."""
    if weight is None:
        mean = z.mean((2, 3))
        var = z.var((2, 3), unbiased=False)
    else:
        wsum = weight.sum((2, 3)).clamp_min(eps)
        mean = (z * weight).sum((2, 3)) / wsum
        var = ((z - mean[..., None, None]) ** 2 * weight).sum((2, 3)) / wsum
    return torch.cat([mean, 0.5 * torch.log(var + eps)], 1)


def crop_code(z: torch.Tensor, crop: int) -> torch.Tensor:
    """(N, C, h, w) latents -> (1, 2C): the average world code of crop x crop cells, over crops tiled at half a
    crop's stride across all N maps (or the whole map, where a map is smaller than a crop).

    Training computes every world code on one crop (data.crop px, e.g. 16 x 16 cells), so this is the code a typical
    crop of these latents has. A code over a whole image or clip would not be: by the law of total variance its
    spread also holds the variance between regions (Var = E[Var within a crop] + Var[crop mean]), so its log std
    sits above any crop's, outside what G saw in training."""
    codes = []
    step = max(1, crop // 2)
    for x in z:
        h, w = x.shape[-2:]
        ch, cw = min(crop, h), min(crop, w)
        ys = list(range(0, h - ch + 1, step)) or [0]
        xs = list(range(0, w - cw + 1, step)) or [0]
        tiles = torch.stack([x[:, y:y + ch, xx:xx + cw] for y in ys for xx in xs])
        codes.append(world_code(tiles))
    return torch.cat(codes).mean(0, keepdim=True)


def split_code(code: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 2C) -> mean (B, C), std (B, C)."""
    c = code.shape[1] // 2
    return code[:, :c], code[:, c:].exp()


def shift(z: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Move every channel of z from the statistics of code `src` to those of code `dst` (AdaIN)."""
    ms, ss = split_code(src)
    md, sd = split_code(dst)
    return (z - ms[..., None, None]) / ss[..., None, None] * sd[..., None, None] + md[..., None, None]


# ---------------------------------------------------------------------------------------------- low-pass


def _gauss_bank(sigmas: torch.Tensor, radius: int) -> torch.Tensor:
    """(N,) sigmas in cells -> (N, 2 radius + 1) normalised 1-D Gaussians (sigma <= 0: a delta)."""
    x = torch.arange(-radius, radius + 1, device=sigmas.device, dtype=torch.float32)
    s = sigmas.float().clamp_min(1e-3)[:, None]
    k = torch.exp(-0.5 * (x[None] / s) ** 2)
    k = torch.where(sigmas[:, None] > 0, k, (x[None] == 0).float())
    return k / k.sum(1, keepdim=True)


def blur_radius(sigmas: torch.Tensor, h: int, w: int) -> int:
    """Taps on each side of the kernel: 3 sigma of the largest sigma, at most the size of the map."""
    return int(min(math.ceil(3 * float(sigmas.max())), max(h, w)))


def gauss_matrices(sigmas: torch.Tensor, n: int, radius: int) -> torch.Tensor:
    """(N,) sigmas -> (N, n, n): row i holds the 1-D kernel centred on cell i, taps outside [0, n) dropped. A @ x
    blurs the columns of x with zero padding, exactly as a convolution would, without a padded copy."""
    k = _gauss_bank(sigmas, radius)
    i = torch.arange(n, device=sigmas.device)
    tap = i[None, :] - i[:, None] + radius
    inside = (tap >= 0) & (tap <= 2 * radius)
    return torch.where(inside, k[:, tap.clamp(0, 2 * radius)], k.new_zeros(()))


def blur(x: torch.Tensor, sigmas: torch.Tensor, radius: int | None = None) -> torch.Tensor:
    """Separable Gaussian blur with zero padding, a different sigma for each map: x (N, M, h, w), sigmas (N,)
    (one sigma for all M channels of item n). Zero padding is what normalised convolution needs: outside the
    frame there is no entity, so a cell near the edge averages only over cells inside it.

    Written as two small matrix products, A_h x A_w^T, instead of a depthwise convolution: on 16 x 16 training
    crops that is about 4 times faster (one batched GEMM instead of thousands of tiny convolutions), and the
    same result to float32 rounding."""
    _, _, h, w = x.shape
    radius = blur_radius(sigmas, h, w) if radius is None else radius
    if radius == 0:
        return x
    ah, aw = gauss_matrices(sigmas, h, radius), gauss_matrices(sigmas, w, radius)
    return ah[:, None] @ x @ aw[:, None].transpose(-1, -2)


def lowpass(z: torch.Tensor, masks: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    """Per-entity normalised convolution: sum_k m_k (g_k * (m_k z)) / (g_k * m_k).

    z (B, C, h, w); masks (B, K, h, w); sigmas (B, K) in cells. Each entity is blurred only with
    itself, so no other entity leaks in and the entity's local means are kept. Each ratio is a weighted average
    of z, so it stays bounded even where the blurred mask is tiny; where it is 0 the numerator is 0 too.
    One entity at a time: working memory is one copy of z, whatever the number of entities.
    """
    radius = blur_radius(sigmas, *z.shape[-2:])  # one radius for all entities, as one batched blur would use
    out = torch.zeros_like(z)
    for e in range(masks.shape[1]):
        m = masks[:, e:e + 1]
        both = blur(torch.cat([m * z, m], 1), sigmas[:, e], radius)
        out = out + m * (both[:, :-1] / both[:, -1:].clamp_min(1e-12))
    return out


# ---------------------------------------------------------------------------------------------- outlines


def outline(masks: torch.Tensor) -> torch.Tensor:
    """(B, 1, h, w) how much each cell sits on an outline between entities, in [0, 1]: half the summed absolute
    difference of the masks to the 4 neighbours, largest neighbour taken. Hard masks give 1 on both sides of an
    outline and 0 elsewhere; soft masks give a soft ridge. A continuous function of the masks, with no argmax,
    so memberships that move a little between frames move the outline map a little (no flicker)."""
    m = F.pad(masks, (1, 1, 1, 1), mode="replicate")
    c = m[..., 1:-1, 1:-1]
    diffs = [(c - m[..., 1:-1, :-2]), (c - m[..., 1:-1, 2:]), (c - m[..., :-2, 1:-1]), (c - m[..., 2:, 1:-1])]
    return torch.stack([0.5 * d.abs().sum(1, keepdim=True) for d in diffs]).amax(0).clamp(0, 1)


def fixed_map(masks: torch.Tensor, slack: torch.Tensor | int) -> torch.Tensor:
    """(B, 1, h, w): 1 where the shape is kept exactly, 0 in a band of `slack` cells (per item, (B,) or one int)
    around every outline, where the generator may move the outline (soft at soft outlines). slack 0: all ones."""
    b = masks.shape[0]
    slack = torch.as_tensor(slack, device=masks.device).reshape(-1).expand(b).long()
    if int(slack.max()) <= 0:
        return torch.ones_like(masks[:, :1])
    edge = outline(masks)
    band = torch.zeros_like(edge)
    for r in torch.unique(slack).tolist():
        if r <= 0:
            continue
        sel = slack == r
        band[sel] = F.max_pool2d(edge[sel], 2 * r + 1, stride=1, padding=r)  # a max is continuous: no threshold
    return 1 - band


def cutoff_map(masks: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    """(B, 1, h, w) log cutoff at each cell (mask-weighted), one of the generator's inputs."""
    return (masks * torch.log(sigmas.clamp_min(1e-3))[..., None, None]).sum(1, keepdim=True)


def guide(masks: torch.Tensor, sigmas: torch.Tensor, fixed: torch.Tensor) -> torch.Tensor:
    """The generator's extra input maps (B, 3, h, w): log cutoff, entity outlines, where the shape is fixed."""
    return torch.cat([cutoff_map(masks, sigmas), outline(masks), fixed], 1)


GUIDE_CHANNELS = 3


# ---------------------------------------------------------------------------------------------- projection


def project(s: torch.Tensor, g: torch.Tensor, masks: torch.Tensor, sigmas: torch.Tensor,
            fixed: torch.Tensor) -> torch.Tensor:
    """The generator's output g (B, C, h, w) -> the final latent z' = s + g - fixed * L g. On fixed cells only g's
    detail finer than each entity's cutoff is added to the kept bands s; in the slack band (fixed = 0) all of g is
    added, so G may move the outline there. g = 0 (the generator at initialisation) gives z' = s everywhere."""
    return s + g - fixed * lowpass(g, masks, sigmas)


# ---------------------------------------------------------------------------------------------- training entities


def random_entities(b: int, k_max: int, h: int, w: int, smooth: float, temperature: float,
                    cutoff: tuple[float, float], gen: torch.Generator | None = None,
                    device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Random soft partitions for training: (masks (b, k_max, h, w), sigmas (b, k_max)).

    Each item gets 1 to k_max entities: smooth random fields (Gaussian blur of white noise, `smooth`
    cells), standardised, then a softmax at `temperature` (small = nearly hard edges). Unused
    entities are all zeros. Each entity draws its cutoff log-uniformly in [cutoff[0], cutoff[1]] cells.
    No objects and no labels: the generator must learn the projection for any shape.
    """
    noise = torch.randn(b, k_max, h, w, generator=gen).to(device)
    if smooth > 0:
        noise = blur(noise.reshape(b * k_max, 1, h, w), torch.full((b * k_max,), float(smooth), device=device))
        noise = noise.reshape(b, k_max, h, w)
    noise = (noise - noise.mean((2, 3), keepdim=True)) / noise.std((2, 3), keepdim=True).clamp_min(1e-6)
    k = torch.randint(1, k_max + 1, (b,), generator=gen).to(device)
    used = torch.arange(k_max, device=device)[None] < k[:, None]
    logits = torch.where(used[..., None, None], noise / max(temperature, 1e-3), torch.full_like(noise, -1e9))
    masks = logits.softmax(1)
    lo, hi = math.log(cutoff[0]), math.log(cutoff[1])
    sigmas = torch.exp(lo + (hi - lo) * torch.rand(b, k_max, generator=gen)).to(device)
    return masks, sigmas


# ---------------------------------------------------------------------------------------------- motion


def warp(x: torch.Tensor, back: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
    """Sample x (B, M, h, w) where each cell of the next frame comes from: back (B, 2, h, w) = (dy, dx) in cells
    from the next frame to this one (edges replicated). mode "nearest" moves values without mixing them."""
    b, _, h, w = x.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype),
                            torch.arange(w, device=x.device, dtype=x.dtype), indexing="ij")
    y = (yy[None] + back[:, 0]) / max(h - 1, 1) * 2 - 1
    xg = (xx[None] + back[:, 1]) / max(w - 1, 1) * 2 - 1
    grid = torch.stack([xg, y], -1)
    return F.grid_sample(x, grid, mode=mode, padding_mode="border", align_corners=True)


def carry(noise: torch.Tensor, back: torch.Tensor) -> torch.Tensor:
    """G's noise map for the next frame: each cell takes the noise of the cell it came from (nearest, so the noise
    keeps unit variance; a bilinear warp would average neighbours and shrink it). An object therefore meets the
    same noise on every frame and G takes the same decision for it: decide once, then carry along the motion."""
    return warp(noise, back, mode="nearest")
