"""Inference for semantic STWM v1.2: a clip and one or more reference images in, the clip moved into the
reference's world out, object by object.

    1  encode every frame with the frozen encoder. World codes are measured the way training measures them, on
       crops of data.crop px: the reference's is the average crop code over the references encoded at every
       training scale, the clip's the average over all its frames (one per clip, so the transport cannot
       flicker). A code over a whole image would sit outside what G saw (world.mean_code). The reference's crops
       also give the world texture that fills what the shape does not decide
    2  entities: Ward trees over windows of frames joined along the optical flow, cut, linked across windows,
       softened by a random walk and averaged along the flow (stwm_utils.tree and stwm_utils.memberships). The
       background is one of them: the entity that holds most of the frame border
    3  one cutoff per entity: cutoff_fraction x its thickness (twice its largest inner distance, median over the
       clip), clamped to the range G was trained on (or [cutoff_min, cutoff_max] when set); the background has
       background_fraction
    4  per frame: Gaussian transport of the clip's statistics to the world's (one matrix per clip), per-entity
       low-pass, G, its share of the world texture, projection, blend by strength. The texture is drawn once for the
       first frame (seed) and carried along the optical flow, so each object wears the same texture on every frame
    5  decode frame by frame with the causal decoder; optional MKL colour finish toward the reference

Every decision that is hard (the tree cuts, which entity is the background, each entity's cutoff, the texture) is
taken once per window or once per clip, never per frame, and what changes per frame (memberships) is soft.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
import warnings
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TypeVar

import numpy as np
import torch

from stwm_utils.colour import mkl_colour_uint8
from stwm_utils.data import resize_short, crop_to_multiple, to_tensor, to_uint8
from stwm_utils.decoder import CausalDecoder
from stwm_utils.encoders import Encoder, LatentStats, build_encoder
from stwm_utils.flow import dis_flow
from stwm_utils.memberships import feature_distances, smooth_in_time, walk
from stwm_utils.tree import block_flow, border_cells, build_tree, cut, link, pad_border, window_edges, windows

from .config import EntityCfg, StylizeCfg
from .generator import Generator
from .world import (carry, crop_correlation, crop_tiles, fill, fixed_map, guide, lowpass, mean_code, transport,
                    world_texture)

CHUNK = 8  # frames per encoder and generator batch
R = TypeVar("R")  # what in_order's function returns


@dataclass
class SemanticResult:
    frames: np.ndarray          # (T, H, W, 3) uint8: the output
    source: np.ndarray          # (T, H, W, 3) uint8: the input as processed (resized, cut to a multiple of 8)
    memberships: np.ndarray     # (T, K, h, w) float32: how much each latent cell belongs to each entity
    cutoffs: np.ndarray         # (K,) cells: each entity's cutoff
    background: int             # which entity is the background
    settings: dict
    timing: dict


@dataclass
class Prepared:
    source: np.ndarray          # (T, H, W, 3) uint8: the input as processed
    z: torch.Tensor             # (T, C, h, w) float32: standardised latents
    w_src: torch.Tensor         # (1, 2C): the clip's world code
    w_dst: torch.Tensor         # (1, 2C): the reference's world code
    r_src: torch.Tensor         # (C, C): how the clip's channels go together (world.crop_correlation)
    r_dst: torch.Tensor         # (C, C): the same for the reference
    refs: list[torch.Tensor]    # the reference's crops, one stack (n, C, c, c') per image and scale: its texture
    back: np.ndarray            # (T, 2, h, w) float32: where each cell of frame t was in frame t - 1, in cells
                                # (dy, dx); zeros for the first frame
    labels: np.ndarray          # (T, h, w) int64: hard entity labels, ids stable along the clip
    memberships: np.ndarray     # (T, K, h, w) float32: soft entity memberships
    style: np.ndarray           # the first reference image (for the colour finish)
    timing: dict


def standardise(Z: torch.Tensor) -> np.ndarray:
    """Latents (t, C, h, w) -> cells (t h w, C), each channel standardised over the window (frame-major order)."""
    X = Z.permute(0, 2, 3, 1).reshape(-1, Z.shape[1]).double()
    return ((X - X.mean(0)) / (X.std(0) + 1e-6)).numpy()


def window_labels(X: np.ndarray, shape: tuple[int, int, int], disp: list[np.ndarray], border: int, entities: int,
                  min_cells: int, max_entities: int) -> np.ndarray:
    """One window's hard labels (t, h + 2 border, w + 2 border), ids local to the window.

    X: (t h w, C) float64 standardised cells of the window's inner grid, shape = (t, h, w); disp: the t - 1 cell
    displacements (h, w, 2) from each frame to the next. Its Ward tree, cut by entities / min_cells /
    max_entities (StylizeCfg), the border ring given its inner neighbours' labels. Module level and torch-free
    so that a worker process can run it."""
    t, h, w = shape
    tree = build_tree(X, window_edges(t, h, w, disp or None))
    return pad_border(cut(tree, entities, min_cells, k_max=max_entities).reshape(t, h, w), border)


def worker_count(setting: int, jobs: int) -> int:
    """Processes for `jobs` independent jobs: the setting (0 = one per CPU core), never more than the jobs."""
    return max(1, min(setting if setting > 0 else os.cpu_count() or 1, jobs))


def in_order(fn: Callable[..., R], jobs: Iterable[tuple], workers: int) -> Iterator[R]:
    """fn(*job) for each job, yielded in the jobs' order. workers > 1: in that many worker processes, with at most
    `workers` jobs handed out at a time, so only their arguments are held at once (jobs is read lazily).

    The workers are not forked from this process: a child forked from a process whose PyTorch or OpenMP thread
    pools have run can hang (a forked run of the entity trees did, at 176 px). They are forked from a fork
    server, a clean process that imports the main module once and shares those pages with every worker; where
    there is none (Windows), each worker starts afresh and imports everything itself."""
    if workers <= 1:
        yield from (fn(*job) for job in jobs)
        return
    method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
    with ProcessPoolExecutor(workers, mp_context=mp.get_context(method)) as pool:
        pending: deque[Future[R]] = deque()
        for job in jobs:
            pending.append(pool.submit(fn, *job))
            if len(pending) == workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def thickness(labels: np.ndarray, k: int) -> np.ndarray:
    """Hard labels (T, h, w) -> (k,) each entity's thickness in cells: twice its largest distance to another
    entity or to the frame edge, per frame, median over the frames where it appears (0 if it never does)."""
    import cv2

    T = labels.shape[0]
    per = np.zeros((T, k), np.float32)
    for t in range(T):
        for e in np.unique(labels[t]):
            m = np.pad((labels[t] == e).astype(np.uint8), 1)  # the frame edge counts as an outline
            per[t, e] = 2 * cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE).max()
    out = np.zeros(k, np.float32)
    for e in range(k):
        seen = per[:, e][per[:, e] > 0]
        out[e] = np.median(seen) if len(seen) else 0.0
    return out


def background_entity(labels: np.ndarray, k: int) -> int:
    """The entity holding the most cells of the frame's outer ring, over the whole clip (labels (T, h, w))."""
    ring = np.concatenate([labels[:, 0].ravel(), labels[:, -1].ravel(), labels[:, :, 0].ravel(),
                           labels[:, :, -1].ravel()])
    return int(np.bincount(ring, minlength=k).argmax())


TRAINED_CUTOFFS = (EntityCfg.cutoff_min, EntityCfg.cutoff_max)


def cutoff_bounds(s: StylizeCfg, trained: tuple[float, float] = TRAINED_CUTOFFS) -> tuple[float, float]:
    """The bounds of every entity's cutoff: the settings, where set (above 0), else the range G was trained on."""
    return (s.cutoff_min if s.cutoff_min > 0 else trained[0], s.cutoff_max if s.cutoff_max > 0 else trained[1])


def cutoffs(labels: np.ndarray, k: int, s: StylizeCfg,
            trained: tuple[float, float] = TRAINED_CUTOFFS) -> tuple[np.ndarray, int]:
    """(k,) cutoff of each entity in cells, and the background entity."""
    bg = background_entity(labels, k)
    frac = np.full(k, s.cutoff_fraction, np.float32)
    frac[bg] = s.background_fraction if s.background_fraction >= 0 else s.cutoff_fraction
    lo, hi = cutoff_bounds(s, trained)
    return np.clip(frac * thickness(labels, k), lo, hi).astype(np.float32), bg


def clip_noise(G: Generator, back: np.ndarray, seed: int, refs: list[torch.Tensor] | None = None) -> torch.Tensor:
    """What is random in a clip, (T, channels, h, w): the world texture of the reference's crops `refs` (stacks
    (n, C, c, c'), all of one crop size), or the noise input of a version 1.1 G. Drawn once for the first frame from
    `seed`, then carried from each frame to the next along the flow (world.carry), never drawn again."""
    T, _, h, w = back.shape
    gen = torch.Generator().manual_seed(seed)
    if G.texture:
        first = world_texture(torch.cat(refs)[None], h, w, 1, gen)[0, 0]
    else:
        first = G.noise(1, h, w, gen)[0]
    out = torch.empty(T, *first.shape)
    out[0] = first
    for t in range(1, T):
        out[t] = carry(out[t - 1:t], torch.from_numpy(back[t:t + 1]))[0]
    return out


class SemanticSTWM:
    """The frozen encoder E, latent statistics, decoder D and generator G (the moving average saved by training),
    with inference settings. Use load() for a checkpoint written by `train.py semantic`."""

    def __init__(self, E: Encoder, stats: LatentStats, D: CausalDecoder, G: Generator, settings: StylizeCfg,
                 scales: list[int], crop: int = 128, cutoff_range: tuple[float, float] = TRAINED_CUTOFFS,
                 device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.E, self.stats = E.to(self.device).eval(), stats.to(self.device)
        # G channels-last, as in training: its convolutions run about 1.3x faster in that layout (D switches
        # its input itself, and the encoder's layout gains nothing measurable)
        self.D, self.G = D.to(self.device).eval(), G.to(self.device, memory_format=torch.channels_last).eval()
        for m in (self.E, self.D, self.G):
            for p in m.parameters():
                p.requires_grad_(False)
        self.settings, self.scales = settings, list(scales)
        self.stride = E.info.stride
        self.crop = crop // self.stride                        # cells: the crop world codes were measured on
        self.cutoff_range = (float(cutoff_range[0]), float(cutoff_range[1]))

    @classmethod
    def load(cls, path: str | Path, settings: StylizeCfg | None = None,
             device: str | torch.device = "cpu") -> SemanticSTWM:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("kind") != "semantic":
            raise ValueError(f"{path} is not a semantic checkpoint: `train.py semantic` writes checkpoints/semantic.pt")
        E = build_encoder(**ck["encoder_spec"])
        stats = LatentStats.from_state(E.info.channels, ck["stats"])
        D = CausalDecoder(E.info.channels, **ck["decoder_args"])
        D.load_state_dict(ck["decoder"])
        # a v1.1 checkpoint has a noise input and no texture; v1.0 has neither, and was trained on cutoffs up to 6 cells
        G = Generator(E.info.channels, ck["code_dim"], **{"noise_channels": 0, "texture": False,
                                                          **ck["generator_args"]})
        G.load_state_dict(ck["generator"])
        return cls(E, stats, D, G, settings or StylizeCfg(), ck["scales"], ck.get("crop", 128),
                   tuple(ck.get("cutoff_range", (0.5, 6.0))), device)

    def with_options(self, **options) -> StylizeCfg:
        """The model's settings with some fields replaced (StylizeCfg names); None leaves a field as it is."""
        return replace(self.settings, **{k: v for k, v in options.items() if v is not None})

    def frame_size(self, s: StylizeCfg) -> int:
        """Short side (px) frames are processed at: the setting, or the largest scale G was trained at."""
        return s.frame_size if s.frame_size > 0 else max(self.scales)

    # ------------------------------------------------------------------------------------------ encoding

    @torch.no_grad()
    def encode(self, frames: np.ndarray) -> torch.Tensor:
        """RGB uint8 (T, H, W, 3), H and W multiples of 8 -> standardised latents (T, C, H/8, W/8), float32, CPU."""
        out = [self.stats.norm(self.E(to_tensor(frames[i:i + CHUNK]).to(self.device))).float().cpu()
               for i in range(0, len(frames), CHUNK)]
        return torch.cat(out)

    def world_crops(self, styles: list[np.ndarray]) -> list[torch.Tensor]:
        """What the reference images (RGB uint8) say about their world: each encoded at every training scale and cut
        into crops of data.crop px (tiled at half a crop), one stack (n, C, c, c') per image and scale."""
        return [crop_tiles(self.encode(crop_to_multiple(resize_short(st, size)[None], self.stride))[0], self.crop)
                for st in styles for size in self.scales]

    def world(self, styles: list[np.ndarray]) -> torch.Tensor:
        """World code (1, 2C) of one or more reference images, measured as training measures it: the average code of
        their crops (world_crops)."""
        return mean_code(self.world_crops(styles))

    def back_flows(self, frames: np.ndarray) -> np.ndarray:
        """(T, 2, h, w) float32: for each frame, where each latent cell was in the previous frame (dy, dx) in cells,
        from the optical flow; zeros for the first frame."""
        T, H, W = frames.shape[:3]
        out = np.zeros((T, 2, H // self.stride, W // self.stride), np.float32)
        for t in range(1, T):
            out[t] = block_flow(dis_flow(frames[t], frames[t - 1]), self.stride).transpose(2, 0, 1)
        return out

    # ------------------------------------------------------------------------------------------ entities

    def labels(self, z: torch.Tensor, frames: np.ndarray, s: StylizeCfg) -> np.ndarray:
        """Hard entity labels (T, h, w), the same ids along the whole clip: a space-time Ward tree per window of
        s.window frames (cells joined along the flow), cut, and linked to the previous window on shared frames.
        The windows' trees are independent, so s.workers processes build them at once; the linking stays in
        order, which makes the labels the same for any number of workers."""
        T, _, h, w = z.shape
        b = border_cells(h, w, s.border)
        inner = (slice(b, h - b), slice(b, w - b))
        fwd = [block_flow(dis_flow(frames[t], frames[t + 1]), self.stride)[inner] for t in range(T - 1)]
        wins = windows(T, s.window, s.overlap)
        jobs = ((standardise(z[ws:we, :, inner[0], inner[1]]), (we - ws, h - 2 * b, w - 2 * b), fwd[ws:we - 1], b,
                 s.entities, s.min_cells, s.max_entities) for ws, we in wins)
        labels = np.zeros((T, h, w), np.int64)
        prev, next_id = None, 0
        for wi, ((ws, _), local) in enumerate(zip(wins, in_order(window_labels, jobs, worker_count(s.workers, len(wins))))):
            if prev is None:
                gmap = np.arange(int(local.max()) + 1)
                next_id = len(gmap)
            else:
                ps, plab = prev
                shared = ps + len(plab) - ws
                gmap, next_id = link(plab[ws - ps:], local[:shared], next_id, int(local.max()) + 1)
            glob = gmap[local]
            own_end = wins[wi + 1][0] if wi + 1 < len(wins) else T
            labels[ws:own_end] = glob[:own_end - ws]
            prev = (ws, glob)
        ids = np.unique(labels)  # compact ids 0..K-1
        return np.searchsorted(ids, labels)

    def memberships(self, labels: np.ndarray, z: torch.Tensor, back: np.ndarray, s: StylizeCfg) -> np.ndarray:
        """Soft memberships (T, K, h, w) float32: a random walk from the hard labels, averaged along the flow
        (back: back_flows of the frames)."""
        T = labels.shape[0]
        K = int(labels.max()) + 1
        mem = np.empty((T, K) + labels.shape[1:], np.float32)
        prev = None
        for t in range(T):
            m = walk(labels[t], K, feature_distances(z[t].double().numpy()), s.walk_steps)
            if s.temporal > 0 and t > 0:
                m = smooth_in_time(m, prev, back[t].transpose(1, 2, 0), s.temporal)
            mem[t] = prev = m
        return mem

    # ------------------------------------------------------------------------------------------ stylise

    @torch.no_grad()
    def move(self, z: torch.Tensor, prep: Prepared, masks: torch.Tensor, sigmas: torch.Tensor, s: StylizeCfg,
             noise: torch.Tensor | None = None) -> torch.Tensor:
        """Latents (n, C, h, w) -> moved latents: transport to the world of `prep`, keep each entity's coarse bands,
        fill in what G predicts and its share of the world texture, blend by strength. masks (n, K, h, w), sigmas (K,)
        in cells, noise: the n frames' part of clip_noise (a v1.0 G has none)."""
        n = z.shape[0]
        w_dst = prep.w_dst.to(z.device)
        zt = z
        if s.shift:
            zt = transport(z, prep.w_src.to(z.device), w_dst, prep.r_src.to(z.device), prep.r_dst.to(z.device))
        sig = sigmas[None].expand(n, -1)
        kept = lowpass(zt, masks, sig)
        fixed = fixed_map(masks, s.slack)
        cl = torch.channels_last
        texture = noise if self.G.texture else None
        mean, gain = self.G(kept.contiguous(memory_format=cl), guide(masks, sig, fixed).contiguous(memory_format=cl),
                            w_dst.expand(n, -1), None if self.G.texture else noise)
        out = fill(kept, mean, gain, texture, masks, sig, fixed)
        return zt + s.strength * (out - zt)

    @torch.no_grad()
    def prepare(self, frames: np.ndarray, styles: list[np.ndarray], **options) -> Prepared:
        """The part that does not depend on the shape knobs: resize, encode, world codes, entities.
        frames: RGB uint8 (T, H, W, 3) (T = 1 for an image); styles: reference images, RGB uint8.
        options: StylizeCfg fields on top of the model's settings (None leaves one as it is)."""
        s = self.with_options(**options)
        if not styles:
            raise ValueError("at least one reference image is needed: it picks the world")
        timing: dict[str, float] = {}
        t0 = time.perf_counter()
        size = self.frame_size(s)
        src = crop_to_multiple(np.stack([resize_short(f, size) for f in frames[:s.max_frames]]), self.stride)
        z = self.encode(src)
        # the whole clip: one transport, no flicker. One frame's crops at a time: they overlap, so all of them at once
        # would be four times the clip
        w_src = mean_code(crop_tiles(x, self.crop) for x in z)
        r_src = crop_correlation(crop_tiles(x, self.crop) for x in z)
        refs = self.world_crops(styles)
        w_dst = mean_code(refs)
        timing["encode"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        back = self.back_flows(src)
        labels = self.labels(z, src, s)
        mem = self.memberships(labels, z, back, s)
        timing["entities"] = time.perf_counter() - t0
        return Prepared(src, z, w_src, w_dst, r_src, crop_correlation(refs), refs, back, labels, mem, styles[0], timing)

    @torch.no_grad()
    def render(self, prep: Prepared, **options) -> SemanticResult:
        """Move prepared latents into the world and decode, with the shape knobs of `options` (StylizeCfg fields:
        cutoff_fraction, background_fraction, cutoff_min, cutoff_max, slack, strength, shift, colour, seed)."""
        s = self.with_options(**options)
        timing = dict(prep.timing)
        lo, hi = cutoff_bounds(s, self.cutoff_range)
        if lo < self.cutoff_range[0] or hi > self.cutoff_range[1]:
            warnings.warn(f"cutoffs [{lo:g}, {hi:g}] reach outside the range G was trained on "
                          f"[{self.cutoff_range[0]:g}, {self.cutoff_range[1]:g}] cells: G never saw such inputs",
                          stacklevel=2)
        sig, bg = cutoffs(prep.labels, prep.memberships.shape[1], s, self.cutoff_range)
        t0 = time.perf_counter()
        sigmas = torch.from_numpy(sig).to(self.device)
        noise = clip_noise(self.G, prep.back, s.seed, prep.refs)
        out, state = np.empty_like(prep.source), None
        for i in range(0, len(out), CHUNK):
            zm = self.move(prep.z[i:i + CHUNK].to(self.device), prep,
                           torch.from_numpy(prep.memberships[i:i + CHUNK]).to(self.device), sigmas, s,
                           noise[i:i + CHUNK].to(self.device))
            for j in range(zm.shape[0]):
                x, state = self.D.step(zm[j:j + 1], state)
                out[i + j] = to_uint8(x.clamp(0, 1).cpu())[0]
        timing["generate_decode"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        if s.colour > 0:
            out = mkl_colour_uint8(out, prep.style, beta=s.colour)
        timing["colour"] = time.perf_counter() - t0
        return SemanticResult(out, prep.source, prep.memberships, sig, bg, asdict(s), timing)

    def stylize(self, frames: np.ndarray, styles: list[np.ndarray], **options) -> SemanticResult:
        """prepare() then render() with the same options."""
        return self.render(self.prepare(frames, styles, **options), **options)
