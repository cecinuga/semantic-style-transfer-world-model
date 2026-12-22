"""The latent cache and the crop sampler the semantic stage trains from.

The encoder is frozen, so every image and every kept video frame is encoded once, at each scale in
latents.scales, standardised with the decoder checkpoint's latent statistics and stored as float16
.npy files. Training then cuts its crops straight from these latents: the encoder never runs in
the training loop. A crop of a latent equals the latent of the image crop (the encoder is
convolutional), minus the zero-padding ring the encoder adds at image edges, which latent crops
avoid. No flips: the encoder's channels are not mirror-symmetric, so a mirrored latent is not the
latent of a mirrored image; crops and scales are the only augmentation.

With data.synthetic the images and videos are procedural (synthetic_sources), for smoke runs and tests.

Video frames also store the optical flow from each kept frame back to the previous one, measured
with DIS on the frames at that scale and averaged over each 8 x 8 block (cells, (dy, dx)), with a
visibility mask: the flicker number compares two neighbouring frames along it.

    <cache_dir>/<fingerprint>/s<scale>/art/<category>/<stem>.npy           (C, h, w) float16
    <cache_dir>/<fingerprint>/s<scale>/video/<stem>/<frame>.npy            (C, h, w) float16
    <cache_dir>/<fingerprint>/s<scale>/video/<stem>/<frame>.flow.npy       (3, h, w) float16: dy, dx, visible
                                                                            (from the next kept frame to this one)

The fingerprint changes with the encoder and the latent statistics, so a cache can never be read
with the wrong ones. The cache is resumable: files already there are not computed again.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from queue import Queue

import numpy as np
import torch

from stwm_utils.data import (IMAGE_EXTS, VIDEO_EXTS, crop_to_multiple, list_files, make_synthetic, read_image,
                             read_video, to_tensor, write_image, write_video)
from stwm_utils.encoders import Encoder, LatentStats


@dataclass
class Entry:
    kind: str           # "video" or "art"
    category: str       # the art category (its folder), or "video"
    group: str          # what a train / validation split keeps together: the source file
    scale: int          # short side (px) it was encoded at
    path: Path
    h: int
    w: int
    next: int = -1      # video: index of the next kept frame's entry (same scale), -1 for the last one
    flow: Path | None = None  # video: flow from the next kept frame back to this one


def fingerprint(encoder_spec: dict, stats: LatentStats) -> str:
    """A short hash of the encoder and the latent statistics: the cache folder's name."""
    h = hashlib.sha1(json.dumps(encoder_spec, sort_keys=True, default=str).encode())
    h.update(stats.mean.detach().cpu().numpy().tobytes())
    h.update(stats.std.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:12]


def art_files(art_dirs: list[str], painting_dirs: list[str]) -> list[tuple[Path, str]]:
    """(image, category) pairs. In an art dir the category is the first subfolder
    (datasets/train/styles/<category>/...); a flat folder is one category named after the folder."""
    out: dict[Path, str] = {}
    for d in [*art_dirs, *painting_dirs]:
        d = Path(d)
        for f in list_files([d], IMAGE_EXTS):
            rel = f.relative_to(d).parts
            out.setdefault(f, rel[0] if len(rel) > 1 else d.name)
    return sorted(out.items())


def _flow_cells(a: np.ndarray, b: np.ndarray, stride: int) -> np.ndarray:
    """Frames a, b (RGB uint8, same size) -> (3, h, w) float16: the flow from b back to a in cells (dy, dx),
    averaged over each stride x stride block, and the share of each block's pixels visible in both."""
    from stwm_utils.flow import dis_flow, visible
    from stwm_utils.tree import block_flow

    back, fwd = dis_flow(b, a), dis_flow(a, b)
    vis = visible(back, fwd).astype(np.float32)
    h, w = a.shape[0] // stride, a.shape[1] // stride
    v = vis[:h * stride, :w * stride].reshape(h, stride, w, stride).mean((1, 3))
    d = block_flow(back, stride)  # (h, w, 2) as (dy, dx)
    return np.concatenate([d.transpose(2, 0, 1), v[None]]).astype(np.float16)


def synthetic_sources(cache_dir: str | Path) -> tuple[list[tuple[Path, str]], list[Path]]:
    """Procedural stand-ins (stwm_utils.data.make_synthetic) written once as .png paintings in two categories and
    .avi videos, so smoke runs and tests read them through the same code as real files. Returns (art, videos)."""
    vids, pnts = make_synthetic(Path(cache_dir) / "synthetic")
    root = Path(cache_dir) / "synthetic-files"
    art = []
    for i, p in enumerate(pnts):
        dst = root / "art" / f"synthetic-{'ab'[i % 2]}" / f"{p.stem}.png"
        if not dst.exists():
            write_image(dst, np.load(p))
        art.append((dst, dst.parent.name))
    videos = []
    for v in vids:
        dst = root / "videos" / f"{v.stem}.avi"
        if not dst.exists():
            write_video(dst, list(np.load(v)))
        videos.append(dst)
    return art, videos


class LatentBank:
    """Every cached latent, as Entry records; arrays are read memory-mapped on demand."""

    def __init__(self, root: Path, entries: list[Entry]):
        self.root, self.entries = root, entries

    def __len__(self) -> int:
        return len(self.entries)

    def latent(self, i: int) -> np.ndarray:
        return np.load(self.entries[i].path, mmap_mode="r")

    def flow(self, i: int) -> np.ndarray:
        return np.load(self.entries[i].flow, mmap_mode="r")

    def summary(self) -> str:
        n_art = sum(e.kind == "art" for e in self.entries)
        cats = sorted({e.category for e in self.entries if e.kind == "art"})
        n_vid = len({e.group for e in self.entries if e.kind == "video"})
        scales = sorted({e.scale for e in self.entries})
        return (f"{n_art} art latents in {len(cats)} categories, {len(self.entries) - n_art} video frame latents "
                f"from {n_vid} videos, at scales {scales} px")


@torch.no_grad()
def build_bank(E: Encoder, stats: LatentStats, encoder_spec: dict, cfg, device, log=print,
               progress=None) -> LatentBank:
    """Encode what is missing from the cache, then index all of it. progress(done, total) is called as it goes."""
    lc, stride = cfg.latents, E.info.stride
    root = Path(lc.cache_dir) / fingerprint(encoder_spec, stats)
    if cfg.data.synthetic:
        arts, videos = synthetic_sources(cfg.data.cache_dir)
    else:
        arts = art_files(lc.art_dirs, cfg.data.painting_dirs)
        videos = list_files(cfg.data.video_dirs, VIDEO_EXTS)
    if not arts and not videos:
        raise SystemExit(f"No images in {lc.art_dirs + cfg.data.painting_dirs} and no videos in {cfg.data.video_dirs}. "
                         f"Run scripts/get_paintings.py --categories all and scripts/get_davis.py first.")
    E = E.to(device).eval()
    stats = stats.to(device)

    def enc(frames: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(frames), lc.chunk):
            x = to_tensor(frames[i:i + lc.chunk]).to(device)
            out.append(stats.norm(E(x)).half().cpu().numpy())
        return np.concatenate(out)

    def save(path: Path, arr: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npy")
        np.save(tmp, arr)
        tmp.replace(path)

    total, done = len(lc.scales) * (len(arts) + len(videos)), 0
    entries: list[Entry] = []
    for scale in lc.scales:
        for f, cat in arts:
            dst = root / f"s{scale}" / "art" / cat / f"{f.stem}.npy"
            if not dst.exists():
                try:
                    img = crop_to_multiple(read_image(f, short=scale), stride)
                except OSError as e:
                    log(f"skipped {f}: {e}")
                    done += 1
                    continue
                save(dst, enc(img[None])[0])
            shape = np.load(dst, mmap_mode="r").shape
            entries.append(Entry("art", cat, f"art/{cat}/{f.stem}", scale, dst, shape[1], shape[2]))
            done += 1
            if progress and done % 50 == 0:
                progress(done, total)
        for f in videos:
            folder = root / f"s{scale}" / "video" / f.stem
            marker = folder / "complete.json"
            if not marker.exists():
                frames, _ = read_video(f, short=scale, max_frames=lc.max_frames, frame_step=lc.frame_step)
                if len(frames) < 2:
                    log(f"skipped {f.name}: {len(frames)} frames")
                    done += 1
                    continue
                h = min(x.shape[0] for x in frames)
                w = min(x.shape[1] for x in frames)
                arr = crop_to_multiple(np.stack([x[:h, :w] for x in frames]), stride)
                lat = enc(arr)
                for t in range(len(arr)):
                    save(folder / f"{t:05d}.npy", lat[t])
                    if lc.flows and t + 1 < len(arr):
                        save(folder / f"{t:05d}.flow.npy", _flow_cells(arr[t], arr[t + 1], stride))
                marker.write_text(json.dumps({"frames": len(arr), "flows": lc.flows}))
            meta = json.loads(marker.read_text())
            first = len(entries)
            for t in range(meta["frames"]):
                p = folder / f"{t:05d}.npy"
                shape = np.load(p, mmap_mode="r").shape
                fl = folder / f"{t:05d}.flow.npy"
                has_next = t + 1 < meta["frames"]
                entries.append(Entry("video", "video", f"video/{f.stem}", scale, p, shape[1], shape[2],
                                     next=first + t + 1 if has_next else -1,
                                     flow=fl if has_next and fl.exists() else None))
            done += 1
            if progress:
                progress(done, total)
    return LatentBank(root, entries)


# ---------------------------------------------------------------------------------------------- splits


def split(bank: LatentBank, val_share: float, val_videos: int, seed: int = 0) -> tuple[list[int], list[int]]:
    """Entry indices for training and validation. Each art category holds out val_share of its images (at least
    one when it has 5 or more); the last val_videos videos are held out when there are at least 3 more.
    Every scale of an image, and every frame of a video, falls on the same side."""
    rng = np.random.default_rng(seed)
    by_cat: dict[str, list[str]] = {}
    for e in bank.entries:
        if e.kind == "art":
            by_cat.setdefault(e.category, [])
            if e.group not in by_cat[e.category]:
                by_cat[e.category].append(e.group)
    val_groups: set[str] = set()
    for groups in by_cat.values():
        groups = sorted(groups)
        n = max(1, int(round(len(groups) * val_share))) if len(groups) >= 5 else 0
        val_groups |= {groups[i] for i in rng.permutation(len(groups))[:n]}
    vids = sorted({e.group for e in bank.entries if e.kind == "video"})
    if val_videos > 0 and len(vids) >= val_videos + 3:
        val_groups |= set(vids[-val_videos:])
    tr = [i for i, e in enumerate(bank.entries) if e.group not in val_groups]
    va = [i for i, e in enumerate(bank.entries) if e.group in val_groups]
    return tr, va


# ---------------------------------------------------------------------------------------------- sampling


class CropSampler:
    """What the semantic stage cuts from the bank. For training: a crop and another crop of the same latent, which gives
    its world (code and texture). For validation, besides: target worlds from different sources, and pairs of
    neighbouring video frames with the flow between them."""

    def __init__(self, bank: LatentBank, indices: list[int], crop: int, content_video_ratio: float,
                 target_art_ratio: float):
        self.bank, self.crop = bank, crop
        self.cvr, self.tar = content_video_ratio, target_art_ratio
        ok = [i for i in indices if bank.entries[i].h >= crop and bank.entries[i].w >= crop]
        okset = set(ok)
        self.video = [i for i in ok if bank.entries[i].kind == "video"]
        self.video_pairs = [i for i in self.video if bank.entries[i].flow is not None
                            and bank.entries[i].next in okset]
        self.art: dict[str, list[int]] = {}
        for i in ok:
            e = bank.entries[i]
            if e.kind == "art":
                self.art.setdefault(e.category, []).append(i)
        self.categories = sorted(self.art)
        if not self.video and not self.art:
            raise ValueError(f"no latents at least {crop} cells on each side to sample from")

    def _pick(self, rng: np.random.Generator, want_video: bool) -> int:
        if (want_video and self.video) or not self.art:
            return int(self.video[rng.integers(len(self.video))])
        cat = self.categories[rng.integers(len(self.categories))]  # categories equally often
        return int(self.art[cat][rng.integers(len(self.art[cat]))])

    def _crop(self, arr: np.ndarray, rng: np.random.Generator, size: int, at: tuple[int, int] | None = None):
        h, w = arr.shape[-2:]
        y, x = at if at is not None else (int(rng.integers(0, h - size + 1)), int(rng.integers(0, w - size + 1)))
        return np.asarray(arr[:, y:y + size, x:x + size], dtype=np.float32), (y, x)

    def _away(self, arr: np.ndarray, rng: np.random.Generator, size: int, at: tuple[int, int], tries: int = 4):
        """A crop of arr placed away from `at`: the farthest of `tries` random places (Chebyshev distance in cells),
        and that distance."""
        h, w = arr.shape[-2:]
        places = [(int(rng.integers(0, h - size + 1)), int(rng.integers(0, w - size + 1))) for _ in range(tries)]
        far = max(places, key=lambda p: max(abs(p[0] - at[0]), abs(p[1] - at[1])))
        return self._crop(arr, rng, size, far)[0], max(abs(far[0] - at[0]), abs(far[1] - at[1]))

    def item(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """z and z_code, two crops (C, S, S) of one latent; away, how many cells apart they are; video, 1 if they come
        from a video frame."""
        i = self._pick(rng, rng.random() < self.cvr)
        lat = self.bank.latent(i)
        z, at = self._crop(lat, rng, self.crop)
        z_code, away = self._away(lat, rng, self.crop, at)
        return {"z": z, "z_code": z_code, "away": np.float32(away),
                "video": np.float32(self.bank.entries[i].kind == "video")}

    def batch(self, rng: np.random.Generator, n: int) -> dict[str, torch.Tensor]:
        items = [self.item(rng) for _ in range(n)]
        return {k: torch.from_numpy(np.stack([it[k] for it in items])) for k in items[0]}

    def worlds(self, rng: np.random.Generator, n: int, tries: int = 50) -> tuple[torch.Tensor, torch.Tensor]:
        """n target worlds, two crops of each: (a crop, the crop its code and texture come from), both (n, C, S, S).
        Each from another source image or video while there are enough of them."""
        seen: set[str] = set()
        pairs = []
        for _ in range(n):
            for _ in range(tries):
                j = self._pick(rng, rng.random() >= self.tar)
                if self.bank.entries[j].group not in seen:
                    break
            seen.add(self.bank.entries[j].group)
            lat = self.bank.latent(j)
            crop, at = self._crop(lat, rng, self.crop)
            pairs.append((crop, self._away(lat, rng, self.crop, at)[0]))
        a, b = zip(*pairs)
        return torch.from_numpy(np.stack(a)), torch.from_numpy(np.stack(b))

    def pairs(self, rng: np.random.Generator, n: int) -> tuple[torch.Tensor, ...]:
        """n crops of video frames and the same crops of the next kept frame, with the flow between them:
        (z, z_next (n, C, S, S), back (n, 2, S, S) in cells (dy, dx), valid (n, 1, S, S), 1 where both are seen)."""
        out = []
        for _ in range(n):
            i = self.video_pairs[rng.integers(len(self.video_pairs))]
            z, at = self._crop(self.bank.latent(i), rng, self.crop)
            z_next, _ = self._crop(self.bank.latent(self.bank.entries[i].next), rng, self.crop, at)
            flow, _ = self._crop(self.bank.flow(i), rng, self.crop, at)
            out.append((z, z_next, flow[:2], (flow[2:] > 0.9).astype(np.float32)))
        return tuple(torch.from_numpy(np.stack(x)) for x in zip(*out))

    def stream(self, n: int, seed: int, start: int = 0, prefetch: int = 4):
        """Infinite iterator of the batches of steps start, start + 1, ..., prepared in a background thread (reading
        crops is I/O, not compute). Step t's batch is drawn from its own generator, seeded by (seed, t), so a run
        resumed at step t reads exactly the batches the uninterrupted run would have (AGENTS.md, R2)."""
        q: Queue = Queue(maxsize=prefetch)

        def work():
            try:
                for t in itertools.count(start):
                    q.put(self.batch(np.random.default_rng([seed, t]), n))
            except BaseException as e:  # hand the error to the training loop instead of hanging it
                q.put(e)

        threading.Thread(target=work, daemon=True).start()
        while True:
            b = q.get()
            if isinstance(b, BaseException):
                raise b
            yield b
