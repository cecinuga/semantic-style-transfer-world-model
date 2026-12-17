"""Data: videos and paintings, cached as uint8 arrays, sampled as short clips.

No labels and no pairs anywhere. Two kinds of training clips:

* Video clips: T consecutive frames (frame stride 1 or 2) of a real video, one
  random crop shared by all frames, random horizontal flip and time reversal.
  Crops, flips and time reversal are the only augmentations: no colour jitter and
  no blur, because the encoder and decoder must keep colour and texture (they ARE
  the style).
* Painting clips: a still painting moved by a smooth random camera path (an affine
  pan / zoom / rotation plus a slowly changing elastic warp), so the decoder learns
  to draw painted textures and to keep them steady while they move.

Everything is cached once as .npy files (frames resized so their short side is
`frame_size`), read back memory-mapped: a training step never decodes a video.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def to_tensor(frames: list[np.ndarray] | np.ndarray) -> torch.Tensor:
    """RGB uint8 (..., H, W, 3), or a list of frames -> float (..., 3, H, W) in [0, 1]."""
    arr = np.stack(frames) if isinstance(frames, list) else frames
    return torch.from_numpy(np.ascontiguousarray(arr)).movedim(-1, -3).float() / 255


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """float (..., 3, H, W) -> RGB uint8 (..., H, W, 3), rounded to the nearest level."""
    return (x.detach().clamp(0, 1) * 255 + 0.5).byte().movedim(-3, -1).cpu().numpy()


def list_files(dirs: list[str | Path], exts: set[str]) -> list[Path]:
    """Files with these extensions: each entry is a file itself or a folder searched recursively. Sorted, unique."""
    out: list[Path] = []
    for d in dirs:
        d = Path(d)
        if d.is_file() and d.suffix.lower() in exts:
            out.append(d)
        elif d.is_dir():
            out += sorted(p for p in d.rglob("*") if p.suffix.lower() in exts)
    return sorted(set(out))


def resize_short(img: np.ndarray, short: int) -> np.ndarray:
    """Resize so the short side is `short` px: area filter to shrink, bicubic to enlarge."""
    import cv2

    h, w = img.shape[:2]
    s = short / min(h, w)
    if abs(s - 1) < 1e-3:
        return img
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)


def crop_to_multiple(frames: np.ndarray, m: int) -> np.ndarray:
    """Centre-crop images (..., H, W, 3) so that H and W are multiples of m."""
    h, w = frames.shape[-3:-1]
    h2, w2 = h - h % m, w - w % m
    y0, x0 = (h - h2) // 2, (w - w2) // 2
    return frames[..., y0:y0 + h2, x0:x0 + w2, :]


def read_video(path: str | Path, short: int | None = None, max_frames: int = 10_000, frame_step: int = 1,
               start: int = 0) -> tuple[list[np.ndarray], float]:
    """RGB uint8 frames (optionally resized to a short side) and the frame rate of what was returned."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames, i = [], 0
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        if i >= start and (i - start) % frame_step == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(resize_short(rgb, short) if short else rgb)
        i += 1
    cap.release()
    return frames, fps / frame_step


def read_image(path: str | Path, short: int | None = None) -> np.ndarray:
    import cv2

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"cannot read image {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return resize_short(rgb, short) if short else rgb


def write_video(path: str | Path, frames: list[np.ndarray], fps: float = 24.0) -> None:
    """MJPG .avi: every frame is its own JPEG, so compression adds no flicker of its own."""
    import cv2

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    vw.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
    for f in frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()


def write_image(path: str | Path, img: np.ndarray) -> None:
    import cv2

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------------------------- caching


def cache_videos(files: list[Path], cache_dir: str | Path, short: int, max_frames: int, log=print) -> list[Path]:
    """Decode each video once into <cache_dir>/videos/*.npy (short side `short`, at most max_frames frames);
    videos under 8 frames are skipped. Returns the cached files."""
    out_dir = Path(cache_dir) / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for f in files:
        dst = out_dir / f"{f.stem}_s{short}_n{max_frames}.npy"
        if not dst.exists():
            frames, _ = read_video(f, short=short, max_frames=max_frames)
            if len(frames) < 8:
                log(f"skipped {f.name}: only {len(frames)} frames")
                continue
            h = min(fr.shape[0] for fr in frames)
            w = min(fr.shape[1] for fr in frames)
            arr = np.stack([fr[:h, :w] for fr in frames])
            tmp = dst.with_suffix(".tmp.npy")
            np.save(tmp, arr)
            tmp.rename(dst)
            log(f"cached {f.name}: {arr.shape[0]} frames of {arr.shape[2]}x{arr.shape[1]}")
        out.append(dst)
    return out


def cache_paintings(files: list[Path], cache_dir: str | Path, short: int, log=print) -> list[Path]:
    """Resize each painting once into <cache_dir>/paintings/*.npy; unreadable images are skipped."""
    out_dir = Path(cache_dir) / "paintings"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for f in files:
        dst = out_dir / f"{f.stem}_s{short}.npy"
        if not dst.exists():
            try:
                img = read_image(f, short=short)
            except OSError as e:
                log(f"skipped {f.name}: {e}")
                continue
            np.save(dst, img)
        out.append(dst)
    if files:
        log(f"{len(out)} paintings cached (short side {short} px)")
    return out


# ---------------------------------------------------------------------------- synthetic data (smoke tests)


def _smooth_noise(rng: np.random.Generator, h: int, w: int, cells: int, channels: int = 3) -> np.ndarray:
    """Uniform noise on a cells x cells grid, bicubically upsampled to (h, w): smooth random colour."""
    import cv2

    small = rng.random((cells, cells, channels)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def make_synthetic(cache_dir: str | Path, n_videos: int = 4, n_frames: int = 40, n_paintings: int = 24,
                   size: int = 160, seed: int = 0) -> tuple[list[Path], list[Path]]:
    """Procedural stand-ins for videos (panning textures with moving shapes) and paintings (strokes).

    Only for tests and smoke runs: they exercise every code path in seconds, they teach nothing.
    """
    import cv2

    rng = np.random.default_rng(seed)
    vdir, pdir = Path(cache_dir) / "videos", Path(cache_dir) / "paintings"
    vdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)
    vids, pnts = [], []
    for v in range(n_videos):
        dst = vdir / f"synthetic-{v:02d}.npy"
        vids.append(dst)
        if dst.exists():
            continue
        H, W = size, int(size * 1.5)
        canvas = _smooth_noise(rng, 2 * H, 2 * W, 6) * 0.6 + _smooth_noise(rng, 2 * H, 2 * W, 40) * 0.4
        shapes = [dict(c=rng.random(3), p=rng.random(2) * [W, H], v=(rng.random(2) - 0.5) * 6,
                       r=rng.integers(8, size // 4, 2)) for _ in range(3)]
        pan = (rng.random(2) - 0.5) * 3
        frames = []
        for t in range(n_frames):
            ox = int(np.clip(W / 2 + pan[0] * t, 0, W))
            oy = int(np.clip(H / 2 + pan[1] * t, 0, H))
            fr = canvas[oy:oy + H, ox:ox + W].copy()
            for s in shapes:
                c = tuple(float(x) for x in s["c"])
                ctr = (int(s["p"][0] + s["v"][0] * t) % W, int(s["p"][1] + s["v"][1] * t) % H)
                cv2.ellipse(fr, ctr, (int(s["r"][0]), int(s["r"][1])), 10.0 * t, 0, 360, c, -1, cv2.LINE_AA)
            frames.append((np.clip(fr, 0, 1) * 255).astype(np.uint8))
        np.save(dst, np.stack(frames))
    for p in range(n_paintings):
        dst = pdir / f"synthetic-{p:02d}.npy"
        pnts.append(dst)
        if dst.exists():
            continue
        H, W = int(size * 1.3), int(size * 1.6)
        palette = rng.random((5, 3)).astype(np.float32)
        img = np.ones((H, W, 3), np.float32) * palette[0]
        for _ in range(int(rng.integers(60, 160))):
            c = tuple(float(x) for x in palette[rng.integers(1, 5)] * (0.8 + 0.4 * rng.random()))
            x0, y0 = int(rng.integers(0, W)), int(rng.integers(0, H))
            ang = rng.random() * math.pi
            ln = int(rng.integers(6, 40))
            x1, y1 = int(x0 + ln * math.cos(ang)), int(y0 + ln * math.sin(ang))
            cv2.line(img, (x0, y0), (x1, y1), c, int(rng.integers(2, 7)), cv2.LINE_AA)
        img = cv2.GaussianBlur(img, (0, 0), 0.7)
        np.save(dst, (np.clip(img, 0, 1) * 255).astype(np.uint8))
    return vids, pnts


# ---------------------------------------------------------------------------- clip sampling


@dataclass
class Split:
    train_videos: list[tuple[Path, int, int]]  # (npy, first frame, end frame)
    val_videos: list[tuple[Path, int, int]]
    train_paintings: list[Path]
    val_paintings: list[Path]


def split_data(videos: list[Path], paintings: list[Path], val_videos: int = 2, val_paintings: float = 0.1,
               seed: int = 0) -> Split:
    """Hold out whole videos when there are enough (else the last 15% of each), and a share of paintings."""
    lens = {v: np.load(v, mmap_mode="r").shape[0] for v in videos}
    if len(videos) >= max(3, val_videos + 2) and val_videos > 0:
        tr = [(v, 0, lens[v]) for v in videos[:-val_videos]]
        va = [(v, 0, lens[v]) for v in videos[-val_videos:]]
    else:
        tr = [(v, 0, int(lens[v] * 0.85)) for v in videos]
        va = [(v, int(lens[v] * 0.85), lens[v]) for v in videos]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(paintings))
    n_val = max(1, int(round(len(paintings) * val_paintings))) if len(paintings) >= 4 else 0
    val_p = [paintings[i] for i in sorted(order[:n_val])]
    tr_p = [paintings[i] for i in sorted(order[n_val:])]
    return Split(tr, va, tr_p, val_p or tr_p[:1])


class ClipSampler:
    """Draws (T, crop, crop, 3) uint8 clips from cached videos and paintings."""

    def __init__(self, videos: list[tuple[Path, int, int]], paintings: list[Path], clip_len: int = 4, crop: int = 128,
                 strides: tuple[int, ...] = (1, 2), painting_ratio: float = 0.3, scale: tuple[float, float] = (0.6, 1.0),
                 motion: float = 1.0):
        self.videos, self.paintings = videos, paintings
        self.T, self.crop, self.strides = clip_len, crop, tuple(strides)
        self.painting_ratio = painting_ratio if paintings else 0.0
        if not videos:
            self.painting_ratio = 1.0
        self.scale, self.motion = scale, motion
        self._arrays: dict[Path, np.ndarray] = {}
        w = np.array([max(1, e - s) for _, s, e in videos], np.float64)
        self.vprob = w / w.sum() if len(w) else w

    def _arr(self, p: Path) -> np.ndarray:
        if p not in self._arrays:  # memory-mapped: each worker opens its own view
            self._arrays[p] = np.load(p, mmap_mode="r")
        return self._arrays[p]

    def sample(self, rng: np.random.Generator, kind: str | None = None) -> tuple[np.ndarray, str]:
        """A clip and its kind ("video" or "painting"); with no kind, painting with probability painting_ratio."""
        if kind is None:
            kind = "painting" if rng.random() < self.painting_ratio else "video"
        return (self._painting(rng) if kind == "painting" else self._video(rng)), kind

    def _video(self, rng: np.random.Generator) -> np.ndarray:
        """T frames at a random stride, one random crop (zoomed by `scale`) for all of them, random flip and
        time reversal."""
        import cv2

        i = rng.choice(len(self.videos), p=self.vprob)
        path, lo, hi = self.videos[i]
        arr = self._arr(path)
        stride = int(rng.choice(self.strides))
        need = (self.T - 1) * stride + 1
        if hi - lo < need:
            stride, need = 1, self.T
        t0 = int(rng.integers(lo, max(lo + 1, hi - need + 1)))
        clip = np.asarray(arr[t0:t0 + need:stride])
        H, W = clip.shape[1:3]
        r = int(min(H, W, round(self.crop / rng.uniform(*self.scale))))
        y0, x0 = int(rng.integers(0, H - r + 1)), int(rng.integers(0, W - r + 1))
        clip = clip[:, y0:y0 + r, x0:x0 + r]
        if r != self.crop:
            clip = np.stack([cv2.resize(f, (self.crop, self.crop), interpolation=cv2.INTER_AREA) for f in clip])
        if rng.random() < 0.5:
            clip = clip[:, :, ::-1]
        if rng.random() < 0.5 and len(clip) > 1:  # reversing one frame changes nothing, but leaves a negative stride
            clip = clip[::-1]
        return np.ascontiguousarray(clip)

    def _painting(self, rng: np.random.Generator) -> np.ndarray:
        """A random region of a random painting, maybe mirrored, moved by a fake camera path."""
        img = self._arr(self.paintings[int(rng.integers(len(self.paintings)))])
        H, W = img.shape[:2]
        # a region 1.5x the view, so the moving view never leaves the canvas
        r = int(min(H, W, round(1.5 * self.crop / rng.uniform(*self.scale))))
        y0, x0 = int(rng.integers(0, H - r + 1)), int(rng.integers(0, W - r + 1))
        region = to_tensor(img[y0:y0 + r, x0:x0 + r])[None]
        if rng.random() < 0.5:
            region = region.flip(-1)
        return to_uint8(move_still(region, self.T, self.crop, rng, self.motion))


def move_still(region: torch.Tensor, T: int, out: int, rng: np.random.Generator, amount: float = 1.0) -> torch.Tensor:
    """Fake camera motion over a still image: (1, 3, R, R) -> (T, 3, out, out).

    An affine path (pan up to 10% of the view, rotate up to 4 degrees, zoom up to 8%)
    interpolated linearly over the clip, plus an elastic warp (a 4x4 grid of random
    offsets, bicubically upsampled) that drifts between two random states. The view
    covers the central 2/3 of the region, so no border is ever sampled.
    """
    base = 1 / 1.5

    def affine() -> np.ndarray:
        a = math.radians(rng.uniform(-4, 4) * amount)
        z = 1 + rng.uniform(-0.08, 0.08) * amount
        tx, ty = rng.uniform(-0.1, 0.1, 2) * amount
        c, s = math.cos(a) * base * z, math.sin(a) * base * z
        return np.array([[c, -s, tx], [s, c, ty]], np.float32)

    th0, th1 = affine(), affine()
    e0 = torch.from_numpy(rng.normal(0, 0.012 * amount, (1, 2, 4, 4)).astype(np.float32))
    e1 = torch.from_numpy(rng.normal(0, 0.012 * amount, (1, 2, 4, 4)).astype(np.float32))
    frames = []
    for t in range(T):
        f = t / max(1, T - 1)
        theta = torch.from_numpy((1 - f) * th0 + f * th1)[None]
        grid = F.affine_grid(theta, (1, 3, out, out), align_corners=False)
        el = F.interpolate((1 - f) * e0 + f * e1, size=(out, out), mode="bicubic", align_corners=False)
        grid = grid + el.permute(0, 2, 3, 1)
        frames.append(F.grid_sample(region, grid, mode="bicubic", padding_mode="reflection", align_corners=False))
    return torch.cat(frames, 0)


class ClipStream(torch.utils.data.IterableDataset):
    """Endless stream of (clip uint8 (T, 3, H, W), is_painting) for a DataLoader; each worker has its own RNG."""

    def __init__(self, sampler: ClipSampler, seed: int = 0):
        super().__init__()
        self.sampler, self.seed = sampler, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        rng = np.random.default_rng([self.seed, wid, int(torch.initial_seed() % 2**31)])
        while True:
            clip, kind = self.sampler.sample(rng)
            yield torch.from_numpy(clip).permute(0, 3, 1, 2).contiguous(), kind == "painting"


def fixed_clips(sampler: ClipSampler, n: int, kind: str, seed: int) -> torch.Tensor:
    """A deterministic validation batch: (n, T, 3, H, W) float in [0, 1]."""
    rng = np.random.default_rng(seed)
    return to_tensor([sampler.sample(rng, kind)[0] for _ in range(n)])
