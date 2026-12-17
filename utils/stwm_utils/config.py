"""Configuration: dataclasses with defaults, a TOML file on top, `--set key=value` on top of that.

Every value ends up in the dashboard's Hyperparameters tab and inside each checkpoint. `Config`
holds the sections every STWM version shares; a version that needs more subclasses it, adds its
sections as fields, and passes its class to `load_config`.
"""

from __future__ import annotations

import ast
import dataclasses
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RunCfg:
    name: str = ""              # dashboard name of the run (default: the stage)
    logdir: str = "runs"        # where trainboard writes; `trainboard serve --logdir runs`
    ckpt_dir: str = "checkpoints"
    seed: int = 0
    threads: int = 0            # torch CPU threads; 0 = all cores
    device: str = "cpu"         # "cpu", "cuda" or "mps"
    # Treat subnormal floats (below 1.2e-38) as 0 on the CPU. A semantic run slowed from 12 to 5 items/s as they
    # built up; flushing restored 12.6 items/s with bit-identical losses over 80 steps (v1.0 README, "The first
    # training run")
    flush_denormal: bool = False


@dataclass
class DataCfg:
    # Paths are relative to the version folder the scripts run from: the data itself lives in the
    # repository's datasets/ folder, one level up, shared by every version.
    # Training data; train.py holds out part of it for validation (val_videos, val_paintings below).
    video_dirs: list[str] = field(default_factory=lambda: ["../datasets/davis/train/videos"])
    painting_dirs: list[str] = field(default_factory=lambda: ["../datasets/davis/train/paintings"])
    # Test set: never seen in training nor in checkpoint selection; read only by evaluate.py.
    test_video_dirs: list[str] = field(default_factory=lambda: ["../datasets/davis/test/videos"])
    test_painting_dirs: list[str] = field(default_factory=lambda: ["../datasets/davis/test/paintings"])
    cache_dir: str = "cache"
    synthetic: bool = False     # procedural data instead of files (smoke tests only)
    frame_size: int = 256       # short side of cached video frames
    painting_size: int = 320    # short side of cached paintings
    max_frames: int = 600       # per video
    val_videos: int = 2         # whole videos held out for validation (if there are enough)
    val_paintings: float = 0.1  # share of paintings held out
    clip_len: int = 4           # frames per training clip
    crop: int = 128             # training crop (convolutions run at any size afterwards)
    strides: list[int] = field(default_factory=lambda: [1, 2])
    painting_ratio: float = 0.3
    scale_min: float = 0.6      # random zoom: crops of crop/scale px resized to crop
    workers: int = 2


@dataclass
class EncoderCfg:
    kind: str = "convnextv2"    # convnextv2 | vicreg_resnet50 | jepa
    variant: str = "convnextv2_tiny.fcmae"
    stage: int = 1              # last stage kept (1 = stride 8)
    pretrained: bool = True     # False = random weights (smoke tests only)
    checkpoint: str = ""        # kind = jepa: the encoder trained by `train.py jepa`


@dataclass
class DecoderCfg:
    widths: list[int] = field(default_factory=lambda: [192, 128, 64, 32])
    blocks: list[int] = field(default_factory=lambda: [4, 2, 2, 0])
    expand: int = 2
    temporal: bool = True
    steps: int = 20_000
    batch_clips: int = 8        # clips per step (x clip_len frames)
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup: int = 500
    grad_clip: float = 1.0
    noise_max: float = 0.3      # latent noise sigma ~ U(0, noise_max), in standardised units
    w_l1: float = 1.0
    w_ssim: float = 0.2
    w_feat: float = 0.1         # perceptual term measured with E itself (no VGG, no labels)
    stats_batches: int = 16     # batches used to measure the latent mean / std
    log_every: int = 10
    eval_every: int = 250
    sample_every: int = 500
    ckpt_every: int = 1000
    val_clips: int = 8          # per kind (video, painting)
    eval_noise: float = 0.2
    gate_painting_gap_db: float = 3.0
    gate_noise_drop_db: float = 2.0


@dataclass
class DynamicsCfg:
    width: int = 256
    blocks: int = 4
    history: int = 2
    steps: int = 5_000
    batch_clips: int = 8
    lr: float = 5e-4
    weight_decay: float = 0.01
    warmup: int = 200
    log_every: int = 10
    eval_every: int = 250
    ckpt_every: int = 1000


@dataclass
class JepaCfg:
    steps: int = 30_000
    batch_clips: int = 16
    clip_len: int = 4
    lr: float = 5e-4
    weight_decay: float = 0.01
    warmup: int = 1000
    sigreg_weight: float = 0.09       # LeWorldModel default
    sigreg_proj: int = 1024
    sigreg_knots: int = 17
    local_sigreg_weight: float = 0.09  # SIGReg on per-position latents too (the design's proposal)
    local_positions: int = 32          # positions sampled per frame for it
    log_every: int = 10
    eval_every: int = 250
    ckpt_every: int = 1000


@dataclass
class TransferCfg:
    alpha: float = 0.6         # position on the transport path: 0 = input, 1 = full style
    eps: float = 1e-3          # covariance regulariser
    colour: float = -1.0       # MKL colour blend; < 0 means "same as alpha"
    style_size: int = 256      # short side of the style image before encoding
    max_frames: int = 240
    frame_size: int = 480      # short side of the processed video


@dataclass
class Config:
    run: RunCfg = field(default_factory=RunCfg)
    data: DataCfg = field(default_factory=DataCfg)
    encoder: EncoderCfg = field(default_factory=EncoderCfg)
    decoder: DecoderCfg = field(default_factory=DecoderCfg)
    dynamics: DynamicsCfg = field(default_factory=DynamicsCfg)
    jepa: JepaCfg = field(default_factory=JepaCfg)
    transfer: TransferCfg = field(default_factory=TransferCfg)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _merge(obj: Any, values: dict[str, Any], where: str = "") -> None:
    """Write a nested dict onto a config dataclass, section by section; unknown keys raise."""
    for k, v in values.items():
        if not hasattr(obj, k):
            raise KeyError(f"unknown config key {where}{k}")
        cur = getattr(obj, k)
        if dataclasses.is_dataclass(cur):
            if not isinstance(v, dict):
                raise TypeError(f"{where}{k} is a section, not a value")
            _merge(cur, v, f"{where}{k}.")
        else:
            setattr(obj, k, _coerce(v, cur, f"{where}{k}"))


def _coerce(v: Any, cur: Any, key: str) -> Any:
    """Convert a TOML or --set value to the type of the field's current value."""
    if isinstance(cur, bool):
        if isinstance(v, str):
            return v.lower() in ("1", "true", "yes", "on")
        return bool(v)
    if isinstance(cur, int) and not isinstance(cur, bool):
        return int(v)
    if isinstance(cur, float):
        return float(v)
    if isinstance(cur, list) and isinstance(v, str):
        return list(ast.literal_eval(v))
    return v


def load_config(path: str | Path | None = None, overrides: list[str] | None = None, cls: type = Config):
    """Defaults, then the TOML file, then each "section.key=value" override (values read as Python literals).

    cls: the config dataclass to fill, Config or a version's subclass that adds its own sections.
    """
    cfg = cls()
    if path:
        with open(path, "rb") as f:
            _merge(cfg, tomllib.load(f))
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"--set expects key=value, got {item!r}")
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        parts = key.strip().split(".")
        nested: dict[str, Any] = {parts[-1]: value}
        for p in reversed(parts[:-1]):
            nested = {p: nested}
        _merge(cfg, nested)
    return cfg
