"""Semantic STWM v1.2's configuration: the general sections (stwm_utils.config), plus the semantic ones.

    [latents]    the latent cache the semantic stage trains from (scales, video frames, flows, art folders)
    [entities]   the random entities training draws (how many, how smooth, cutoffs, shape slack)
    [generator]  G's size (widths and blocks per level)
    [semantic]   the training stage: samples, optimiser, logging, gates
    [stylize]    inference: how much of each object survives, how exact the outline is, entities, video

Resolution lives in three keys only: data.crop (training crop, px), latents.scales (short sides the
images are encoded at) and stylize.frame_size (the short side at inference). Moving to larger video
is a config change: raise all three together, and add a generator level so the receptive field
grows with the frame (generator.py explains).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from stwm_utils.config import Config as SharedConfig
from stwm_utils.config import load_config as _load


@dataclass
class LatentCfg:
    scales: list[int] = field(default_factory=lambda: [128, 176])   # short sides (px) every image is encoded at;
                                                                      # each must be >= data.crop
    art_dirs: list[str] = field(default_factory=lambda: ["datasets/train/styles"])  # one subfolder per category
                                                                                   # (get_paintings.py --categories)
    frame_step: int = 2           # keep every n-th video frame
    max_frames: int = 300         # per video and scale
    flows: bool = True            # flow between kept frames (for the flicker number), measured at each scale
    cache_dir: str = "cache/latents"
    val_share: float = 0.05       # share of each art category's images held out for validation (at least 1)
    chunk: int = 8                # frames per encoder batch


@dataclass
class EntityCfg:
    k_max: int = 3                # entities per training crop: 1 to k_max
    smooth: float = 3.0           # cells: how smooth the random entity fields are
    temperature: float = 0.15     # softmax temperature: small = nearly hard outlines
    cutoff_min: float = 0.5       # cells: each entity's cutoff is drawn log-uniformly in [min, max]; inference
    cutoff_max: float = 8.0       # keeps to this range by default (an outline-only transfer needs about 7.5)
    slack_max: int = 2            # cells: the largest band around outlines where the outline may move
    p_slack: float = 0.3          # share of training items that get a slack band (the rest keep exact outlines)


@dataclass
class GeneratorCfg:
    widths: list[int] = field(default_factory=lambda: [128])   # channels per level
    blocks: list[int] = field(default_factory=lambda: [6])     # FiLM blocks per level; [2, 4] adds a half-res level
    expand: int = 4
    kernel: int = 7
    film_hidden: int = 128
    layer_scale: float = 0.1


@dataclass
class SemanticCfg:
    steps: int = 50_000           # time per step: measure it with the first 100 steps (docs/version-1.2.md, "Cost")
    batch: int = 16
    samples: int = 4              # samples scored per training item (different textures); they share one pass of G
    lr_g: float = 1e-3            # the peak: linear warm-up, then cosine decay to lr_floor x this
    warmup: int = 500             # steps
    lr_floor: float = 0.05
    beta1: float = 0.9
    beta2: float = 0.99
    grad_clip: float = 10.0
    ema: float = 0.999            # moving average of G's weights, used for evaluation and saved for inference;
                                  # warmed up: decay (1 + step) / (10 + step) until it reaches this
    content_video_ratio: float = 0.5   # share of content crops taken from video frames (the rest from art)
    target_art_ratio: float = 0.8      # share of the held-out target worlds taken from art (the rest from video)
    log_every: int = 10
    eval_every: int = 500
    sample_every: int = 1000
    ckpt_every: int = 1000
    val_items: int = 64           # held-out content crops for the validation numbers
    val_worlds: int = 8           # held-out worlds each of them is moved into
    # Gates, measured on held-out crops with the moving average of G and fixed textures. One more has no threshold of
    # its own: the target world must be recognised more often than after the channel shift alone.
    gate_fit: float = 0.6         # energy score / score of no detail at a cutoff of fit_sigma, below this: an honest
                                  # sampler that ignores the shape gets 0.71
    fit_sigma: float = 1.0        # cells: the cutoff of the "fits the shape" gate (detail mostly fixed by s)
    gate_calibration: float = 0.8  # distance between two samples / distance to the truth, between this and its inverse
    gate_realism: float = 0.05    # energy distance to real detail / that of no detail, own world, below this
    gate_moved: float = 0.5       # where the output sits between the channel shift alone (0) and real detail of the
                                  # target world (1), in sliced Wasserstein distance, above this
    gate_drift: float = 1.2       # kept bands moved by G / moved by the content's own detail, below this
    gate_flicker: float = 1.3     # held-out video: output change / input change between frames, motion aside


@dataclass
class StylizeCfg:
    cutoff_fraction: float = 0.1     # each entity keeps its structure coarser than this fraction of its thickness:
                                     # about 0.05 keeps parts (car -> carriage), 0.25 only the outline (lamp -> tree)
    background_fraction: float = -1.0  # the same for the background entity; < 0 = cutoff_fraction
    cutoff_min: float = 0.0          # cells: bounds of every entity's cutoff; 0 = the range G was trained on
    cutoff_max: float = 0.0          # (entities.cutoff_min / cutoff_max, saved in the checkpoint)
    slack: int = 0                   # cells an outline may move: 0 = exact outlines
    strength: float = 1.0            # 0 = the input (after the shift), 1 = the generator's full result
    shift: bool = True               # move the clip's statistics to the world's first (Gaussian transport, no weights)
    entities: int = 0                # entities per window; 0 = automatic (the most persistent cut of the tree)
    max_entities: int = 12           # upper bound of the automatic cut
    min_cells: int = 12              # smaller entities are lifted into their parent in the tree
    border: int = 1                  # leave the encoder's padding ring out of the trees (measured)
    window: int = 16                 # frames per space-time entity tree (measured default)
    overlap: int = 4                 # frames neighbouring windows share; their entities are linked through them
    walk_steps: int = 24             # soft entity edges (random walk); 0 = hard
    temporal: float = 0.8            # entity memberships averaged along the optical flow
    frame_size: int = 0              # short side processed (px); 0 = the largest training scale (latents.scales)
    colour: float = 0.0              # MKL colour finish toward the reference (0 = off, 1 = full)
    seed: int = 0                    # the world texture: drawn once per clip, carried along the motion; another seed
                                     # gives another plausible detail
    max_frames: int = 240
    workers: int = 1                 # processes building the windows' entity trees at once (the same labels for
                                     # any number); 0 = one per CPU core. Each holds one window's tree, ~0.8 GB at 480p


@dataclass
class Config(SharedConfig):
    latents: LatentCfg = field(default_factory=LatentCfg)
    entities: EntityCfg = field(default_factory=EntityCfg)
    generator: GeneratorCfg = field(default_factory=GeneratorCfg)
    semantic: SemanticCfg = field(default_factory=SemanticCfg)
    stylize: StylizeCfg = field(default_factory=StylizeCfg)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Defaults, then the TOML file, then each "section.key=value" override."""
    cfg = _load(path, overrides, Config)
    small = [s for s in cfg.latents.scales if s < cfg.data.crop]
    if small:
        raise ValueError(f"latents.scales {small} are smaller than the training crop data.crop = {cfg.data.crop}")
    if cfg.data.crop % 8:
        raise ValueError("data.crop must be a multiple of 8 (the encoder's stride)")
    if cfg.semantic.samples < 2:
        raise ValueError("semantic.samples must be at least 2: the energy score pays for spread between samples, and "
                         "one sample alone would learn a blur")
    if not 0 < cfg.entities.cutoff_min <= cfg.entities.cutoff_max:
        raise ValueError("entities.cutoff_min must be positive and at most entities.cutoff_max")
    if not 0 < cfg.semantic.gate_calibration < 1:
        raise ValueError("semantic.gate_calibration must be between 0 and 1: calibration passes between it and its "
                         "inverse")
    return cfg
