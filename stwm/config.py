"""Semantic STWM v1.0's configuration: the sections every version shares (stwm_utils.config), plus its own.

    [latents]    the latent cache the semantic stage trains from (scales, video frames, flows, art folders)
    [entities]   the random entities training draws (how many, how smooth, cutoffs, shape slack)
    [generator]  G's size (widths and blocks per level)
    [critic]     the world critic and the patch critic
    [semantic]   the training stage: losses, optimiser, augmentation, logging, gates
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
    art_dirs: list[str] = field(default_factory=lambda: ["../datasets/art"])  # one subfolder per category
                                                                              # (get_paintings.py --categories)
    frame_step: int = 2           # keep every n-th video frame
    max_frames: int = 300         # per video and scale
    flows: bool = True            # flow between kept frames (for the temporal loss), measured at each scale
    cache_dir: str = "cache/latents"
    val_share: float = 0.05       # share of each art category's images held out for validation (at least 1)
    chunk: int = 8                # frames per encoder batch


@dataclass
class EntityCfg:
    k_max: int = 3                # entities per training crop: 1 to k_max
    smooth: float = 3.0           # cells: how smooth the random entity fields are
    temperature: float = 0.15     # softmax temperature: small = nearly hard outlines
    cutoff_min: float = 0.5       # cells: each entity's cutoff is drawn log-uniformly in [min, max]
    cutoff_max: float = 6.0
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
class CriticCfg:
    widths: list[int] = field(default_factory=lambda: [128, 192])  # world critic, per level
    blocks: list[int] = field(default_factory=lambda: [2, 2])
    expand: int = 2
    patch: int = 8                # cells per side of the patch critic's patches (64 px)
    patch_width: int = 128
    patch_blocks: int = 3
    patch_hidden: int = 256
    patches: int = 4              # patches judged per item
    refs: int = 4                 # reference patches per item
    # What both critics judge, real and generated alike: "latent" (the whole latent) or "detail" (z - L z, the
    # band G writes, with the item's entities and cutoffs; the coarse layout G must keep is hidden from them)
    sees: str = "latent"


@dataclass
class SemanticCfg:
    steps: int = 50_000           # about 7 to 14 hours on a 4-core CPU at 128 px (design doc, estimate)
    batch: int = 16
    lr_g: float = 2e-4
    lr_c: float = 2e-4
    beta1: float = 0.0            # StyleGAN2's Adam betas
    beta2: float = 0.99
    grad_clip: float = 10.0
    w_rec: float = 10.0           # rebuild the latent when the world code is the image's own (MUNIT's ratio)
    w_world: float = 1.0          # fool the world critic when the world code is another image's
    w_patch: float = 1.0          # fool the patch critic
    w_code: float = 1.0           # code recovery: the output's std half of the world code = the target's
    w_temporal: float = 1.0       # video: what changes between two frames, motion aside, is what changed in the input
    mismatch: float = 0.5         # weight of "real latent, wrong world" negatives for the world critic
    r1_gamma: float = 1.0         # R1 penalty on real latents (Mescheder et al., 2018)
    r1_every: int = 16            # lazy R1 (StyleGAN2): every n steps, scaled by n
    ema: float = 0.999            # moving average of G's weights, used for evaluation and saved for inference
    aug_p: float = 0.2            # initial augmentation probability (augment.py)
    aug_target: float = 0.6       # ADA target for the critic's sign accuracy on real latents
    aug_speed: float = 0.01       # change of p per update
    aug_every: int = 4            # steps between updates of p
    aug_shift: int = 2
    aug_cutout: int = 4
    content_video_ratio: float = 0.5   # share of content crops taken from video frames (the rest from art)
    target_art_ratio: float = 0.8      # share of target worlds taken from art (the rest from video)
    log_every: int = 10
    eval_every: int = 500
    sample_every: int = 1000
    ckpt_every: int = 1000
    val_items: int = 8            # held-out content crops and worlds for the dashboard's numbers and pictures
    gate_rec: float = 0.7         # rebuild error / blur-only error, below this
    gate_world_effect: float = 0.05  # how much the output changes between worlds, above this
    gate_moved: float = 0.2       # share of the distance to the target world closed, above this
    gate_drift: float = 0.15      # kept bands moved by G, relative, below this


@dataclass
class StylizeCfg:
    cutoff_fraction: float = 0.1     # each entity keeps its structure coarser than this fraction of its thickness:
                                     # about 0.05 keeps parts (car -> carriage), 0.25 only the outline (lamp -> tree)
    background_fraction: float = -1.0  # the same for the background entity; < 0 = cutoff_fraction
    cutoff_min: float = 0.5          # cells: bounds of every entity's cutoff
    cutoff_max: float = 8.0
    slack: int = 0                   # cells an outline may move: 0 = exact outlines
    strength: float = 1.0            # 0 = the input (after the shift), 1 = the generator's full result
    shift: bool = True               # move the clip's channel statistics to the world first (zero weights)
    entities: int = 0                # entities per window; 0 = automatic (the most persistent cut of the tree)
    max_entities: int = 12           # upper bound of the automatic cut
    min_cells: int = 12              # smaller entities are lifted into their parent in the tree
    border: int = 1                  # leave the encoder's padding ring out of the trees (v0.2's finding)
    window: int = 16                 # frames per space-time entity tree (v0.2's measured default)
    overlap: int = 4                 # frames neighbouring windows share; their entities are linked through them
    walk_steps: int = 24             # soft entity edges (random walk); 0 = hard
    temporal: float = 0.8            # entity memberships averaged along the optical flow
    frame_size: int = 0              # short side processed (px); 0 = the largest training scale (latents.scales)
    style_size: int = 256            # short side of the reference image(s): the world code needs statistics only
    colour: float = 0.0              # MKL colour finish toward the reference (0 = off, 1 = full)
    max_frames: int = 240
    workers: int = 1                 # processes building the windows' entity trees at once (the same labels for
                                     # any number); 0 = one per CPU core. Each holds one window's tree, ~0.8 GB at 480p


@dataclass
class Config(SharedConfig):
    latents: LatentCfg = field(default_factory=LatentCfg)
    entities: EntityCfg = field(default_factory=EntityCfg)
    generator: GeneratorCfg = field(default_factory=GeneratorCfg)
    critic: CriticCfg = field(default_factory=CriticCfg)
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
    if cfg.critic.sees not in ("latent", "detail"):
        raise ValueError(f"critic.sees must be 'latent' or 'detail', not {cfg.critic.sees!r}")
    return cfg
