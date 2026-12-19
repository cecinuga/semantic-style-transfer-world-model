"""Semantic STWM v1.1's configuration: the general sections (stwm_utils.config), plus the semantic ones.

    [latents]    the latent cache the semantic stage trains from (scales, video frames, flows, art folders)
    [entities]   the random entities training draws (how many, how smooth, cutoffs, shape slack)
    [generator]  G's size (widths and blocks per level) and its noise input
    [critic]     the conditional world critic (training only)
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
    art_dirs: list[str] = field(default_factory=lambda: ["datasets/train/styles"])  # one subfolder per category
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
    noise: int = 8                # channels of Gaussian noise at G's input: G draws one of many plausible details


@dataclass
class CriticCfg:
    widths: list[int] = field(default_factory=lambda: [128, 192])  # world critic, per level
    blocks: list[int] = field(default_factory=lambda: [2, 2])
    expand: int = 2


@dataclass
class SemanticCfg:
    steps: int = 50_000           # time per step: measure it with the first 100 steps (README, "Cost")
    batch: int = 16
    samples: int = 2              # samples of G per training item (different noise): the rebuild keeps the best
    lr_g: float = 2e-4
    lr_c: float = 2e-4
    beta1: float = 0.0            # StyleGAN2's Adam betas
    beta2: float = 0.99
    grad_clip: float = 10.0
    w_rec: float = 5.0            # best-of-samples rebuild of the content's own detail (the anchor)
    w_fit: float = 1.0            # the critic, shown the kept bands, takes G's detail for the image's real detail
    w_world: float = 1.0          # the critic, kept bands hidden, takes G's detail for real detail of another world
    w_code: float = 1.0           # code recovery, other image's world: the output's std half = the target's
    w_temporal: float = 1.0       # video: what changes between two frames, motion aside, is what changed in the input
    balance: float = 0.5          # the critic terms are re-weighted each step so that their gradient at G's last layer
                                  # is this times the anchor's (VQGAN's adaptive weight); 0 = fixed weights
    mismatch_world: float = 0.5   # critic negatives "real detail, wrong world" (only when the codes are far)
    mismatch_place: float = 0.5   # critic negatives "real detail of the same world, from elsewhere in the image"
    r1_gamma: float = 1.0         # R1 penalty on real latents (Mescheder et al., 2018)
    r1_every: int = 16            # lazy R1 (StyleGAN2): every n steps, scaled by n
    ema: float = 0.999            # moving average of G's weights, used for evaluation and saved for inference;
                                  # warmed up: decay (1 + step) / (10 + step) until it reaches this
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
    val_items: int = 64           # held-out content crops for the validation numbers (3 target worlds each)
    # Gates, measured on held-out crops with the moving average of G and fixed noise. First guesses, to be set
    # from runs: each is passed by a good sampler and failed by G at initialisation (tests/test_semantic.py).
    gate_realism: float = 0.5     # SWD(G's detail, real detail) / SWD(no detail, real detail), below this
    gate_fit: float = 0.9         # best-of-samples rebuild error / no-detail error at a cutoff of fit_sigma, below
    fit_sigma: float = 1.0        # cells: the cutoff of the "fits the shape" gate (detail mostly fixed by s)
    gate_world_effect: float = 0.05  # how much G's detail changes between worlds, above this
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
    shift: bool = True               # move the clip's channel statistics to the world first (zero weights)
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
    seed: int = 0                    # G's noise: drawn once per clip, carried along the motion; another seed
                                     # gives another plausible detail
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
    if cfg.semantic.samples < 1:
        raise ValueError("semantic.samples must be at least 1")
    if not 0 < cfg.entities.cutoff_min <= cfg.entities.cutoff_max:
        raise ValueError("entities.cutoff_min must be positive and at most entities.cutoff_max")
    if cfg.semantic.balance < 0:
        raise ValueError("semantic.balance must be 0 (fixed weights) or positive")
    return cfg
