"""The semantic stage: train the generator G (and, for training only, its critic), tracked live in MLflow.

One training item, with no labels and no pairs (design doc, "The v1.1 objective"):

    content crop z of image x; w = the world code of another crop of x; random entities with random cutoffs
    another image x2 (another world): its code w2, and a crop z2 of it

    in-world   z~ = shift(z -> w);  s = L z~;  d = z~ - s (the content's own detail)
               k samples d_j = project(s, G(s, w, n_j)) - s, each with its own noise n_j
    swap       z~2 = shift(z -> w2); s2 = L z~2; d_sw = project(s2, G(s2, w2, n_1)) - s2
    video      the next kept frame, with the entities and the noise carried along the flow

G's losses:

    anchor     min over j of |s + d_j - z~|  (best of k: one sample must land near the real detail; the others are
               free, so G is not pulled to the blurry average of all the fills a shape allows)
    fit        the critic, with the kept bands shown, takes (s, d_1, w) for real: G's detail fits the shape (one
               sample per item is enough: the samples are exchangeable, so any one estimates the same expectation)
    world      the critic, with the kept bands hidden, takes (d_sw, w2) for real detail of world w2
    code       the std half of world_code(s2 + d_sw) matches w2's (the mean half holds by construction)
    temporal   what changes between two neighbouring outputs, motion aside, is what changed between the inputs

One critic C(s, d, guide, w) learns the other side in two modes (docs: critics.py):

    shape shown    real (s, d, w)   fake (s, d_1, w)   wrong place (s, detail of another crop of x, w)
    shape hidden   real (0, L-detail of z2, w2)   fake (0, d_sw, w2)   wrong world (0, d, w2), if w and w2 are far

In both modes everything G cannot change (the kept bands, the entities) is the same for real and fake, so the game
has an equilibrium G can reach. The critic sees augmented inputs (ADA).

Checkpoints: checkpoints/semantic/<run id>/last.pt (everything, for resuming exactly) and checkpoints/semantic.pt
(what inference needs: encoder spec, latent statistics, decoder, the moving average of G, the trained cutoffs).
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from stwm_utils.data import to_uint8
from stwm_utils.decoder import CausalDecoder
from stwm_utils.encoders import LatentStats, build_encoder
from stwm_utils.metrics import sliced_w2
from stwm_utils.scripting import grid_image
from stwm_utils.tracking import MlflowSettings
from stwm_utils.training import begin_stage, describe_encoder, save_ckpt

from .augment import AdaptiveP, augment
from .critics import WorldCritic
from .generator import Generator
from .latents import CropSampler, build_bank, split
from .world import GUIDE_CHANNELS, carry, fixed_map, guide, lowpass, project, random_entities, shift, warp, world_code

NOTE = """The generator G learns to imagine, for any world, the detail that world would put inside a shape.
Each entity of a frame keeps its coarse latent bands (its outline exactly, its layout down to a cutoff
set by its size); G writes only the finer bands, conditioned on a world code (the mean and std of each
latent channel: it says what kind of world, never where things are) and on a noise map, so that it can
draw one of the many details a shape allows instead of their blurry average.

How it learns, with no labels and no pairs: inside each image, one of G's samples must land near the
image's own detail (best of k), and a critic shown the coarse bands must not tell G's detail from the
real one (does it fit the shape?). Across images, the same critic with the coarse bands hidden must not
tell G's detail for another world from real detail of that world (does it belong to the world?), and
the output's statistics must match the world code. Video frames add a temporal term with the noise
carried along the motion.

What to watch: realism falling below 1 (G's detail looks like real detail), the fit ratio falling
below 1 (it fits the shape), the world effect staying clearly above 0 (G listens to the world code),
the output moving toward the target world further than the shift alone, the drift of the kept bands
staying near what natural detail causes, and flicker on held-out video staying near the input's."""


# Channels-last (NHWC) for G, the critic and their inputs: their convolution stacks ran about 1.4 times faster
# per training step in it on a 4-core CPU (AGENTS.md, T2), with the same results to float32 rounding.
CL = torch.channels_last


# ---------------------------------------------------------------------------------------------- building blocks


def load_decoder(path: str | Path):
    """Encoder (frozen, rebuilt from its spec), latent statistics, decoder and the spec, from a checkpoint of the
    decoder stage or of the semantic stage."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    spec = ck["encoder_spec"]
    enc = build_encoder(**spec)
    stats = LatentStats.from_state(enc.info.channels, ck["stats"])
    dec = CausalDecoder(enc.info.channels, **ck["decoder_args"])
    dec.load_state_dict(ck["decoder"])
    return enc, stats, dec.eval(), spec, ck["decoder_args"]


def generator_args(cfg) -> dict:
    g = cfg.generator
    return dict(widths=list(g.widths), blocks=list(g.blocks), expand=g.expand, kernel=g.kernel,
                film_hidden=g.film_hidden, layer_scale=g.layer_scale, noise_channels=g.noise)


def critic_args(cfg) -> dict:
    c = cfg.critic
    return dict(widths=list(c.widths), blocks=list(c.blocks), expand=c.expand)


def critic_input(s: torch.Tensor | None, d: torch.Tensor, gd: torch.Tensor) -> torch.Tensor:
    """What the critic judges: kept bands s (None = hidden, zeros), detail d and the guide maps, stacked."""
    return torch.cat([torch.zeros_like(d) if s is None else s, d, gd], 1).contiguous(memory_format=CL)


def step_seed(seed: int, step: int) -> int:
    """The seed of the random draws of one training step (entities, noise, augmentation): a function of the run's
    seed and the step alone, so a resumed run draws exactly what the uninterrupted run would have."""
    return int(np.random.SeedSequence([seed, step]).generate_state(1, np.uint64)[0] >> 1)


def ema_decay(step: int, decay: float) -> float:
    """The decay of G's moving average at `step`: (1 + step) / (10 + step), capped at `decay` (the warm-up of
    TensorFlow's ExponentialMovingAverage). Without it the average of a short run is mostly G at initialisation
    (0.999^1500 = 0.22 of it after 1,500 steps), so its validation numbers describe weights G has left; with it the
    average covers about the last tenth of the steps until step 9,000, then the last 1/(1 - decay)."""
    return min(decay, (1 + step) / (10 + step))


def draw_entities(masks: np.ndarray, scale: int) -> np.ndarray:
    """Soft masks (K, h, w) float -> RGB uint8 (h scale, w scale, 3): each cell the mix of its entities' colours."""
    palette = np.array([[230, 159, 0], [86, 180, 233], [0, 158, 115], [240, 228, 66], [0, 114, 178],
                        [213, 94, 0], [204, 121, 167], [120, 120, 120]], np.float32)
    img = np.einsum("khw,kc->hwc", masks, palette[np.arange(len(masks)) % len(palette)])
    return np.repeat(np.repeat(img, scale, 0), scale, 1).clip(0, 255).astype(np.uint8)


class Step:
    """The forward passes one training item needs, shared by training and evaluation."""

    def __init__(self, G: Generator):
        self.G = G

    @staticmethod
    def kept(z: torch.Tensor, w_src: torch.Tensor, w_dst: torch.Tensor, masks: torch.Tensor,
             sigmas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Shift z to w_dst and keep each entity's coarse bands: (shifted, kept bands)."""
        zt = shift(z, w_src, w_dst)
        return zt, lowpass(zt, masks, sigmas)

    def write(self, s: torch.Tensor, w: torch.Tensor, masks: torch.Tensor, sigmas: torch.Tensor,
              fixed: torch.Tensor, noise: torch.Tensor | None) -> torch.Tensor:
        """G writes the detail on top of the kept bands s: the output latent."""
        g = self.G(s.contiguous(memory_format=CL), guide(masks, sigmas, fixed).contiguous(memory_format=CL), w,
                   noise)
        return project(s, g, masks, sigmas, fixed)

    def run(self, z: torch.Tensor, w_src: torch.Tensor, w_dst: torch.Tensor, masks: torch.Tensor,
            sigmas: torch.Tensor, fixed: torch.Tensor,
            noise: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shift z to w_dst, keep the coarse bands, let G write the rest. Returns (shifted, kept bands, output)."""
        zt, s = self.kept(z, w_src, w_dst, masks, sigmas)
        return zt, s, self.write(s, w_dst, masks, sigmas, fixed, noise)


def define_metrics(run, cfg) -> None:
    sc = cfg.semantic
    m = run.define_metric
    m("semantic/loss_g", "Generator loss", f"The sum G minimises: {sc.w_rec:g} anchor + a x ({sc.w_fit:g} fit + "
      f"{sc.w_world:g} world) + {sc.w_code:g} code recovery + {sc.w_temporal:g} temporal, a the critic terms' "
      "weight. Its adversarial parts "
      f"rise when the critic gets better, so read the parts, not the sum.", group="Generator")
    m("semantic/rec", "Anchor: best-of-samples rebuild error (L1)", f"With the image's own world code, the "
      f"distance from the real latent to the closest of G's {sc.samples} samples, in standardised units.",
      goal="min", group="Generator")
    m("semantic/fit", "Fit term", "softplus(-C(s, G's detail, w)), on G's first sample: low when the critic, "
      "shown the kept bands, takes G's detail for the image's real detail.", group="Generator")
    m("semantic/world", "World term", "softplus(-C(hidden, G's detail, w2)): low when the critic takes G's detail "
      "for another world's content for real detail of that world.", group="Generator")
    m("semantic/adv_weight", "Weight of the critic terms", f"The factor on {sc.w_fit:g} fit + {sc.w_world:g} world "
      f"that makes their gradient at G's last layer {sc.balance:g} times the anchor's (1 when semantic.balance = 0). "
      "High = the critic's verdicts are flat for G.", group="Generator")
    m("semantic/code", "Code recovery error", "Distance between the log std of the output's channels and the "
      "target world's. Low = G produces the target world's texture energy.", goal="min", group="Generator")
    m("semantic/temporal", "Temporal error", "Video only: what changes between two neighbouring outputs, motion "
      "aside, minus what changed between the inputs. Low = steady video.", goal="min", group="Generator")
    m("semantic/spread", "Spread of G's samples", "Mean distance between two samples (different noise) relative "
      "to the real detail's size: 0 = G ignores its noise.", group="Generator")
    m("critic/loss", "Critic loss", "Both modes + R1, what the critic minimises.", group="Critic")
    m("critic/real", "Critic on real detail (shape shown)", "Mean logit; with critic/fake it shows who is winning.",
      group="Critic")
    m("critic/fake", "Critic on G's detail (shape shown)", "", group="Critic")
    m("critic/place", "Critic on real detail from elsewhere in the image", "Should go negative: the critic checks "
      "that the detail fits the kept bands, not only that it is real.", group="Critic")
    m("critic/world_real", "Critic on real detail of the other world (shape hidden)", "", group="Critic")
    m("critic/world_fake", "Critic on G's detail for the other world (shape hidden)", "", group="Critic")
    m("critic/mismatch", "Critic on real detail with the wrong world code", "Should go negative: the critic checks "
      "that detail belongs to the given world.", group="Critic")
    m("critic/r1", "R1 penalty", "Gradient norm of the critic on real detail (keeps it smooth).", group="Critic")
    m("aug/p", "Augmentation probability", "ADA: rises while the critic is too sure of real detail (overfitting "
      "a small set), falls when it is not.", group="Critic")
    m("aug/r", "Critic's mean sign on real detail", f"ADA's overfitting signal r = E[sign C(real)], in [-1, 1]; "
      f"p moves to keep it near {sc.aug_target:g}.", group="Critic")
    m("latents/encoded", "Images and videos encoded", "Progress of the latent cache (skipped files count too).",
      group="System")
    m("val/realism", "Realism of G's detail", f"Sliced Wasserstein distance from G's detail to the real detail of "
      f"held-out crops, divided by the distance of no detail at all (1 at initialisation). Gate: below "
      f"{sc.gate_realism:g}.", goal="min", group="Validation")
    m("val/fit", "Fits the shape", f"Best-of-{sc.samples} rebuild error over the error of the kept bands alone, all "
      f"cutoffs at {sc.fit_sigma:g} cell(s), where the kept bands nearly fix the detail. A perfect sampler of "
      f"unpredictable detail would score about 1.4; real detail of another crop scores about 1.5. Gate: below "
      f"{sc.gate_fit:g}.", goal="min", group="Validation")
    m("val/rec_ratio", "Rebuild ratio, training cutoffs", "The same at the random training cutoffs. Not a gate: "
      "above a coarse cutoff the detail is not fixed by the shape, and a good sampler sits near 1 or above.",
      group="Validation")
    m("val/rho", "Correlation with the real detail", "Of G's first sample with the content's own detail.",
      group="Validation")
    m("val/energy", "Energy of G's detail", "Its size relative to the real detail's (1 = as loud as real detail).",
      group="Validation")
    m("val/spread", "Spread of G's samples, held out", "", group="Validation")
    m("val/world_effect", "World effect", f"How much G's detail changes when only the world code changes, relative "
      f"to the detail the low-pass removed. Near 0 = G ignores the world (it is 0 at initialisation). Gate: above "
      f"{sc.gate_world_effect:g}.", goal="max", group="Validation")
    m("val/moved", "Distance to the target world closed", "1 - sum SWD(output, target) / sum SWD(input, target) "
      "over the held-out pairs, on latent cells (sliced Wasserstein): how far the output moved toward the target "
      "world. Gate: above the shift alone.", goal="max", group="Validation")
    m("val/moved_shift", "Closed by the shift alone", "The same for the zero-weight channel shift, before G.",
      group="Validation")
    m("val/drift", "Drift of the kept bands", "How much G moved the coarse bands it should keep, relative to their "
      "size.", group="Validation")
    m("val/drift_identity", "Drift with the content's own detail", "The same for the content's own detail put "
      "back: the low-pass is not a projection (L - L^2 is not 0), so natural detail moves the kept bands this much.",
      group="Validation")
    m("val/drift_ratio", "Drift over natural drift", f"val/drift / val/drift_identity. Gate: below "
      f"{sc.gate_drift:g}.", goal="min", group="Validation")
    m("val/flicker", "Flicker, held-out video", f"Change between two neighbouring outputs, motion aside, over the "
      f"same change of the shifted input; noise carried along the flow. Gate: below {sc.gate_flicker:g}.",
      goal="min", group="Validation")
    m("val/code", "Code recovery error, held out", "", goal="min", group="Validation")
    m("optim/grad_norm_g", "Generator gradient norm", f"Before clipping at {sc.grad_clip:g}.", group="Optimisation")
    m("optim/grad_norm_c", "Critic gradient norm", "", group="Optimisation")
    m("speed/items_per_s", "Training throughput", "Training items per second.", goal="max", group="System",
      unit="items/s")


GATES = ("Realistic detail", "Fits the shape", "Listens to the world code", "Moves toward the target world",
         "Keeps the shape", "Steady on video")


def set_gates(run, sc, ev: dict | None = None) -> None:
    def gate(name, key, ok, threshold, description):
        if ev is None or key not in ev:
            run.set_gate(name, "pending", threshold=threshold, description=description)
        else:
            run.set_gate(name, "pass" if ok(ev[key]) else "fail", value=round(ev[key], 3), threshold=threshold,
                         description=description)

    gate(GATES[0], "val/realism", lambda v: v < sc.gate_realism, f"realism < {sc.gate_realism:g}",
         "G's detail is distributed like real detail (held-out crops, own world).")
    gate(GATES[1], "val/fit", lambda v: v < sc.gate_fit, f"fit < {sc.gate_fit:g}",
         f"At a {sc.fit_sigma:g}-cell cutoff, one of G's samples lands closer to the real detail than no detail.")
    gate(GATES[2], "val/world_effect", lambda v: v > sc.gate_world_effect, f"effect > {sc.gate_world_effect:g}",
         "Changing only the world code changes what G writes.")
    gate(GATES[3], "val/moved_gain", lambda v: v > 0, "closed > closed by the shift",
         "The output's latent cells move toward the target world further than the channel shift alone takes them.")
    gate(GATES[4], "val/drift_ratio", lambda v: v < sc.gate_drift, f"drift < {sc.gate_drift:g} x natural",
         "G moves the coarse bands no more than the content's own detail would.")
    gate(GATES[5], "val/flicker", lambda v: v < sc.gate_flicker, f"flicker < {sc.gate_flicker:g}",
         "On held-out video, G's output changes between frames about as much as the input does.")


# ---------------------------------------------------------------------------------------------- evaluation


class ValSet:
    """A fixed held-out set: content crops, a few target worlds, entities, noise, video pairs. Same every
    evaluation."""

    def __init__(self, sampler: CropSampler, cfg, n: int, n_worlds: int, noise_channels: int, device,
                 seed: int = 123):
        rng = np.random.default_rng(seed)
        gen = torch.Generator().manual_seed(seed)
        b = sampler.batch(rng, n)
        self.z, self.z_code = b["z"].to(device), b["z_code"].to(device)
        worlds = sampler.batch(rng, n_worlds)
        self.t, self.t_code = worlds["z2"].to(device), worlds["z2_code"].to(device)
        ec = cfg.entities
        h = w = self.z.shape[-1]
        self.masks, self.sigmas = random_entities(n, ec.k_max, h, w, ec.smooth, ec.temperature,
                                                  (ec.cutoff_min, ec.cutoff_max), gen, device)
        self.fixed = fixed_map(self.masks, 0)
        self.fit_sigmas = torch.full_like(self.sigmas, cfg.semantic.fit_sigma)
        k = max(2, cfg.semantic.samples)
        self.noise = torch.randn(k, n, noise_channels, h, w, generator=gen).to(device)
        # video pairs for the flicker number: their own crops (content from held-out videos only), entities, noise
        self.video = False
        if sampler.video_pairs:
            vs = copy.copy(sampler)
            vs.cvr = 1.0
            pb = vs.batch(rng, n)
            sel = pb["has_next"] > 0
            self.video = bool(sel.any())
        if self.video:
            m = int(sel.sum())
            self.pz, self.z_next = pb["z"][sel].to(device), pb["z_next"][sel].to(device)
            self.back, self.valid = pb["back"][sel].to(device), pb["valid"][sel].to(device)
            self.pmasks, self.psigmas = random_entities(m, ec.k_max, h, w, ec.smooth, ec.temperature,
                                                        (ec.cutoff_min, ec.cutoff_max), gen, device)
            m_n = warp(self.pmasks, self.back)
            self.masks_next = m_n / m_n.sum(1, keepdim=True).clamp_min(1e-6)
            self.pnoise = torch.randn(m, noise_channels, h, w, generator=gen).to(device)


def _swd(a: torch.Tensor, b: torch.Tensor, seed: int = 0) -> float:
    """Sliced W2 between the cells of two latent stacks (N, C, h, w)."""
    return sliced_w2(a.permute(0, 2, 3, 1).reshape(-1, a.shape[1]).cpu().numpy(),
                     b.permute(0, 2, 3, 1).reshape(-1, b.shape[1]).cpu().numpy(), n_dir=64, seed=seed)


@torch.no_grad()
def evaluate(G: Generator, val: ValSet, samples: int = 2) -> tuple[dict[str, float], dict]:
    """The validation numbers (see define_metrics) of G on the held-out set, with its fixed noise."""
    step = Step(G)
    G.eval()
    k = max(2, samples)  # at least two, for the spread
    n, C = val.z.shape[0], val.z.shape[1]
    w_src, w_own = world_code(val.z), world_code(val.z_code)
    ev: dict[str, float] = {}

    def best_of(sigmas):
        zt, s = step.kept(val.z, w_src, w_own, val.masks, sigmas)
        outs = [step.write(s, w_own, val.masks, sigmas, val.fixed, val.noise[j]) for j in range(k)]
        err = torch.stack([(o - zt).abs().mean((1, 2, 3)) for o in outs[:samples]])  # (samples, n)
        ratio = float(err.min(0).values.sum() / (s - zt).abs().mean((1, 2, 3)).sum().clamp_min(1e-8))
        return zt, s, outs, ratio

    zt, s, outs, ev["val/rec_ratio"] = best_of(val.sigmas)
    _, _, _, ev["val/fit"] = best_of(val.fit_sigmas)
    d_true, d_gen = zt - s, outs[0] - s
    ev["val/realism"] = _swd(d_gen, d_true) / max(_swd(torch.zeros_like(d_true), d_true), 1e-8)
    ev["val/rho"] = float((d_gen * d_true).sum() / (d_gen.norm() * d_true.norm()).clamp_min(1e-8))
    ev["val/energy"] = float(d_gen.norm() / d_true.norm().clamp_min(1e-8))
    size = d_true.abs().mean().clamp_min(1e-8)
    ev["val/spread"] = float((outs[0] - outs[1]).abs().mean() / size)

    details, drift, drift_id, code, swaps = [], [], [], [], []
    d_in, d_out, d_shift = [], [], []  # sliced W2 to the target world: input, output, shift only
    flick_out, flick_in = 0.0, 0.0
    for t in range(val.t.shape[0]):
        w2 = world_code(val.t_code[t:t + 1]).expand(n, -1)
        zt2, s2, out2 = step.run(val.z, w_src, w2, val.masks, val.sigmas, val.fixed, val.noise[0])
        details.append(out2 - s2)
        swaps.append(out2)
        tgt = val.t[t].flatten(1).T.cpu().numpy()
        for i in range(n):
            for dist, x in ((d_in, val.z[i]), (d_out, out2[i]), (d_shift, zt2[i])):
                dist.append(sliced_w2(x.flatten(1).T.cpu().numpy(), tgt, n_dir=32, seed=i))
        ls = lowpass(s2, val.masks, val.sigmas)
        lo = lowpass(out2, val.masks, val.sigmas)
        ref = (ls - ls.mean((2, 3), keepdim=True)).norm()
        drift.append(float((lo - ls).norm() / ref.clamp_min(1e-8)))
        # the same for the output zt2, all of the content's own detail put back: the drift natural detail brings
        drift_id.append(float((lowpass(zt2, val.masks, val.sigmas) - ls).norm() / ref.clamp_min(1e-8)))
        code.append(float((world_code(out2)[:, C:] - w2[:, C:]).abs().mean()))
        if val.video:
            # two neighbouring frames of a held-out video, one clip code, entities and noise carried along the flow
            pw, w2p = world_code(val.pz), w2[:1].expand(val.pz.shape[0], -1)
            zt_a, _, out_a = step.run(val.pz, pw, w2p, val.pmasks, val.psigmas, fixed_map(val.pmasks, 0), val.pnoise)
            zt_b, _, out_b = step.run(val.z_next, pw, w2p, val.masks_next, val.psigmas, fixed_map(val.masks_next, 0),
                                      carry(val.pnoise, val.back))
            flick_out += float((val.valid * (out_b - warp(out_a, val.back)).abs()).sum())
            flick_in += float((val.valid * (zt_b - warp(zt_a, val.back)).abs()).sum())
    # relative to the detail the low-pass removed (a fixed yardstick): a G that writes almost nothing has almost
    # no effect, however differently it writes it for each world
    pairs = [(details[a] - details[b]).abs().mean() for a in range(len(details)) for b in range(a + 1, len(details))]
    ev["val/world_effect"] = float(torch.stack(pairs).mean() / size) if pairs else 0.0
    # ratios of sums, not means of ratios: a content crop that already sits in the target world (distance near 0)
    # would otherwise dominate the average
    ev["val/moved"] = 1 - float(np.sum(d_out) / max(np.sum(d_in), 1e-8))
    ev["val/moved_shift"] = 1 - float(np.sum(d_shift) / max(np.sum(d_in), 1e-8))
    ev["val/moved_gain"] = ev["val/moved"] - ev["val/moved_shift"]
    ev["val/drift"], ev["val/code"] = float(np.mean(drift)), float(np.mean(code))
    ev["val/drift_identity"] = float(np.mean(drift_id))
    ev["val/drift_ratio"] = ev["val/drift"] / max(ev["val/drift_identity"], 1e-8)
    if val.video and flick_in > 0:
        ev["val/flicker"] = flick_out / flick_in
    G.train()
    return ev, {"own": outs[:2], "outs": swaps}


@torch.no_grad()
def preview(D: CausalDecoder, val: ValSet, pics: dict, rows: int = 4) -> np.ndarray:
    """Rows: held-out content items. Columns: input, its entities, two samples with its own world (different
    noise), then for each target world: a crop of that world, and the content moved into it. All decoded by the
    frozen decoder."""
    def dec(z):
        return to_uint8(D(z).clamp(0, 1))

    n = min(rows, val.z.shape[0])
    inp, own = dec(val.z[:n]), [dec(o[:n]) for o in pics["own"]]
    worlds = dec(val.t)
    swaps = [dec(o[:n]) for o in pics["outs"]]
    scale = inp.shape[1] // val.z.shape[-2]
    grid = []
    for i in range(n):
        row = [inp[i], draw_entities(val.masks[i].cpu().numpy(), scale)] + [o[i] for o in own]
        for k in range(len(swaps)):
            row += [worlds[k], swaps[k][i]]
        grid.append(row)
    return grid_image(grid)


# ---------------------------------------------------------------------------------------------- training


def _requires_grad(module: torch.nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


def _mean_where(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    return (keep * x).sum() / keep.sum().clamp_min(1.0)


def adaptive_weight(anchor: torch.Tensor, adv: torch.Tensor, param: torch.Tensor, balance: float,
                    cap: float = 1e4) -> torch.Tensor:
    """The weight that makes `adv`'s gradient at `param` `balance` times as large as `anchor`'s (VQGAN's adaptive
    weight, Esser et al., 2021, taken at G's last layer). The critic's push on G then follows the anchor's size,
    not the critic's margin, which grows as the critic wins. Detached: a weight, not a term to optimise."""
    g_anchor, = torch.autograd.grad(anchor, param, retain_graph=True)
    g_adv, = torch.autograd.grad(adv, param, retain_graph=True)
    return (balance * g_anchor.norm() / g_adv.norm().clamp_min(1e-8)).clamp(max=cap).detach()


def train_semantic(cfg, decoder_ckpt: str = "checkpoints/decoder.pt", resume: str | None = None,
                   mlflow: MlflowSettings | None = None) -> Path:
    """Stage 'semantic': encode the training images once, then train G against the critic. Resumes from a last.pt
    checkpoint if given, exactly where the run stopped (same batches, same random draws). With `mlflow`
    (configs/mlflow.yaml) the run is tracked in MLflow (stwm_utils/tracking.py); None = no tracking, events on the
    console. Returns the path of the inference checkpoint (checkpoints/semantic.pt)."""
    sc, ec = cfg.semantic, cfg.entities
    device, ck, run = begin_stage(cfg, "semantic", "Train the semantic generator G (semantic STWM v1.1).",
                                  resume, mlflow)
    if ck and "patch_critic" in ck:
        raise ValueError(f"{resume} is a v1.0 run (patch critic, no noise): v1.1 cannot resume it, start a new run")
    with run:
        run.note("What this stage does", NOTE)
        run.add_stage("latents", "Encode the images once", "Every image and kept video frame through the frozen "
                      "encoder, at each scale, cached as float16 latents (skipped when already cached).")
        run.add_stage("semantic", "Train G", "Best-of-samples anchor, the critic with the shape shown (fit) and "
                      "hidden (world), code recovery, temporal steadiness.", total_steps=sc.steps)
        define_metrics(run, cfg)

        src = resume if ck else decoder_ckpt
        E, stats, D, spec, dargs = load_decoder(src)
        E, stats, D = E.to(device).eval(), stats.to(device), D.to(device).eval()
        _requires_grad(D, False)
        describe_encoder(run, E)
        run.add_model("D decoder", D, trainable=False, role="decoder", source=f"decoder checkpoint ({src})",
                      description="The causal decoder trained by the decoder stage; frozen here, used for pictures.")

        run.start_stage("latents")
        bank = build_bank(E, stats, spec, cfg, device, log=run.event,
                          progress=lambda d, t: run.log({"latents/encoded": d}, step=d))
        tr, va = split(bank, cfg.latents.val_share, cfg.data.val_videos, cfg.run.seed)
        run.event(f"{bank.summary()}; {len(tr)} training and {len(va)} held-out latents. Cache: {bank.root}")
        run.end_stage("latents")

        S = cfg.data.crop // E.info.stride
        temporal = sc.w_temporal > 0 and cfg.latents.flows
        mk = lambda idx, video: CropSampler(bank, idx, S, sc.content_video_ratio, sc.target_art_ratio,  # noqa: E731
                                            video)
        train_s = mk(tr, temporal)
        gargs, wargs = generator_args(cfg), critic_args(cfg)
        val = ValSet(mk(va, cfg.latents.flows) if va else train_s, cfg, sc.val_items, 3, gargs["noise_channels"],
                     device)

        C, K = E.info.channels, sc.samples
        G = Generator(C, 2 * C, **gargs).to(device, memory_format=CL)
        G_ema = copy.deepcopy(G).eval()
        _requires_grad(G_ema, False)
        Cw = WorldCritic(2 * C + GUIDE_CHANNELS, 2 * C, **wargs).to(device, memory_format=CL)
        run.add_model("G generator", G, role="semantic generator", source="trained in this run",
                      description=f"FiLM ConvNeXt blocks {gargs['blocks']} at widths {gargs['widths']}, "
                                  f"{gargs['noise_channels']} noise channels at its input; receptive field "
                                  f"{G.receptive_field()} cells. Writes only detail finer than each entity's cutoff.")
        run.add_model("C critic", Cw, role="training only", source="trained in this run",
                      description="Conditional projection critic: is this detail real for these kept bands (or with "
                                  "them hidden) and this world?")
        run.add_model("World code, shift, low-pass", 0, trainable=False, role="zero-weight steps",
                      source="closed form", description="Channel mean and std of the reference; AdaIN shift; "
                      "normalised convolution inside each entity.")

        betas = (float(sc.beta1), float(sc.beta2))
        fused = device.type in ("cpu", "cuda", "mps")  # one kernel for all parameters (AGENTS.md, O3)
        opt_g = torch.optim.Adam(G.parameters(), lr=sc.lr_g, betas=betas, fused=fused)
        opt_c = torch.optim.Adam(Cw.parameters(), lr=sc.lr_c, betas=betas, fused=fused)
        ada = AdaptiveP(sc.aug_p, sc.aug_target, sc.aug_speed)
        start = 0
        if ck:
            G.load_state_dict(ck["generator"])
            G_ema.load_state_dict(ck["generator_ema"])
            Cw.load_state_dict(ck["world_critic"])
            opt_g.load_state_dict(ck["opt_g"])
            opt_c.load_state_dict(ck["opt_c"])
            ada.load_state_dict(ck["ada"])
            start = ck["step"]
            run.event(f"Resumed from {resume} at step {start}.")

        ck_dir = Path(cfg.run.ckpt_dir) / "semantic" / run.id
        infer_path = Path(cfg.run.ckpt_dir) / "semantic.pt"

        def inference_payload(step: int) -> dict:
            return dict(kind="semantic", version="1.1", step=step, run_id=run.id, config=cfg.to_dict(),
                        encoder_spec=spec, stats=stats.state_dict(), decoder=D.state_dict(), decoder_args=dargs,
                        generator=G_ema.state_dict(), generator_args=gargs, code_dim=2 * C,
                        scales=list(cfg.latents.scales), crop=cfg.data.crop,
                        cutoff_range=[ec.cutoff_min, ec.cutoff_max])

        def full_payload(step: int) -> dict:
            p = inference_payload(step)
            p.update(generator_ema=G_ema.state_dict(), generator=G.state_dict(), world_critic=Cw.state_dict(),
                     world_critic_args=wargs, opt_g=opt_g.state_dict(), opt_c=opt_c.state_dict(),
                     ada=ada.state_dict())
            return p

        set_gates(run, sc)
        stream = train_s.stream(sc.batch, cfg.run.seed, start)
        gen = torch.Generator()
        step_fn = Step(G)
        aug = lambda x: augment(x, ada.p, sc.aug_shift, sc.aug_cutout, gen)  # noqa: E731
        run.start_stage("semantic", total_steps=sc.steps)
        t_last, items = time.time(), 0
        r_t: float | None = None  # ADA's r from the last update of p, until it is logged
        for step in range(start, sc.steps):
            gen.manual_seed(step_seed(cfg.run.seed, step))
            b = {k: v.to(device) for k, v in next(stream).items()}
            b = {k: v.contiguous(memory_format=CL) if v.dim() == 4 else v for k, v in b.items()}
            z, B = b["z"], b["z"].shape[0]
            w_src, w_own, w2 = world_code(z), world_code(b["z_code"]), world_code(b["z2_code"])
            masks, sigmas = random_entities(B, ec.k_max, S, S, ec.smooth, ec.temperature,
                                            (ec.cutoff_min, ec.cutoff_max), gen, device)
            slack = torch.randint(1, ec.slack_max + 1, (B,), generator=gen) if ec.slack_max > 0 else torch.zeros(B)
            slack = torch.where(torch.rand(B, generator=gen) < ec.p_slack, slack, torch.zeros_like(slack))
            slack = slack.long().to(device)
            fixed = fixed_map(masks, slack)
            gd = guide(masks, sigmas, fixed)
            noise = G.noise(K * B, S, S, gen, device).view(K, B, -1, S, S)

            # ---- generator step: k samples in the image's own world, the swap to the other world and the next frame
            # in one batched pass through G (each item is independent in G, so this is the same as separate passes,
            # and faster on small crops)
            _requires_grad(Cw, False)
            zt, s = step_fn.kept(z, w_src, w_own, masks, sigmas)
            zt2, s2 = step_fn.kept(z, w_src, w2, masks, sigmas)
            parts = [(s, w_own, masks, sigmas, fixed, noise[j]) for j in range(K)]
            parts.append((s2, w2, masks, sigmas, fixed, noise[0]))
            sel = b["has_next"] > 0
            use_next = temporal and bool(sel.any())
            if use_next:
                bk, vd = b["back"][sel], b["valid"][sel]
                m_n = warp(masks[sel], bk)
                m_n = m_n / m_n.sum(1, keepdim=True).clamp_min(1e-6)
                zt_n, s_n = step_fn.kept(b["z_next"][sel], w_src[sel], w2[sel], m_n, sigmas[sel])
                parts.append((s_n, w2[sel], m_n, sigmas[sel], fixed_map(m_n, slack[sel]), carry(noise[0][sel], bk)))
            out_all = step_fn.write(*(torch.cat(x) for x in zip(*parts)))
            outs = out_all.split([len(p[0]) for p in parts])
            own, out_sw = outs[:K], outs[K]
            d_true = zt - s
            l_rec = torch.stack([(o - zt).abs().mean((1, 2, 3)) for o in own]).min(0).values.mean()
            d_own = own[0] - s
            adv = Cw(aug(torch.cat([critic_input(s, d_own, gd), critic_input(None, out_sw - s2, gd)])),
                     torch.cat([w_own, w2]))
            l_fit, l_world = (F.softplus(-a).mean() for a in adv.split(B))
            l_code = (world_code(out_sw)[:, C:] - w2[:, C:]).abs().mean()
            l_temp = z.new_zeros(())
            if use_next:
                d_out = outs[K + 1] - warp(out_sw[sel], bk)
                d_in = zt_n - warp(zt2[sel], bk)
                l_temp = (vd * (d_out - d_in).abs()).sum() / (vd.sum() * C).clamp_min(1.0)
            l_adv = sc.w_fit * l_fit + sc.w_world * l_world
            lam = z.new_ones(())
            if sc.balance > 0 and (sc.w_fit > 0 or sc.w_world > 0):
                lam = adaptive_weight(sc.w_rec * l_rec, l_adv, G.head[1].weight, sc.balance)
            loss_g = sc.w_rec * l_rec + lam * l_adv + sc.w_code * l_code + sc.w_temporal * l_temp
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            gn_g = torch.nn.utils.clip_grad_norm_(G.parameters(), sc.grad_clip)
            opt_g.step()
            with torch.no_grad():
                keep = ema_decay(step, sc.ema)
                for pe, p in zip(G_ema.parameters(), G.parameters()):
                    pe.lerp_(p, 1 - keep)
                for be, bb in zip(G_ema.buffers(), G.buffers()):
                    be.copy_(bb)

            # ---- critic step: both modes in one pass. Shape shown: real detail, G's first sample, real detail from
            # elsewhere in the image. Shape hidden: real detail of the other world (same entities), G's detail for
            # it, the content's real detail with the other world's code.
            _requires_grad(Cw, True)
            d_place = b["z_code"] - lowpass(b["z_code"], masks, sigmas)
            d_other = b["z2"] - lowpass(b["z2"], masks, sigmas)
            shown = critic_input(s.repeat(3, 1, 1, 1), torch.cat([d_true, d_own.detach(), d_place]),
                                 gd.repeat(3, 1, 1, 1))
            hidden = critic_input(None, torch.cat([d_other, (out_sw - s2).detach(), d_true]), gd.repeat(3, 1, 1, 1))
            logits = Cw(aug(torch.cat([shown, hidden])), torch.cat([w_own.repeat(3, 1), w2.repeat(3, 1)]))
            c_real, c_fake, c_place, c_wreal, c_wfake, c_mis = logits.split(B)
            ada.observe(torch.cat([c_real, c_wreal]))
            far = ((w_own - w2).norm(dim=1) > (w_own - w2).norm(dim=1).median()).float()
            away = (b["away"] >= 2).float()
            loss_c = (F.softplus(-c_real).mean() + F.softplus(c_fake).mean()
                      + F.softplus(-c_wreal).mean() + F.softplus(c_wfake).mean()
                      + sc.mismatch_place * _mean_where(F.softplus(c_place), away)
                      + sc.mismatch_world * _mean_where(F.softplus(c_mis), far))
            r1 = z.new_zeros(())
            if sc.r1_gamma > 0 and step % sc.r1_every == 0:
                x = torch.cat([d_true, d_other]).detach().requires_grad_(True)
                inp = torch.cat([critic_input(s, x[:B], gd), critic_input(None, x[B:], gd)])
                gr, = torch.autograd.grad(Cw(inp, torch.cat([w_own, w2])).sum(), x, create_graph=True)
                r1 = gr.square().sum((1, 2, 3)).mean()
                loss_c = loss_c + 0.5 * sc.r1_gamma * sc.r1_every * r1
            opt_c.zero_grad(set_to_none=True)
            loss_c.backward()
            gn_c = torch.nn.utils.clip_grad_norm_(Cw.parameters(), sc.grad_clip)
            opt_c.step()
            if (step + 1) % sc.aug_every == 0:
                r_t = ada.update()
            items += B

            if step % sc.log_every == 0 or step == sc.steps - 1:
                now = time.time()
                vals = {"semantic/loss_g": loss_g.item(), "semantic/rec": l_rec.item(),
                        "semantic/fit": l_fit.item(), "semantic/world": l_world.item(),
                        "semantic/code": l_code.item(), "semantic/adv_weight": lam.item(),
                        "critic/loss": loss_c.item(),
                        "critic/real": c_real.mean().item(), "critic/fake": c_fake.mean().item(),
                        "critic/place": c_place.mean().item(), "critic/world_real": c_wreal.mean().item(),
                        "critic/world_fake": c_wfake.mean().item(), "critic/mismatch": c_mis.mean().item(),
                        "aug/p": ada.p, "optim/grad_norm_g": gn_g.item(), "optim/grad_norm_c": gn_c.item()}
                if K > 1:
                    vals["semantic/spread"] = ((own[0] - own[1]).abs().mean()
                                               / d_true.abs().mean().clamp_min(1e-8)).item()
                if use_next:
                    vals["semantic/temporal"] = l_temp.item()
                if r1.item() > 0:
                    vals["critic/r1"] = r1.item()
                if r_t is not None and math.isfinite(r_t):
                    vals["aug/r"] = r_t
                r_t = None
                if now > t_last:
                    vals["speed/items_per_s"] = items / (now - t_last)
                t_last, items = now, 0
                run.log(vals, step=step)
                if not math.isfinite(loss_g.item()) or not math.isfinite(loss_c.item()):
                    raise FloatingPointError(f"loss is not finite at step {step}")

            last = step == sc.steps - 1
            if step % sc.eval_every == 0 or last:
                ev, pics = evaluate(G_ema, val, K)
                run.log(ev, step=step)
                set_gates(run, sc, ev)
                save_ckpt(infer_path, inference_payload(step + 1))
                if step % sc.sample_every == 0 or last:
                    run.log_image("Semantic transfer", preview(D, val, pics), step=step,
                                  caption="Rows: held-out content. Columns: input, its random entities, two samples "
                                          "with its own world code (different noise), then for each of 3 held-out "
                                          "worlds: a crop of that world and the content moved into it. Decoded by "
                                          "the frozen decoder, no colour finish.")
            if (step + 1) % sc.ckpt_every == 0 or last:
                save_ckpt(ck_dir / "last.pt", full_payload(step + 1))
        run.end_stage("semantic")
        run.event(f"Inference checkpoint: {infer_path}; resume from {ck_dir / 'last.pt'}.")
    return infer_path
