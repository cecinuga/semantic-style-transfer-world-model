"""The semantic stage: train the generator G, tracked live in MLflow. One network, no critic.

One training item, with no labels and no pairs (docs/version-1.2.md, "How it learns"):

    a crop z of an image x; another crop z_c of x, cut elsewhere, gives its world: code w and textures t_1 .. t_k
    random entities with random cutoffs

    z~ = shift(z -> w);  s = L z~;  m, a = G(s, w);  x_j = project(s, m + a t_j)

    loss = energy score of the k samples x_j against the real latent z~ (scores.py)

That is the only loss. It is lowest only when G samples the true distribution of the detail given the shape and the
world, so neither a blur nor a collapse pays. It never sees a transfer: at inference the same G gets kept bands moved to
another world by a closed-form transport (world.transport), and that world's code and texture. What makes this work is
that nothing about the world is learned (the transport sets the kept bands' statistics, the texture carries its cells
and its grain), so G is left with the part that is the same task in every world. Two terms that did look at the transfer
or at video were tried and dropped: they doubled the time of a step, cost some of the fit and brought the transfer no
closer to its target (docs/version-1.2.md, "What was tried and dropped").

G starts from an answer that is already good (kept bands + full-strength texture), and every number of that start
is logged beside G's: G is worth its weights only where it does better.

Checkpoints: checkpoints/semantic/<run id>/last.pt (everything, for resuming exactly) and checkpoints/semantic.pt
(what inference needs: encoder spec, latent statistics, decoder, the moving average of G, the trained cutoffs).
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from stwm_utils.data import IMAGE_EXTS, VIDEO_EXTS, list_files, to_uint8
from stwm_utils.decoder import CausalDecoder
from stwm_utils.encoders import LatentStats, build_encoder
from stwm_utils.scripting import grid_image
from stwm_utils.tracking import MlflowSettings
from stwm_utils.training import begin_stage, cosine_lr, describe_encoder, save_ckpt

from .generator import Generator
from .latents import CropSampler, build_bank, split
from .scores import energy_distance, energy_score, patch_norm
from .world import (carry, crop_correlation, fill, fixed_map, guide, lowpass, random_entities, shift, transport, warp,
                    world_code, world_texture)

NOTE = """The generator G learns to imagine, for any world, the detail that world would put inside a shape.
Each entity of a frame keeps its coarse latent bands (its outline exactly, its layout down to a cutoff
set by its size). The finer bands start from an answer that needs no training: a random texture made
of small pieces of the target world, with its colours, correlations and grain. G reads the kept bands
and a world code (the mean and std of each latent channel: it says what kind of world, never where
things are) and writes two maps: the detail that follows from the shape, and how much of the texture
to leave where the shape decides nothing.

How it learns, with no labels, no pairs and no critic: inside each image, a few samples of G are scored
against the image's own detail with an energy score, which only a G that samples the true
distribution can minimise. That is the only loss; moving content into another world is never trained,
only measured, on held-out images and worlds.

What to watch: the score at a 1-cell cutoff falling below the texture's own (G reads the shape), the
calibration staying near 1 (its samples differ as much as they should), the held-out worlds being
recognised more often than after the shift alone, the output moving toward the target world further
than the shift, the drift of the kept bands staying near what natural detail causes, and flicker on
held-out video staying near the input's."""


# Channels-last (NHWC) for G and its inputs: its convolution stack ran about 1.4 times faster per training step in it
# on a 4-core CPU (AGENTS.md, T2), with the same results to float32 rounding.
CL = torch.channels_last

VERSION = "1.2"  # of the checkpoint format: a run resumes only from its own version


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
                film_hidden=g.film_hidden, layer_scale=g.layer_scale)


def step_seed(seed: int, step: int) -> int:
    """The seed of the random draws of one training step (entities, textures): a function of the run's seed and the
    step alone, so a resumed run draws exactly what the uninterrupted run would have."""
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
        """Shift z to w_dst (AdaIN) and keep each entity's coarse bands: (shifted, kept bands)."""
        zt = shift(z, w_src, w_dst)
        return zt, lowpass(zt, masks, sigmas)

    def write(self, s: torch.Tensor, w: torch.Tensor, masks: torch.Tensor, sigmas: torch.Tensor, fixed: torch.Tensor,
              textures: torch.Tensor) -> torch.Tensor:
        """One pass of G on the kept bands s (B, C, h, w), then one output for each of the k textures (k, B, C, h, w):
        (k, B, C, h, w)."""
        mean, gain = self.G(s.contiguous(memory_format=CL),
                            guide(masks, sigmas, fixed).contiguous(memory_format=CL), w)
        return self.fill_each(textures, s, mean, gain, masks, sigmas, fixed)

    @staticmethod
    def fill_each(textures: torch.Tensor, *maps: torch.Tensor) -> torch.Tensor:
        """world.fill for each of the k textures (k, B, C, h, w) over the same maps (s, mean, gain, masks, sigmas,
        fixed), in one batch: (k, B, C, h, w)."""
        k = len(textures)
        s, mean, gain, *geo = (m.repeat(k, *[1] * (m.dim() - 1)) for m in maps)
        return fill(s, mean, gain, textures.flatten(0, 1), *geo).view_as(textures)


def define_metrics(run, cfg) -> None:
    sc = cfg.semantic
    m = run.define_metric
    m("semantic/loss_g", "Energy score (the loss)", f"In the image's own world: how far G's {sc.samples} samples are "
      "from the real latent, minus half of how far they are from each other. Lowest when G samples the true "
      "distribution; a fixed distance, so it can be read as progress.", goal="min", group="Generator")
    m("latents/encoded", "Images and videos encoded", "Progress of the latent cache (skipped files count too).",
      group="System")
    for p, where in (("val", "Validation"), ("test", "Test")):
        m(f"{p}/fit", "Fits the shape", f"Energy score over the score of writing nothing, all cutoffs at "
          f"{sc.fit_sigma:g} cell(s), where the kept bands decide much of the detail. An honest sampler that ignores "
          f"the shape gets about 0.71; the texture alone is {p}/ref_fit. Gate: below {sc.gate_fit:g}.", goal="min",
          group=where)
        m(f"{p}/score", "Energy score, training cutoffs", "The same at the random training cutoffs (0.5 to 8 cells by "
          "default), where less of the detail is decided by the shape.", goal="min", group=where)
        m(f"{p}/calibration", "Calibration (spread over error)", "Mean distance between two samples of G over the mean "
          "distance from a sample to the truth. 1 = the samples are spread exactly as they should be, 0 = G gives one "
          f"answer. Gate: {sc.gate_calibration:g} to {1 / sc.gate_calibration:g}.", group=where)
        m(f"{p}/rho", "Correlation with the real detail", "Of G's prediction (the mean of its samples) with the "
          "content's own detail.", goal="max", group=where)
        m(f"{p}/energy", "Energy of G's detail", "One sample's size relative to the real detail's (1 = as loud).",
          group=where)
        m(f"{p}/realism", "Realism of G's detail", "Own world: energy distance from G's detail to the real detail over "
          f"that of no detail (0 = the same distribution of patches). Gate: below {sc.gate_realism:g}.", goal="min",
          group=where)
        m(f"{p}/world", "Distance to the target world's detail", "Swap: the same distance from G's detail to the real "
          "detail of the target world, over that of no detail.", goal="min", group=where)
        m(f"{p}/recognised", "Target world recognised", "Swap: how often G's detail is closer to real detail of its "
          "target world than to that of any other held-out world. Gate: more often than after the channel shift alone "
          f"({p}/ref_recognised_shift).", goal="max", group=where)
        m(f"{p}/moved", "Distance to the target world closed", "1 - sum SWD(output, target) / sum SWD(input, target) "
          "over the held-out pairs, on latent cells (sliced Wasserstein).", goal="max", group=where)
        m(f"{p}/moved_share", "Share of the way to the target world", f"0 = as close as the channel shift alone "
          f"({p}/ref_moved_shift), 1 = as close as real detail of the target crop on the same kept bands "
          f"({p}/ref_moved_real). Gate: above {sc.gate_moved:g}. The transport alone ({p}/ref_moved_transport) also "
          "gets far: this checks that G does not lose the world, not that what it draws means something.", goal="max",
          group=where)
        m(f"{p}/drift_ratio", "Drift over natural drift", "Swap: how much G moved the coarse bands it should keep, "
          "over how much the content's own detail, put back, moves them (the low-pass is not a projection, so natural "
          f"detail moves them too). Gate: below {sc.gate_drift:g}.", goal="min", group=where)
        m(f"{p}/flicker", "Flicker, held-out video", "Change between two neighbouring outputs, motion aside, over the "
          f"same change of the shifted input. Gate: below {sc.gate_flicker:g}.", goal="min", group=where)
        for key, what in (("fit", "fit of the texture alone"), ("score", "score of the texture alone"),
                          ("moved_shift", "distance closed by the channel shift alone"),
                          ("moved_transport", "distance closed by the transport alone (the content's own detail)"),
                          ("moved_texture", "distance closed by kept bands + texture"),
                          ("moved_real", "distance closed by kept bands + real detail of the target crop"),
                          ("recognised_shift", "recognised after the shift alone (the content's own detail)"),
                          ("recognised_transport", "recognised after the transport alone (the same)"),
                          ("recognised_texture", "recognised from the texture alone"),
                          ("recognised_real", "recognised from real detail of another crop of the world")):
            m(f"{p}/ref_{key}", f"Reference: {what}", "A line to read G's number against: no training in it, so it is "
              "measured once.", group=where)
    m("optim/grad_norm_g", "Generator gradient norm", f"Before clipping at {sc.grad_clip:g}.", group="Optimisation")
    m("optim/lr", "Learning rate", f"Linear warm-up over {sc.warmup} steps, then cosine decay to {sc.lr_floor:g} of "
      "the peak.", group="Optimisation")
    m("speed/items_per_s", "Training throughput", "Training items per second.", goal="max", group="System",
      unit="items/s")


GATES = ("Fits the shape", "Samples, not averages", "Realistic detail", "Target world recognised",
         "Reaches the target world", "Keeps the shape", "Steady on video")


def set_gates(run, sc, ev: dict | None = None) -> None:
    def gate(name, key, ok, threshold, description):
        if ev is None or key not in ev:
            run.set_gate(name, "pending", threshold=threshold, description=description)
        else:
            run.set_gate(name, "pass" if ok(ev[key]) else "fail", value=round(ev[key], 3), threshold=threshold,
                         description=description)

    c = sc.gate_calibration
    gate(GATES[0], "fit", lambda v: v < sc.gate_fit, f"fit < {sc.gate_fit:g}",
         f"At a {sc.fit_sigma:g}-cell cutoff G's samples score better than any detail that ignores the shape.")
    gate(GATES[1], "calibration", lambda v: c < v < 1 / c, f"{c:g} < calibration < {1 / c:g}",
         "G's samples are as far from each other as from the truth.")
    gate(GATES[2], "realism", lambda v: v < sc.gate_realism, f"realism < {sc.gate_realism:g}",
         "G's detail is distributed like real detail (held-out crops, own world).")
    gate(GATES[3], "recognised_gain", lambda v: v > 0, "recognised > after the shift",
         "Held-out worlds are told apart from G's detail better than from the content's own, shifted.")
    gate(GATES[4], "moved_share", lambda v: v > sc.gate_moved, f"share of the way > {sc.gate_moved:g}",
         "Between the channel shift alone (0) and real detail of the target world (1), where the output's cells sit.")
    gate(GATES[5], "drift_ratio", lambda v: v < sc.gate_drift, f"drift < {sc.gate_drift:g} x natural",
         "G moves the coarse bands no more than the content's own detail would.")
    gate(GATES[6], "flicker", lambda v: v < sc.gate_flicker, f"flicker < {sc.gate_flicker:g}",
         "On held-out video, G's output changes between frames about as much as the input does.")


# ---------------------------------------------------------------------------------------------- evaluation


def transported(z: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """z[i] moved from the world of crop src[i] to the world of crop dst[i] (world.transport), all (n, C, h, w)."""
    ws, wd = world_code(src), world_code(dst)
    return torch.cat([transport(z[i:i + 1], ws[i:i + 1], wd[i:i + 1], crop_correlation([src[i:i + 1]]),
                                crop_correlation([dst[i:i + 1]])) for i in range(len(z))])


class ValSet:
    """A fixed held-out set: content crops, target worlds, entities, textures, video pairs. Same every evaluation."""

    def __init__(self, sampler: CropSampler, cfg, n: int, n_worlds: int, device, seed: int = 123):
        rng = np.random.default_rng(seed)
        gen = torch.Generator().manual_seed(seed)
        b = sampler.batch(rng, n)
        self.z, self.z_code = b["z"].to(device), b["z_code"].to(device)
        self.t, self.t_code = (x.to(device) for x in sampler.worlds(rng, n_worlds))
        ec, h = cfg.entities, self.z.shape[-1]

        def entities(count):
            return random_entities(count, ec.k_max, h, h, ec.smooth, ec.temperature, (ec.cutoff_min, ec.cutoff_max),
                                   gen, device)

        # the held-out content moved to every world's statistics, as inference moves a clip: (worlds, n, C, h, w)
        self.moved = torch.stack([transported(self.z, self.z, c[None].expand(n, -1, -1, -1)) for c in self.t_code])
        self.masks, self.sigmas = entities(n)
        self.fixed = fixed_map(self.masks, 0)
        self.fit_sigmas = torch.full_like(self.sigmas, cfg.semantic.fit_sigma)
        self.textures = world_texture(self.z_code[:, None], h, h, 4, gen)  # 4 samples per crop, in its own world
        self.world_textures = world_texture(self.t_code[:, None], h, h, n, gen).transpose(0, 1)  # (worlds, n, C, h, w)
        # video pairs for the flicker number: their own crops (content from held-out videos only), entities, textures;
        # pair i goes to world i mod n_worlds
        pairs = sampler.pairs(rng, n) if sampler.video_pairs else None
        self.video = pairs is not None
        if self.video:
            self.pz, self.z_next, self.back, self.valid = (x.to(device) for x in pairs)
            self.pmasks, self.psigmas = entities(n)
            m_n = warp(self.pmasks, self.back)
            self.masks_next = m_n / m_n.sum(1, keepdim=True).clamp_min(1e-6)
            self.pcode = self.t_code[torch.arange(n) % len(self.t_code)]
            self.ptexture = world_texture(self.pcode[:, None], h, h, 1, gen)
            self.pmoved = transported(self.pz, self.pz, self.pcode)
            self.pmoved_next = transported(self.z_next, self.pz, self.pcode)  # one map for both frames


def _detail(x: torch.Tensor, masks: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    return x - lowpass(x, masks, sigmas)


def _directions(channels: int, n: int, device) -> torch.Tensor:
    """n fixed random unit directions, the columns of (channels, n)."""
    d = torch.randn(channels, n, generator=torch.Generator().manual_seed(0)).to(device)
    return d / d.norm(dim=0)


def sliced_distance(x: torch.Tensor, target: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """Sliced Wasserstein-2 distance from the cells of each x[i] (n, C, h, w) to the cells of target (C, h, w): (n,)."""
    a = (x.flatten(2).transpose(1, 2) @ dirs).sort(1).values
    b = (target.flatten(1).T @ dirs).sort(0).values
    return (a - b).square().mean((1, 2)).sqrt()


def recognised(details: torch.Tensor, real: torch.Tensor) -> float:
    """Share of the items whose detail is nearest, in energy distance between cells, to real detail of its own target
    world. details (W, n, C, h, w): item i's detail for world t; real (W, n, C, h, w): the worlds' real detail under
    item i's entities. Chance is 1 / W."""
    hits = [torch.stack([energy_distance(d, r, sizes=(1,)) for r in real]).argmin(0) == t
            for t, d in enumerate(details)]
    return float(torch.stack(hits).float().mean())


def _swap(val: ValSet, make) -> dict[str, float]:
    """Numbers of the transfer for the outputs make(t, transported content, its kept bands, code) -> (n, C, h, w)."""
    n = val.z.shape[0]
    dirs = _directions(val.z.shape[1], 64, val.z.device)
    real = torch.stack([_detail(t.expand(n, -1, -1, -1), val.masks, val.sigmas) for t in val.t])
    outs, details, closed, start = [], [], 0.0, 0.0
    drift = natural = world = silence = 0.0
    for t in range(len(val.t)):
        w2 = world_code(val.t_code[t:t + 1]).expand(n, -1)
        zt = val.moved[t]
        s = lowpass(zt, val.masks, val.sigmas)
        out = make(t, zt, s, w2)
        outs.append(out)
        details.append(out - s)
        closed += float(sliced_distance(out, val.t[t], dirs).sum())
        start += float(sliced_distance(val.z, val.t[t], dirs).sum())
        ls = lowpass(s, val.masks, val.sigmas)
        drift += float((lowpass(out, val.masks, val.sigmas) - ls).norm())
        natural += float((lowpass(zt, val.masks, val.sigmas) - ls).norm())
        world += float(energy_distance(out - s, real[t]).mean())
        silence += float(energy_distance(torch.zeros_like(s), real[t]).mean())
    # ratios of sums, not means of ratios: a content crop that already sits in the target world (distance near 0)
    # would otherwise dominate the average
    return {"moved": 1 - closed / max(start, 1e-8), "world": world / max(silence, 1e-8),
            "drift_ratio": drift / max(natural, 1e-8), "recognised": recognised(torch.stack(details), real),
            "outs": outs}


def replace_moved(val: ValSet, moved: list[torch.Tensor]) -> ValSet:
    """val with its content moved to the worlds in another way."""
    other = copy.copy(val)
    other.moved = moved
    return other


@torch.no_grad()
def references(val: ValSet) -> dict[str, float]:
    """The lines G's numbers are read against, none of them trained: the channel shift alone, the full transport alone
    (both keep the content's own detail), the texture alone (kept bands + full-strength texture, which is G at
    initialisation), and real detail of the target world."""
    n, w_src, w_own = val.z.shape[0], world_code(val.z), world_code(val.z_code)
    zt = shift(val.z, w_src, w_own)

    def texture_only(s, sigmas, texture):
        return fill(s, torch.zeros_like(s), torch.ones_like(s), texture, val.masks, sigmas, val.fixed)

    ref = {}
    for key, sigmas in (("score", val.sigmas), ("fit", val.fit_sigmas)):
        s = lowpass(zt, val.masks, sigmas)
        outs = torch.stack([texture_only(s, sigmas, t) for t in val.textures])
        ref[f"ref_{key}"] = float(energy_score(outs, zt).mean() / energy_score(s[None], zt).mean())
    for key, make in (
            ("transport", lambda t, zt, s, w: zt),
            ("texture", lambda t, zt, s, w: texture_only(s, val.sigmas, val.world_textures[t])),
            ("real", lambda t, zt, s, w: s + _detail(val.t[t].expand(n, -1, -1, -1), val.masks, val.sigmas))):
        r = _swap(val, make)
        ref[f"ref_moved_{key}"], ref[f"ref_recognised_{key}"] = r["moved"], r["recognised"]
    # the shift alone has kept bands of its own, so its detail is measured from those
    shifted = [shift(val.z, w_src, world_code(c[None])) for c in val.t_code]
    r = _swap(replace_moved(val, shifted), lambda t, zt, s, w: zt)
    ref["ref_moved_shift"], ref["ref_recognised_shift"] = r["moved"], r["recognised"]
    # real detail of the target crop itself is recognised by construction: another crop of that world is the ceiling
    r = _swap(val, lambda t, zt, s, w: s + _detail(val.t_code[t].expand(n, -1, -1, -1), val.masks, val.sigmas))
    ref["ref_recognised_real"] = r["recognised"]
    return ref


@torch.no_grad()
def evaluate(G: Generator, val: ValSet, ref: dict[str, float]) -> tuple[dict[str, float], dict]:
    """The validation numbers (see define_metrics) of G on the held-out set with its fixed textures, and `ref`
    (references(val)) beside them."""
    step = Step(G)
    G.eval()
    w_src, w_own = world_code(val.z), world_code(val.z_code)
    ev = dict(ref)
    for key, sigmas in (("score", val.sigmas), ("fit", val.fit_sigmas)):
        zt, s = step.kept(val.z, w_src, w_own, val.masks, sigmas)
        outs = step.write(s, w_own, val.masks, sigmas, val.fixed, val.textures)
        ev[key] = float(energy_score(outs, zt).mean() / energy_score(s[None], zt).mean())
        if key == "score":
            own, d, k = outs, zt - s, len(outs)
            x = outs - s
            error = torch.stack([patch_norm(xj - d, 1).mean() for xj in x]).mean()
            spread = torch.stack([patch_norm(x[i] - x[j], 1).mean() for i in range(k) for j in range(i)]).mean()
            ev["calibration"] = float(spread / error.clamp_min(1e-8))
            mean = x.mean(0)
            ev["rho"] = float((mean * d).sum() / (mean.norm() * d.norm()).clamp_min(1e-8))
            ev["energy"] = float(x[0].norm() / d.norm().clamp_min(1e-8))
            ev["realism"] = float(energy_distance(x[0], d).mean()
                                  / energy_distance(torch.zeros_like(d), d).mean().clamp_min(1e-8))
    swap = _swap(val, lambda t, zt, s, w: step.write(s, w, val.masks, val.sigmas, val.fixed,
                                                     val.world_textures[t][None])[0])
    swaps = swap.pop("outs")
    ev.update(swap)
    shift_only, real = ref["ref_moved_shift"], ref["ref_moved_real"]
    ev["moved_share"] = (ev["moved"] - shift_only) / max(real - shift_only, 1e-8)
    ev["recognised_gain"] = ev["recognised"] - ev["ref_recognised_shift"]
    if val.video:
        # two neighbouring frames of a held-out video: one transport, entities and texture carried along the flow
        w2, zt_a, zt_b, masks, masks_b, sig = (world_code(val.pcode), val.pmoved, val.pmoved_next, val.pmasks,
                                               val.masks_next, val.psigmas)
        out_a = step.write(lowpass(zt_a, masks, sig), w2, masks, sig, fixed_map(masks, 0), val.ptexture)[0]
        out_b = step.write(lowpass(zt_b, masks_b, sig), w2, masks_b, sig, fixed_map(masks_b, 0),
                           carry(val.ptexture[0], val.back)[None])[0]
        change = (val.valid * (zt_b - warp(zt_a, val.back)).abs()).sum()
        ev["flicker"] = float((val.valid * (out_b - warp(out_a, val.back)).abs()).sum() / change.clamp_min(1e-8))
    G.train()
    return ev, {"own": own[:2], "outs": swaps}


@torch.no_grad()
def preview(D: CausalDecoder, val: ValSet, pics: dict, rows: int = 4, worlds: int = 3) -> np.ndarray:
    """Rows: held-out content items. Columns: input, its entities, two samples with its own world (different
    textures), then for each of the first `worlds` target worlds: a crop of that world, and the content moved into it.
    All decoded by the frozen decoder."""
    def dec(z):
        return to_uint8(D(z).clamp(0, 1))

    n = min(rows, val.z.shape[0])
    inp, own = dec(val.z[:n]), [dec(o[:n]) for o in pics["own"]]
    crops = dec(val.t[:worlds])
    swaps = [dec(o[:n]) for o in pics["outs"][:worlds]]
    scale = inp.shape[1] // val.z.shape[-2]
    grid = []
    for i in range(n):
        row = [inp[i], draw_entities(val.masks[i].cpu().numpy(), scale)] + [o[i] for o in own]
        for k in range(len(swaps)):
            row += [crops[k], swaps[k][i]]
        grid.append(row)
    return grid_image(grid)


# ---------------------------------------------------------------------------------------------- training


def objective(step_fn: Step, z: torch.Tensor, z_code: torch.Tensor, masks: torch.Tensor, sigmas: torch.Tensor,
              slack: torch.Tensor, samples: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """The loss of one batch of crops z, each with another crop z_code of its image (both (B, C, h, w)): the energy
    score of `samples` outputs of G in the image's own world, from one pass of G. Returns (loss, the outputs)."""
    w = world_code(z_code)
    zt, s = step_fn.kept(z, world_code(z), w, masks, sigmas)
    textures = world_texture(z_code[:, None], *z.shape[-2:], samples, gen)
    outs = step_fn.write(s, w, masks, sigmas, fixed_map(masks, slack), textures)
    return energy_score(outs, zt).mean(), outs


def draw_training_entities(B: int, S: int, ec, gen: torch.Generator, device) -> tuple[torch.Tensor, ...]:
    """The random entities of one step: masks, cutoffs, and each item's slack in cells (0 for most items)."""
    masks, sigmas = random_entities(B, ec.k_max, S, S, ec.smooth, ec.temperature, (ec.cutoff_min, ec.cutoff_max),
                                    gen, device)
    slack = torch.randint(1, ec.slack_max + 1, (B,), generator=gen) if ec.slack_max > 0 else torch.zeros(B)
    slack = torch.where(torch.rand(B, generator=gen) < ec.p_slack, slack, torch.zeros_like(slack))
    return masks, sigmas, slack.long().to(device)


def held_out_test_set(E, stats, spec, cfg, device, log) -> ValSet | None:
    """The held-out set of the test folders (data.test_video_dirs, data.test_painting_dirs), which no step of training
    and no choice of settings reads; None when they hold too little (synthetic data has no test folders)."""
    d = cfg.data
    if cfg.data.synthetic or not list_files(d.test_painting_dirs, IMAGE_EXTS) \
            or not list_files(d.test_video_dirs, VIDEO_EXTS):
        return None
    # a cache folder of their own: the cache names files by category and stem, which may repeat between the splits
    test_cfg = replace(cfg, data=replace(d, video_dirs=d.test_video_dirs, painting_dirs=d.test_painting_dirs),
                       latents=replace(cfg.latents, art_dirs=[], cache_dir=str(Path(cfg.latents.cache_dir) / "test")))
    bank = build_bank(E, stats, spec, test_cfg, device, log=log)
    log(f"Test set: {bank.summary()}.")
    sc = cfg.semantic
    sampler = CropSampler(bank, list(range(len(bank.entries))), d.crop // E.info.stride, sc.content_video_ratio,
                          sc.target_art_ratio)
    return ValSet(sampler, cfg, sc.val_items, sc.val_worlds, device)


def train_semantic(cfg, decoder_ckpt: str = "checkpoints/decoder.pt", resume: str | None = None,
                   mlflow: MlflowSettings | None = None) -> Path:
    """Stage 'semantic': encode the training images once, then train G. Resumes from a last.pt checkpoint if given,
    exactly where the run stopped (same batches, same random draws). With `mlflow` (configs/mlflow.yaml) the run is
    tracked in MLflow (stwm_utils/tracking.py); None = no tracking, events on the console. Returns the path of the
    inference checkpoint (checkpoints/semantic.pt)."""
    sc, ec = cfg.semantic, cfg.entities
    device, ck, run = begin_stage(cfg, "semantic", "Train the semantic generator G (semantic STWM v1.2).",
                                  resume, mlflow)
    if ck and ck.get("version") != VERSION:
        raise ValueError(f"{resume} is a v{ck.get('version', '1.0')} run (another objective and generator): "
                         f"v{VERSION} cannot resume it, start a new run")
    with run:
        run.note("What this stage does", NOTE)
        run.add_stage("latents", "Encode the images once", "Every image and kept video frame through the frozen "
                      "encoder, at each scale, cached as float16 latents (skipped when already cached).")
        run.add_stage("semantic", "Train G", "One loss: the energy score of G's samples in the image's own world.",
                      total_steps=sc.steps)
        define_metrics(run, cfg)

        src = resume if ck else decoder_ckpt
        E, stats, D, spec, dargs = load_decoder(src)
        E, stats, D = E.to(device).eval(), stats.to(device), D.to(device).eval()
        D.requires_grad_(False)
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
        mk = lambda idx: CropSampler(bank, idx, S, sc.content_video_ratio, sc.target_art_ratio)  # noqa: E731
        train_s = mk(tr)
        val = ValSet(mk(va) if va else train_s, cfg, sc.val_items, sc.val_worlds, device)
        val_ref = references(val)

        C, gargs = E.info.channels, generator_args(cfg)
        G = Generator(C, 2 * C, **gargs).to(device, memory_format=CL)
        G_ema = copy.deepcopy(G).eval()
        G_ema.requires_grad_(False)
        run.add_model("G generator", G, role="semantic generator", source="trained in this run",
                      description=f"FiLM ConvNeXt blocks {gargs['blocks']} at widths {gargs['widths']}; receptive "
                                  f"field {G.receptive_field()} cells. Writes the detail the shape predicts and the "
                                  "share of world texture to leave, only finer than each entity's cutoff.")
        run.add_model("World code, transport, texture, low-pass", 0, trainable=False, role="zero-weight steps",
                      source="closed form", description="Channel mean and std of the reference; Gaussian transport to "
                      "its covariance; small pieces of the reference copied to random places; normalised convolution "
                      "inside each entity.")

        fused = device.type in ("cpu", "cuda", "mps")  # one kernel for all parameters (AGENTS.md, O3)
        opt_g = torch.optim.Adam(G.parameters(), lr=sc.lr_g, betas=(float(sc.beta1), float(sc.beta2)), fused=fused)
        start = 0
        if ck:
            G.load_state_dict(ck["generator"])
            G_ema.load_state_dict(ck["generator_ema"])
            opt_g.load_state_dict(ck["opt_g"])
            start = ck["step"]
            run.event(f"Resumed from {resume} at step {start}.")

        ck_dir = Path(cfg.run.ckpt_dir) / "semantic" / run.id
        infer_path = Path(cfg.run.ckpt_dir) / "semantic.pt"

        def inference_payload(step: int) -> dict:
            return dict(kind="semantic", version=VERSION, step=step, run_id=run.id, config=cfg.to_dict(),
                        encoder_spec=spec, stats=stats.state_dict(), decoder=D.state_dict(), decoder_args=dargs,
                        generator=G_ema.state_dict(), generator_args=dict(gargs, texture=True), code_dim=2 * C,
                        scales=list(cfg.latents.scales), crop=cfg.data.crop,
                        cutoff_range=[ec.cutoff_min, ec.cutoff_max])

        def full_payload(step: int) -> dict:
            p = inference_payload(step)
            p.update(generator_ema=G_ema.state_dict(), generator=G.state_dict(), opt_g=opt_g.state_dict())
            return p

        set_gates(run, sc)
        stream = train_s.stream(sc.batch, cfg.run.seed, start)
        gen = torch.Generator()
        step_fn = Step(G)
        run.start_stage("semantic", total_steps=sc.steps)
        t_last, items = time.time(), 0
        for step in range(start, sc.steps):
            gen.manual_seed(step_seed(cfg.run.seed, step))
            lr = sc.lr_g * cosine_lr(step, sc.warmup, sc.steps, sc.lr_floor)
            for group in opt_g.param_groups:
                group["lr"] = lr
            b = next(stream)
            masks, sigmas, slack = draw_training_entities(sc.batch, S, ec, gen, device)
            z, z_code = b["z"].to(device), b["z_code"].to(device)
            loss, _ = objective(step_fn, z, z_code, masks, sigmas, slack, sc.samples, gen)
            opt_g.zero_grad(set_to_none=True)
            loss.backward()
            gn_g = torch.nn.utils.clip_grad_norm_(G.parameters(), sc.grad_clip)
            opt_g.step()
            with torch.no_grad():
                keep = ema_decay(step, sc.ema)
                for pe, p in zip(G_ema.parameters(), G.parameters()):
                    pe.lerp_(p, 1 - keep)
                for be, bb in zip(G_ema.buffers(), G.buffers()):
                    be.copy_(bb)
            items += sc.batch

            if step % sc.log_every == 0 or step == sc.steps - 1:
                now = time.time()
                vals = {"semantic/loss_g": loss.item(), "optim/grad_norm_g": gn_g.item(), "optim/lr": lr}
                if now > t_last:
                    vals["speed/items_per_s"] = items / (now - t_last)
                t_last, items = now, 0
                run.log(vals, step=step)
                if not math.isfinite(vals["semantic/loss_g"]):
                    raise FloatingPointError(f"loss is not finite at step {step}")

            last = step == sc.steps - 1
            if step % sc.eval_every == 0 or last:
                ev, pics = evaluate(G_ema, val, val_ref)
                run.log({f"val/{k}": v for k, v in ev.items()}, step=step)
                set_gates(run, sc, ev)
                save_ckpt(infer_path, inference_payload(step + 1))
                if step % sc.sample_every == 0 or last:
                    run.log_image("Semantic transfer", preview(D, val, pics), step=step,
                                  caption="Rows: held-out content. Columns: input, its random entities, two samples "
                                          "with its own world (different textures), then for each of 3 held-out "
                                          "worlds: a crop of that world and the content moved into it. Decoded by "
                                          "the frozen decoder, no colour finish.")
                t_last = time.time()  # the evaluation's time is not a training step's
            if (step + 1) % sc.ckpt_every == 0 or last:
                save_ckpt(ck_dir / "last.pt", full_payload(step + 1))
        # once, after the last step: the folders no choice of this run has read
        test = held_out_test_set(E, stats, spec, cfg, device, run.event) if sc.steps > start else None
        if test is not None:
            ev, pics = evaluate(G_ema, test, references(test))
            run.log({f"test/{k}": v for k, v in ev.items()}, step=sc.steps - 1)
            run.log_image("Semantic transfer, test set", preview(D, test, pics), step=sc.steps - 1,
                          caption="The same picture on the test folders' clips and paintings.")
        run.end_stage("semantic")
        run.event(f"Inference checkpoint: {infer_path}; resume from {ck_dir / 'last.pt'}.")
    return infer_path
