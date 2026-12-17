"""The semantic stage: train the generator G (and, for training only, its two critics), live on the dashboard.

One training item, with no labels and no pairs (design doc, "How A trains"):

    content crop z of image x, its world code w (another crop of x), random entities with random cutoffs
    target crop z2 of another image x2, its world code w2 (another crop of x2), reference patches of x2

    rebuild   z~ = shift(z -> w);   s = L z~;   z'_rec  = project(s,  G(s,  w))   ~ z~        (L1)
    swap      z~2 = shift(z -> w2); s2 = L z~2; z'_swap = project(s2, G(s2, w2))  fools C(., w2) and P(., x2)
    code      the std half of world_code(z'_swap) ~ the std half of w2 (the mean half holds by construction)
    video     the next kept frame, pushed through with the same entities carried along the flow: what
              changes between the two outputs, motion aside, is what changed between the two inputs

The critics learn the other side: C tells real latents of world w2 (z2) from z'_swap and from real
latents of x with x2's code (mismatched pairs, counted only when the two codes are far apart); P tells
patches of x2 from patches of z'_swap, given other patches of x2. Both see augmented latents (ADA).

Checkpoints: checkpoints/semantic/<run id>/last.pt (everything, for resuming) and checkpoints/semantic.pt
(what inference needs: encoder spec, latent statistics, decoder, the moving average of G).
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
from stwm_utils.training import describe_encoder, save_ckpt

from .augment import AdaptiveP, augment
from .critics import PatchCritic, WorldCritic, random_patches
from .generator import Generator
from .latents import CropSampler, build_bank, split
from .tracking import MlflowSettings, begin_stage
from .world import fixed_map, guide, lowpass, project, random_entities, shift, warp, world_code

NOTE = """The generator G learns to imagine, for any world, the detail that world would put inside a shape.
Each entity of a frame keeps its coarse latent bands (its outline exactly, its layout down to a cutoff
set by its size); G writes only the finer bands, conditioned on a world code taken from a reference
image (the mean and std of each latent channel: it says what kind of world, never where things are).

How it learns, with no labels and no pairs: when the world code comes from the same image, G must
rebuild the latent (reconstruction); when it comes from another image, a world critic must not be able
to tell the result from real latents of that world, a patch critic compares its patches with the other
image's, and the output's statistics must match the code (code recovery). Video frames add a temporal
term: two neighbouring frames must change the same way the input did.

What to watch: the rebuild ratio falling below 1 (G puts back detail the blur removed), the world effect
staying clearly above 0 (G listens to the world code), the share of the distance to the target world
closed rising above the shift-only baseline, and the drift of the kept bands staying small. In the
pictures: does content turn into something that belongs to the target world?"""


# Channels-last (NHWC) for G, the critics and their inputs: their convolution stacks ran about 1.4 times faster
# per training step in it on a 4-core CPU (AGENTS.md, T2), with the same results to float32 rounding.
CL = torch.channels_last


# ---------------------------------------------------------------------------------------------- building blocks


def load_decoder(path: str | Path):
    """Encoder (frozen, rebuilt from its spec), latent statistics, decoder and the spec, from a checkpoint of the
    decoder stage (v0.1 and v0.2 checkpoints work unchanged) or of the semantic stage."""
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


def critic_args(cfg) -> tuple[dict, dict]:
    c = cfg.critic
    return (dict(widths=list(c.widths), blocks=list(c.blocks), expand=c.expand),
            dict(patch=c.patch, width=c.patch_width, blocks=c.patch_blocks, expand=c.expand, hidden=c.patch_hidden))


def draw_entities(masks: np.ndarray, scale: int) -> np.ndarray:
    """Soft masks (K, h, w) float -> RGB uint8 (h scale, w scale, 3): each cell the mix of its entities' colours."""
    palette = np.array([[230, 159, 0], [86, 180, 233], [0, 158, 115], [240, 228, 66], [0, 114, 178],
                        [213, 94, 0], [204, 121, 167], [120, 120, 120]], np.float32)
    img = np.einsum("khw,kc->hwc", masks, palette[np.arange(len(masks)) % len(palette)])
    return np.repeat(np.repeat(img, scale, 0), scale, 1).clip(0, 255).astype(np.uint8)


def critic_view(z: torch.Tensor, masks: torch.Tensor, sigmas: torch.Tensor, sees: str) -> torch.Tensor:
    """What the critics judge of a latent z (B, C, h, w), standardised: z itself ("latent"), or its detail
    z - L z with the item's entities masks (B, K, h, w) and cutoffs sigmas (B, K) in cells ("detail").

    Why "detail": the coarse bands of a generated latent are the content's, fixed by design, so a critic that sees
    them can tell generated from real by the layout alone, which G cannot change; G's only answer is to write
    detail loud enough to drown the layout. Real, generated and mismatched latents all go through the same view
    with the same entities, so no side carries a trace of the pipeline the other lacks."""
    return z if sees == "latent" else z - lowpass(z, masks, sigmas)


class Step:
    """The forward passes one training item needs, shared by training and evaluation."""

    def __init__(self, G: Generator):
        self.G = G

    def run(self, z: torch.Tensor, w_src: torch.Tensor, w_dst: torch.Tensor, masks: torch.Tensor,
            sigmas: torch.Tensor, fixed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shift z to w_dst, keep the coarse bands, let G write the rest. Returns (shifted, kept bands, output)."""
        zt = shift(z, w_src, w_dst)
        s = lowpass(zt, masks, sigmas)
        g = self.G(s, guide(masks, sigmas, fixed), w_dst)
        return zt, s, project(s, g, masks, sigmas, fixed)


def define_metrics(run, cfg) -> None:
    sc = cfg.semantic
    m = run.define_metric
    m("semantic/loss_g", "Generator loss", f"What G minimises: {sc.w_rec:g} rebuild + {sc.w_world:g} world critic + "
      f"{sc.w_patch:g} patch critic + {sc.w_code:g} code recovery + {sc.w_temporal:g} temporal.", goal="min",
      group="Generator", headline=True)
    m("semantic/rec", "Rebuild error (L1)", "With the image's own world code, how far G's output is from the "
      "(shifted) latent, in standardised units.", goal="min", group="Generator", scale="log")
    m("semantic/world", "World critic term", "softplus(-C(output, w2)): low when the world critic takes the output "
      "for a real latent of the target world.", group="Generator")
    m("semantic/patch", "Patch critic term", "softplus(-P(output patches, reference patches)).", group="Generator")
    m("semantic/code", "Code recovery error", "Distance between the log std of the output's channels and the "
      "target world's. Low = G produces the target world's texture energy.", goal="min", group="Generator")
    m("semantic/temporal", "Temporal error", "Video only: what changes between two neighbouring outputs, motion "
      "aside, minus what changed between the inputs. Low = steady video.", goal="min", group="Generator")
    m("critic/loss", "Critic loss", "World critic + patch critic + R1, what the critics minimise.", group="Critics")
    m("critic/real", "World critic on real latents", "Mean logit; with critic/fake it shows who is winning.",
      group="Critics", chart="World critic logits")
    m("critic/fake", "World critic on generated latents", "", group="Critics", chart="World critic logits")
    m("critic/mismatch", "World critic on real latents with the wrong code", "Should go negative: the critic "
      "checks that a latent belongs to the given world, not only that it is real.", group="Critics",
      chart="World critic logits")
    m("critic/r1", "R1 penalty", "Gradient norm of the world critic on real latents (keeps it smooth).",
      group="Critics", scale="log")
    m("aug/p", "Augmentation probability", "ADA: rises while the critic is too sure of real latents (overfitting "
      "a small set), falls when it is not.", group="Critics")
    m("aug/r", "Critic's mean sign on real latents", f"ADA's overfitting signal r = E[sign C(real)], in [-1, 1]; "
      f"p moves to keep it near {sc.aug_target:g}.", group="Critics", target=sc.aug_target)
    m("latents/encoded", "Images and videos encoded", "Progress of the latent cache (skipped files count too).",
      group="System")
    m("val/rec_ratio", "Rebuild ratio, held out", f"Rebuild error divided by the error of the kept bands alone "
      f"(no generator). Below 1 = G puts back real detail. Gate: below {sc.gate_rec:g}.", goal="min",
      group="Validation", headline=True, target=sc.gate_rec)
    m("val/world_effect", "World effect", f"How much G's detail changes when only the world code changes, "
      f"relative to the detail the low-pass removed. Near 0 = G ignores the world (it is 0 at initialisation). "
      f"Gate: above {sc.gate_world_effect:g}.", goal="max",
      group="Validation", headline=True, target=sc.gate_world_effect)
    m("val/moved", "Distance to the target world closed", "1 - sum SWD(output, target) / sum SWD(input, target) "
      "over the held-out pairs, on latent cells (sliced Wasserstein): how far the output moved toward the target "
      "world.", goal="max",
      group="Validation", headline=True, chart="Distance to the target world closed")
    m("val/moved_shift", "Closed by the shift alone", "The same for the zero-weight channel shift, before G: "
      "what G adds is the gap between the two lines.", group="Validation",
      chart="Distance to the target world closed")
    m("val/drift", "Drift of the kept bands", f"How much G moved the coarse bands it should keep, relative to "
      f"their size. Gate: below {sc.gate_drift:g}.", goal="min", group="Validation", target=sc.gate_drift,
      chart="Drift of the kept bands")
    m("val/drift_identity", "Drift with the content's own detail", "The same for an output that puts back all of "
      "the content's own detail (the perfect rebuild): the low-pass is not a projection (L - L^2 is not 0), so "
      "detail of natural size moves the kept bands this much. G writing detail as loud as real detail sits near "
      "this line.", group="Validation", chart="Drift of the kept bands")
    m("val/code", "Code recovery error, held out", "", goal="min", group="Validation")
    m("optim/grad_norm_g", "Generator gradient norm", f"Before clipping at {sc.grad_clip:g}.", group="Optimisation",
      scale="log")
    m("optim/grad_norm_c", "Critic gradient norm", "", group="Optimisation", scale="log")
    m("speed/items_per_s", "Training throughput", "Training items per second.", goal="max", group="System",
      unit="items/s")


def set_gates(run, sc, ev: dict | None = None) -> None:
    def gate(name, key, ok, threshold, description):
        if ev is None or key not in ev:
            run.set_gate(name, "pending", threshold=threshold, description=description)
        else:
            run.set_gate(name, "pass" if ok(ev[key]) else "fail", value=round(ev[key], 3), threshold=threshold,
                         description=description)

    gate("Rebuilds its own world", "val/rec_ratio", lambda v: v < sc.gate_rec, f"ratio < {sc.gate_rec:g}",
         "With the image's own world code, G restores detail the low-pass removed (held-out images).")
    gate("Listens to the world code", "val/world_effect", lambda v: v > sc.gate_world_effect,
         f"effect > {sc.gate_world_effect:g}", "Changing only the world code changes what G writes.")
    gate("Moves toward the target world", "val/moved", lambda v: v > sc.gate_moved, f"closed > {sc.gate_moved:g}",
         "The output's latent cells move toward the target world's (sliced Wasserstein).")
    gate("Keeps the shape", "val/drift", lambda v: v < sc.gate_drift, f"drift < {sc.gate_drift:g}",
         "G's detail barely moves the coarse bands each entity keeps.")


# ---------------------------------------------------------------------------------------------- evaluation


class ValSet:
    """A fixed held-out set: content crops, a few target worlds, entities. Same every evaluation."""

    def __init__(self, sampler: CropSampler, cfg, n: int, n_worlds: int, device, seed: int = 123):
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


@torch.no_grad()
def evaluate(G: Generator, val: ValSet) -> tuple[dict[str, float], dict]:
    step = Step(G)
    G.eval()
    w_src, w_own = world_code(val.z), world_code(val.z_code)
    zt, s, out = step.run(val.z, w_src, w_own, val.masks, val.sigmas, val.fixed)
    ev = {"val/rec_ratio": float((out - zt).abs().mean() / (s - zt).abs().mean().clamp_min(1e-8))}
    details, drift, drift_id, code, outs = [], [], [], [], []
    d_in, d_out, d_shift = [], [], []  # sliced W2 to the target world: input, output, shift only
    for k in range(val.t.shape[0]):
        w2 = world_code(val.t_code[k:k + 1]).expand(val.z.shape[0], -1)
        zt2, s2, out2 = step.run(val.z, w_src, w2, val.masks, val.sigmas, val.fixed)
        details.append(out2 - s2)
        outs.append(out2)
        tgt = val.t[k].flatten(1).T.cpu().numpy()
        for i in range(val.z.shape[0]):
            for dist, x in ((d_in, val.z[i]), (d_out, out2[i]), (d_shift, zt2[i])):
                dist.append(sliced_w2(x.flatten(1).T.cpu().numpy(), tgt, n_dir=32, seed=i))
        ls = lowpass(s2, val.masks, val.sigmas)
        lo = lowpass(out2, val.masks, val.sigmas)
        ref = (ls - ls.mean((2, 3), keepdim=True)).norm()
        drift.append(float((lo - ls).norm() / ref.clamp_min(1e-8)))
        # the same for the output zt2, all of the content's own detail put back: the drift natural detail brings
        drift_id.append(float((lowpass(zt2, val.masks, val.sigmas) - ls).norm() / ref.clamp_min(1e-8)))
        c = val.z.shape[1]
        code.append(float((world_code(out2)[:, c:] - w2[:, c:]).abs().mean()))
    # relative to the detail the low-pass removed (a fixed yardstick): a G that writes almost nothing has almost
    # no effect, however differently it writes it for each world
    size = (zt - s).abs().mean().clamp_min(1e-8)
    pairs = [(details[a] - details[b]).abs().mean() for a in range(len(details)) for b in range(a + 1, len(details))]
    ev["val/world_effect"] = float(torch.stack(pairs).mean() / size) if pairs else 0.0
    # ratios of sums, not means of ratios: a content crop that already sits in the target world (distance near 0)
    # would otherwise dominate the average
    ev["val/moved"] = 1 - float(np.sum(d_out) / max(np.sum(d_in), 1e-8))
    ev["val/moved_shift"] = 1 - float(np.sum(d_shift) / max(np.sum(d_in), 1e-8))
    ev["val/drift"], ev["val/code"] = float(np.mean(drift)), float(np.mean(code))
    ev["val/drift_identity"] = float(np.mean(drift_id))
    G.train()
    return ev, {"out_rec": out, "outs": outs}


@torch.no_grad()
def preview(D: CausalDecoder, val: ValSet, pics: dict, rows: int = 4) -> np.ndarray:
    """Rows: held-out content items. Columns: input, its entities, rebuilt with its own world, then for each target
    world: a crop of that world, and the content moved into it. All decoded by the frozen decoder."""
    def dec(z):
        return to_uint8(D(z).clamp(0, 1))

    n = min(rows, val.z.shape[0])
    inp, rec = dec(val.z[:n]), dec(pics["out_rec"][:n])
    worlds = dec(val.t)
    swaps = [dec(o[:n]) for o in pics["outs"]]
    scale = inp.shape[1] // val.z.shape[-2]
    grid = []
    for i in range(n):
        row = [inp[i], draw_entities(val.masks[i].cpu().numpy(), scale), rec[i]]
        for k in range(len(swaps)):
            row += [worlds[k], swaps[k][i]]
        grid.append(row)
    return grid_image(grid)


# ---------------------------------------------------------------------------------------------- training


def _requires_grad(module: torch.nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


def train_semantic(cfg, decoder_ckpt: str = "checkpoints/decoder.pt", resume: str | None = None,
                   mlflow: MlflowSettings | None = None) -> Path:
    """Stage 'semantic': encode the training images once, then train G against the two critics. Resumes from
    a last.pt checkpoint if given. With `mlflow` (configs/mlflow.yaml) the dashboard run is mirrored to MLflow
    (stwm/tracking.py); None = trainboard alone. Returns the path of the inference checkpoint
    (checkpoints/semantic.pt)."""
    sc, ec, cc = cfg.semantic, cfg.entities, cfg.critic
    device, ck, run = begin_stage(cfg, "semantic", "Train the semantic generator G (semantic STWM v1.0, option A).",
                                  resume, mlflow)
    with run:
        run.note("What this stage does", NOTE)
        run.add_stage("latents", "Encode the images once", "Every image and kept video frame through the frozen "
                      "encoder, at each scale, cached as float16 latents (skipped when already cached).")
        run.add_stage("semantic", "Train G", "Rebuild, swap worlds against the critics, code recovery, temporal "
                      "steadiness.", total_steps=sc.steps)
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
        mk = lambda idx: CropSampler(bank, idx, S, cc.patch, cc.refs, sc.content_video_ratio, sc.target_art_ratio,  # noqa: E731
                                     temporal)
        train_s = mk(tr)
        val = ValSet(mk(va) if va else train_s, cfg, sc.val_items, 3, device)

        C = E.info.channels
        gargs, (wargs, pargs) = generator_args(cfg), critic_args(cfg)
        G = Generator(C, 2 * C, **gargs).to(device, memory_format=CL)
        G_ema = copy.deepcopy(G).eval()
        _requires_grad(G_ema, False)
        Cw = WorldCritic(C, 2 * C, **wargs).to(device, memory_format=CL)
        Pc = PatchCritic(C, **pargs).to(device, memory_format=CL)
        run.add_model("G generator", G, role="semantic generator", source="trained in this run",
                      description=f"FiLM ConvNeXt blocks {gargs['blocks']} at widths {gargs['widths']}; receptive "
                                  f"field {G.receptive_field()} cells. Writes only detail finer than each entity's "
                                  f"cutoff.")
        run.add_model("C world critic", Cw, role="training only", source="trained in this run",
                      description="Projection critic: is this latent real for world w?")
        run.add_model("P patch critic", Pc, role="training only", source="trained in this run",
                      description="Co-occurrence critic: do these patches belong with the reference's?")
        run.add_model("World code, shift, low-pass", 0, trainable=False, role="zero-weight steps",
                      source="closed form", description="Channel mean and std of the reference; AdaIN shift; "
                      "normalised convolution inside each entity.")

        betas = (sc.beta1, sc.beta2)
        opt_g = torch.optim.Adam(G.parameters(), lr=sc.lr_g, betas=betas)
        opt_c = torch.optim.Adam(list(Cw.parameters()) + list(Pc.parameters()), lr=sc.lr_c, betas=betas)
        ada = AdaptiveP(sc.aug_p, sc.aug_target, sc.aug_speed)
        start = 0
        if ck:
            G.load_state_dict(ck["generator"])
            G_ema.load_state_dict(ck["generator_ema"])
            Cw.load_state_dict(ck["world_critic"])
            Pc.load_state_dict(ck["patch_critic"])
            opt_g.load_state_dict(ck["opt_g"])
            opt_c.load_state_dict(ck["opt_c"])
            ada.load_state_dict(ck["ada"])
            start = ck["step"]
            run.event(f"Resumed from {resume} at step {start}.")

        ck_dir = Path(cfg.run.ckpt_dir) / "semantic" / run.id
        infer_path = Path(cfg.run.ckpt_dir) / "semantic.pt"

        def inference_payload(step: int) -> dict:
            return dict(kind="semantic", step=step, run_id=run.id, config=cfg.to_dict(), encoder_spec=spec,
                        stats=stats.state_dict(), decoder=D.state_dict(), decoder_args=dargs,
                        generator=G_ema.state_dict(), generator_args=gargs, code_dim=2 * C,
                        scales=list(cfg.latents.scales), crop=cfg.data.crop)

        def full_payload(step: int) -> dict:
            p = inference_payload(step)
            p.update(generator_ema=G_ema.state_dict(), generator=G.state_dict(), world_critic=Cw.state_dict(),
                     patch_critic=Pc.state_dict(), world_critic_args=wargs, patch_critic_args=pargs,
                     opt_g=opt_g.state_dict(), opt_c=opt_c.state_dict(), ada=ada.state_dict())
            return p

        set_gates(run, sc)
        stream = train_s.stream(sc.batch, cfg.run.seed + start)
        gen = torch.Generator().manual_seed(cfg.run.seed + 7 * start + 1)
        step_fn = Step(G)
        run.start_stage("semantic", total_steps=sc.steps)
        t_last, items = time.time(), 0
        r_t: float | None = None  # ADA's r from the last update of p, until it is logged
        for step in range(start, sc.steps):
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

            # ---- generator step: the rebuild, the swap and the next frame in one batched pass through G (each item
            # is independent in G, so this is the same as three passes, and faster on small crops)
            _requires_grad(Cw, False)
            _requires_grad(Pc, False)
            sel = b["has_next"] > 0
            use_next = temporal and bool(sel.any())
            parts = [(z, w_src, w_own, masks, sigmas, fixed), (z, w_src, w2, masks, sigmas, fixed)]
            if use_next:
                bk, vd = b["back"][sel], b["valid"][sel]
                m_n = warp(masks[sel], bk)
                m_n = m_n / m_n.sum(1, keepdim=True).clamp_min(1e-6)
                parts.append((b["z_next"][sel], w_src[sel], w2[sel], m_n, sigmas[sel], fixed_map(m_n, slack[sel])))
            zt_all, _, out_all = step_fn.run(*(torch.cat(x) for x in zip(*parts)))
            sizes = [len(p[0]) for p in parts]
            zts, outs = zt_all.split(sizes), out_all.split(sizes)
            zt, out_rec, zt2, out_sw = zts[0], outs[0], zts[1], outs[1]
            l_rec = (out_rec - zt).abs().mean()
            fake = augment(critic_view(out_sw, masks, sigmas, cc.sees), ada.p, sc.aug_shift, sc.aug_cutout, gen)
            l_world = F.softplus(-Cw(fake, w2)).mean()
            l_patch = F.softplus(-Pc(random_patches(fake, cc.patches, cc.patch, gen),
                                     augment(b["refs"].flatten(0, 1), ada.p, 0, 0, gen).view_as(b["refs"]))).mean()
            l_code = (world_code(out_sw)[:, C:] - w2[:, C:]).abs().mean()
            l_temp = z.new_zeros(())
            if use_next:
                d_out = outs[2] - warp(out_sw[sel], bk)
                d_in = zts[2] - warp(zt2[sel], bk)
                l_temp = (vd * (d_out - d_in).abs()).sum() / (vd.sum() * C).clamp_min(1.0)
            loss_g = (sc.w_rec * l_rec + sc.w_world * l_world + sc.w_patch * l_patch + sc.w_code * l_code
                      + sc.w_temporal * l_temp)
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            gn_g = torch.nn.utils.clip_grad_norm_(G.parameters(), sc.grad_clip)
            opt_g.step()
            with torch.no_grad():
                for pe, p in zip(G_ema.parameters(), G.parameters()):
                    pe.lerp_(p, 1 - sc.ema)
                for be, bb in zip(G_ema.buffers(), G.buffers()):
                    be.copy_(bb)

            # ---- critic step: real, generated and mismatched latents in one pass of C, real and generated patches in
            # one pass of P (the augmentations draw from the generator in the same order as one call each would)
            _requires_grad(Cw, True)
            _requires_grad(Pc, True)
            real_view = critic_view(b["z2"], masks, sigmas, cc.sees)
            real = augment(real_view, ada.p, sc.aug_shift, sc.aug_cutout, gen)
            fake = augment(critic_view(out_sw.detach(), masks, sigmas, cc.sees), ada.p, sc.aug_shift, sc.aug_cutout,
                           gen)
            mis = augment(critic_view(z, masks, sigmas, cc.sees), ada.p, sc.aug_shift, sc.aug_cutout, gen)
            d_real, d_fake, d_mis = Cw(torch.cat([real, fake, mis]), w2.repeat(3, 1)).split(B)
            ada.observe(d_real)
            loss_c = F.softplus(-d_real).mean() + F.softplus(d_fake).mean()
            far = ((w_own - w2).norm(dim=1) > (w_own - w2).norm(dim=1).median()).float()
            if sc.mismatch > 0:
                loss_c = loss_c + sc.mismatch * (far * F.softplus(d_mis)).sum() / far.sum().clamp_min(1.0)
            p_both = Pc(torch.cat([random_patches(real, cc.patches, cc.patch, gen),
                                   random_patches(fake, cc.patches, cc.patch, gen)], 1), b["refs"])
            p_real, p_fake = p_both.split(cc.patches, 1)
            loss_c = loss_c + F.softplus(-p_real).mean() + F.softplus(p_fake).mean()
            r1 = z.new_zeros(())
            if sc.r1_gamma > 0 and step % sc.r1_every == 0:
                x = real_view.detach().requires_grad_(True)
                gr, = torch.autograd.grad(Cw(x, w2).sum(), x, create_graph=True)
                r1 = gr.square().sum((1, 2, 3)).mean()
                loss_c = loss_c + 0.5 * sc.r1_gamma * sc.r1_every * r1
            opt_c.zero_grad(set_to_none=True)
            loss_c.backward()
            gn_c = torch.nn.utils.clip_grad_norm_(list(Cw.parameters()) + list(Pc.parameters()), sc.grad_clip)
            opt_c.step()
            if (step + 1) % sc.aug_every == 0:
                r_t = ada.update()
            items += B

            if step % sc.log_every == 0 or step == sc.steps - 1:
                now = time.time()
                vals = {"semantic/loss_g": loss_g.item(), "semantic/rec": l_rec.item(),
                        "semantic/world": l_world.item(), "semantic/patch": l_patch.item(),
                        "semantic/code": l_code.item(), "critic/loss": loss_c.item(),
                        "critic/real": d_real.mean().item(), "critic/fake": d_fake.mean().item(),
                        "critic/mismatch": d_mis.mean().item(), "aug/p": ada.p,
                        "optim/grad_norm_g": gn_g.item(), "optim/grad_norm_c": gn_c.item()}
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
                ev, pics = evaluate(G_ema, val)
                run.log(ev, step=step)
                set_gates(run, sc, ev)
                save_ckpt(infer_path, inference_payload(step + 1))
                if step % sc.sample_every == 0 or last:
                    run.log_image("Semantic transfer", preview(D, val, pics), step=step,
                                  caption="Rows: held-out content. Columns: input, its random entities, rebuilt with "
                                          "its own world code, then for each of 3 held-out worlds: a crop of that "
                                          "world and the content moved into it. Decoded by the frozen decoder, "
                                          "no colour finish.")
            if (step + 1) % sc.ckpt_every == 0 or last:
                save_ckpt(ck_dir / "last.pt", full_payload(step + 1))
        run.end_stage("semantic")
        run.event(f"Inference checkpoint: {infer_path}; resume from {ck_dir / 'last.pt'}.")
    return infer_path
