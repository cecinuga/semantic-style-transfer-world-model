"""Training stages, each logged live to the trainboard dashboard.

    decoder   train D to render the frozen encoder's latents back to pixels
              (reconstruction, no labels); the semantic stage (stwm/semantic.py) trains on top of it.
    dynamics  optional: train P_dyn on the frozen latents (world-model probe; the planned energy transfer uses it).
    jepa      fallback: train E + P_dyn from scratch as a JEPA with SIGReg,
              only if the frozen open-weight encoder fails the decoder's gates.

Every stage writes checkpoints/<stage>/<run id>/last.pt and can resume from it; the decoder stage
also keeps best.pt, copied to checkpoints/decoder.pt (the other scripts' default checkpoint).
With MLflow settings (configs/mlflow.yaml) a stage's run is also mirrored to MLflow (tracking.py).
"""

from __future__ import annotations

import math
import os
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config
from .data import ClipSampler, ClipStream, cache_paintings, cache_videos, fixed_clips, list_files, make_synthetic, \
    split_data, to_tensor, to_uint8, IMAGE_EXTS, VIDEO_EXTS
from .decoder import CausalDecoder
from .dynamics import Dynamics
from .encoders import Encoder, JEPAEncoder, LatentStats, build_encoder
from .metrics import colour_closed, edge_corr, psnr, ssim
from .scripting import grid_image
from .sigreg import SIGReg, effective_rank
from .tracking import MlflowRun, MlflowSettings
from .transfer import fit_ot

EXPERIMENT = "semantic-style-transfer-world-model"


# ---------------------------------------------------------------------------- shared helpers


def keep_freed_memory() -> bool:
    """Make glibc's malloc keep freed memory for reuse instead of giving it back to the OS.

    One decoder step allocates and frees about 2 GB of activations. By default glibc hands big
    blocks out as fresh pages from the OS and trims the heap after they are freed, so every step
    page-faults and zero-fills the same memory again: about 460,000 page faults per step, 14% of
    the step time on a 4-core CPU. Keeping freed blocks in the heap removes most of them; peak
    memory stays the same and the arithmetic is untouched. Linux (glibc) only: elsewhere it does
    nothing and returns False.
    """
    if platform.system() != "Linux" or platform.libc_ver()[0] != "glibc":
        return False
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
        m_trim_threshold, m_mmap_threshold = -1, -3
        # serve blocks up to 1 GB from the heap (older glibc caps this at 32 MB), never trim it
        ok = libc.mallopt(m_mmap_threshold, 1 << 30) or libc.mallopt(m_mmap_threshold, 32 << 20)
        return bool(ok and libc.mallopt(m_trim_threshold, 2**31 - 1))
    except (OSError, AttributeError):
        return False


def setup(cfg: Config) -> torch.device:
    """Memory reuse, seeds (torch and numpy), CPU threads, subnormal flushing (process-wide, only when
    run.flush_denormal is set); returns the device (the CPU if CUDA is missing)."""
    keep_freed_memory()
    torch.manual_seed(cfg.run.seed)
    np.random.seed(cfg.run.seed)
    if cfg.run.threads > 0:
        torch.set_num_threads(cfg.run.threads)
    if cfg.run.flush_denormal and not torch.set_flush_denormal(True):
        print("run.flush_denormal: this CPU cannot flush subnormal floats (needs SSE3); continuing without")
    dev = cfg.run.device
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using the CPU")
        dev = "cpu"
    return torch.device(dev)


def prepare_data(cfg: Config, log=print):
    """Cache the configured videos and paintings (or make synthetic ones) and split off validation data."""
    d = cfg.data
    if d.synthetic:
        videos, paintings = make_synthetic(Path(d.cache_dir) / "synthetic", seed=cfg.run.seed)
    else:
        vfiles = list_files(d.video_dirs, VIDEO_EXTS)
        pfiles = list_files(d.painting_dirs, IMAGE_EXTS)
        if not vfiles:
            raise SystemExit(f"No videos found in {d.video_dirs}. Run scripts/get_davis.py or point "
                             f"data.video_dirs at a folder of videos.")
        if not pfiles:
            log(f"WARNING: no paintings in {d.painting_dirs}: training on video only. The decoder will "
                f"then draw painted textures poorly (run scripts/get_paintings.py).")
        videos = cache_videos(vfiles, d.cache_dir, d.frame_size, d.max_frames, log=log)
        paintings = cache_paintings(pfiles, d.cache_dir, d.painting_size, log=log)
    return split_data(videos, paintings, d.val_videos, d.val_paintings, cfg.run.seed)


def make_samplers(cfg: Config, split, clip_len: int | None = None):
    """Clip samplers for training (videos and paintings mixed), held-out video and held-out paintings."""
    d = cfg.data
    T = clip_len or d.clip_len
    kw = dict(clip_len=T, crop=d.crop, strides=tuple(d.strides), scale=(d.scale_min, 1.0))
    train = ClipSampler(split.train_videos, split.train_paintings, painting_ratio=d.painting_ratio, **kw)
    val_v = ClipSampler(split.val_videos, [], painting_ratio=0.0, **kw)
    val_p = ClipSampler([], split.val_paintings, painting_ratio=1.0, **kw)
    return train, val_v, val_p


def _worker_init(_):
    torch.set_num_threads(1)  # data workers only resize and warp; leave the cores to the training step


def batches(sampler: ClipSampler, batch: int, workers: int, seed: int):
    """Infinite iterator of (clips float (B, T, 3, H, W) in [0, 1], is_painting (B,))."""
    loader = torch.utils.data.DataLoader(
        ClipStream(sampler, seed), batch_size=batch, num_workers=workers, worker_init_fn=_worker_init,
        persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None,
    )
    for clips, is_p in loader:
        yield clips.float() / 255, is_p


def cosine_lr(step: int, warmup: int, total: int, floor: float = 0.05) -> float:
    """Learning-rate factor: linear warm-up to 1, then cosine decay to `floor` at `total` steps."""
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))


def begin_stage(cfg: Config, stage: str, description: str, resume: str | None,
                mlflow: MlflowSettings | None = None):
    """What every stage does first: set up (seeds, threads, device), load the checkpoint to resume from, if any,
    and open the stage's dashboard run (the same run again when resuming), mirrored to MLflow when `mlflow` is given
    and enabled (tracking.py). Returns (device, checkpoint or None, run)."""
    device = setup(cfg)
    ck = torch.load(resume, map_location="cpu", weights_only=False) if resume else None
    from trainboard import Run

    run_id = ck["run_id"] if ck else None
    cfg_dict = cfg.to_dict()
    cfg_dict["environment"] = {"torch": torch.__version__, "threads": torch.get_num_threads(),
                               "device": cfg.run.device, "python": platform.python_version()}
    run = Run(cfg.run.logdir, name=cfg.run.name or stage, experiment=EXPERIMENT, config=cfg_dict,
              description=description, tags=[stage, cfg.encoder.kind], run_id=run_id, resume=run_id is not None)
    if mlflow is not None and mlflow.enabled:
        run = MlflowRun(run, mlflow, stage, description, Path(cfg.run.ckpt_dir), tags={"encoder": cfg.encoder.kind})
    return device, ck, run


def encoder_spec(cfg: Config) -> dict:
    """Keyword arguments that rebuild the configured encoder (kept in decoder checkpoints)."""
    e = cfg.encoder
    return dict(kind=e.kind, variant=e.variant, pretrained=e.pretrained, checkpoint=e.checkpoint, stage=e.stage)


def make_optimizer(params, sc, ck: dict | None, **modules: torch.nn.Module):
    """AdamW with warm-up + cosine decay, from a stage's config section `sc` (lr, weight_decay, warmup, steps).
    When resuming, load each module from ck[<its keyword>], then the optimizer and the schedule.
    Returns (optimizer, scheduler, first step)."""
    opt = torch.optim.AdamW(params, lr=sc.lr, weight_decay=sc.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, sc.warmup, sc.steps))
    if not ck:
        return opt, sched, 0
    for key, module in modules.items():
        module.load_state_dict(ck[key])
    opt.load_state_dict(ck["optimizer"])
    sched.load_state_dict(ck["scheduler"])
    return opt, sched, ck["step"]


def optim_step(opt, sched, loss: torch.Tensor, clip: float) -> torch.Tensor:
    """Backward, clip the gradient norm at `clip`, step the optimizer and the schedule. Returns the norm before
    clipping."""
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], clip)
    opt.step()
    sched.step()
    return norm


@torch.no_grad()
def gain_over_copy(E, stats, P, clips: torch.Tensor, device) -> tuple[float, torch.Tensor]:
    """How much better P_dyn predicts the next latent of held-out clips than copying the last one: copy error /
    prediction error (above 1 = it knows something about motion). Also returns the clips' latents."""
    E.eval(), P.eval()
    z = encode_clips(E, stats, clips.to(device))
    pred, tgt, copy_ = P.rollout_pairs(z)
    E.train(), P.train()
    return (copy_ - tgt).square().mean().item() / max((pred - tgt).square().mean().item(), 1e-12), z


def encode_clips(E: Encoder, stats: LatentStats | None, x: torch.Tensor) -> torch.Tensor:
    """(B, T, 3, H, W) -> (B, T, C, h, w), standardised if stats is given."""
    b, t = x.shape[:2]
    z = E(x.flatten(0, 1))
    if stats is not None:
        z = stats.norm(z)
    return z.view(b, t, *z.shape[1:])


@torch.no_grad()
def fit_latent_stats(E: Encoder, it, n_batches: int, device) -> LatentStats:
    """Per-channel latent mean and std over n_batches training batches (drawn from the iterator `it`)."""
    stats = LatentStats(E.info.channels)
    zs = []
    for _ in range(n_batches):
        x, _ = next(it)
        zs.append(E(x.flatten(0, 1).to(device)).cpu())
    stats.fit(zs)
    return stats.to(device)


def save_ckpt(path: Path, payload: dict) -> None:
    """Write atomically (temp file, then rename): a crash never leaves half a checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def describe_encoder(run, E: Encoder) -> None:
    run.add_model("E encoder", E, trainable=False, role="encoder (video and style)", source=E.info.source,
                  description=E.info.description)


# ---------------------------------------------------------------------------- stage: decoder

DECODER_NOTE = """The decoder D learns to turn the encoder's latent maps (1/8 resolution) back into frames.
The encoder is reused frozen from open weights; D is trained here once and stays frozen in the semantic
stage, which trains the generator G on top of it. The preview pictures apply the closed-form baseline, a
Gaussian optimal-transport map of the clip's latents (no weights), and decode it with D.

How it learns, with no labels: encode a clip with the frozen encoder, add a little noise to the latents
(transport moves latents a bit, so D must render slightly moved latents cleanly), decode, and compare with
the clip itself (L1 + SSIM + distance in the encoder's own feature space).

What to watch: validation PSNR rising for video AND paintings (a big gap means the encoder dropped painted
appearance), the noisy-latent PSNR drop staying small, and the STWM preview images getting sharper."""


def define_decoder_metrics(run, cfg: Config) -> None:
    """Titles, explanations, goals and charts of everything the decoder stage logs."""
    dc = cfg.decoder
    m = run.define_metric
    m("decoder/loss", "Training loss", f"What the optimiser minimises: {dc.w_l1:g} L1 + {dc.w_ssim:g} (1 - SSIM) "
      f"+ {dc.w_feat:g} feature distance.", goal="min", group="Training losses", scale="log", headline=True)
    m("decoder/l1", "Pixel error (L1)", "Mean absolute difference between decoded and real pixels, on a 0-1 scale "
      "(0.02 is about 5 grey levels out of 255).", goal="min", group="Training losses", scale="log")
    m("decoder/ssim", "Structural similarity (SSIM)", "Local structure match between decoded and real frames "
      "(1 = identical). Catches blur that L1 forgives.", goal="max", group="Training losses")
    m("decoder/feat", "Feature distance", "Squared distance between E(decoded) and E(real) in standardised latent "
      "units. A perceptual loss computed with the frozen encoder itself, so no extra network or labels.",
      goal="min", group="Training losses", scale="log")
    m("val/psnr_video", "PSNR, held-out video", "Reconstruction quality on clips the decoder never trained on. "
      "+3 dB = half the squared error; ~25 dB looks soft, 30+ dB looks good.", goal="max", group="Validation",
      unit="dB", headline=True, chart="Reconstruction PSNR, held-out (video vs paintings)")
    m("val/psnr_painting", "PSNR, held-out paintings", "Same, on paintings moved by a synthetic camera. If it "
      "stays far below video, the encoder throws away painted appearance (the 'E too invariant' risk).",
      goal="max", group="Validation", unit="dB", headline=True,
      chart="Reconstruction PSNR, held-out (video vs paintings)")
    m("val/psnr_gap", "PSNR gap: video minus paintings", f"Gate: below {dc.gate_painting_gap_db:g} dB, "
      f"paintings are rendered about as well as real frames.", goal="min", group="Validation", unit="dB",
      target=dc.gate_painting_gap_db)
    m("val/noise_drop", f"PSNR lost with noisy latents (sigma {dc.eval_noise:g})", f"Transport moves latents off "
      f"the data; this measures how much a decoder suffers when latents are perturbed. Gate: below "
      f"{dc.gate_noise_drop_db:g} dB.", goal="min", group="Validation", unit="dB", target=dc.gate_noise_drop_db)
    m("val/ssim_video", "SSIM, held-out video", "", goal="max", group="Validation",
      chart="Reconstruction SSIM, held-out (video vs paintings)")
    m("val/ssim_painting", "SSIM, held-out paintings", "", goal="max", group="Validation",
      chart="Reconstruction SSIM, held-out (video vs paintings)")
    m("val/temporal_ratio", "Frame-to-frame change, output / input", "Mean absolute change between consecutive "
      "decoded frames divided by the same for the input clip. 1.0 = the decoder adds no flicker of its own; "
      "above 1 = it shimmers.", goal=None, group="Validation", target=1.0)
    m("preview/style_closed", "STWM: share of colour distance closed", "On a held-out clip and painting "
      f"at alpha = {cfg.transfer.alpha:g}: 1 - SWD(output, style) / SWD(input, style) on Lab pixels, before the "
      "colour finish. Higher = the latent transport alone moves colours toward the style.", goal="max",
      group="STWM preview")
    m("preview/edge_corr", "STWM: edges kept", "Correlation of edge maps between stylised output and "
      "input (1 = identical edges). Content preservation: should stay well above 0.5.", goal="max",
      group="STWM preview")
    m("optim/lr", "Learning rate", "Linear warm-up, then cosine decay to 5%.", group="Optimisation", scale="log")
    m("optim/grad_norm", "Gradient norm", f"Before clipping at {dc.grad_clip:g}. Spikes mean unstable steps.",
      group="Optimisation", scale="log")
    m("speed/frames_per_s", "Training throughput", "Frames processed per second (each step: batch_clips x "
      "clip_len frames).", goal="max", group="System", unit="frames/s")


@torch.no_grad()
def eval_decoder(E, stats, D, val_v, val_p, cfg: Config, device) -> tuple[dict[str, float], dict]:
    """D on the fixed held-out clips: PSNR and SSIM per kind, the PSNR lost when the latents are noisy (sigma =
    decoder.eval_noise, fixed seed) and D's own frame-to-frame change. Returns the metrics and, per kind,
    (input, decoded, decoded from noisy latents) for the sample grid."""
    D.eval()
    out: dict[str, float] = {}
    recon, drops = {}, []
    for name, x in (("video", val_v), ("painting", val_p)):
        if x is None:
            continue
        x = x.to(device)
        z = encode_clips(E, stats, x)
        xh = D(z)
        g = torch.Generator(device="cpu").manual_seed(0)
        xn = D(z + cfg.decoder.eval_noise * torch.randn(z.shape, generator=g).to(device))
        out[f"val/psnr_{name}"] = psnr(xh, x)
        out[f"val/ssim_{name}"] = float(ssim(xh.flatten(0, 1).clamp(0, 1), x.flatten(0, 1)))
        drops.append(out[f"val/psnr_{name}"] - psnr(xn, x))
        recon[name] = (x, xh, xn)
        if name == "video":
            d_out = (xh[:, 1:] - xh[:, :-1]).abs().mean().item()
            d_in = (x[:, 1:] - x[:, :-1]).abs().mean().item()
            out["val/temporal_ratio"] = d_out / max(d_in, 1e-6)
    if "val/psnr_video" in out and "val/psnr_painting" in out:
        out["val/psnr_gap"] = out["val/psnr_video"] - out["val/psnr_painting"]
    if drops:
        out["val/noise_drop"] = float(np.mean(drops))
    D.train()
    return out, recon


@torch.no_grad()
def stwm_preview(E, stats, D, clip: torch.Tensor, style: torch.Tensor, alphas, eps, device):
    """STWM on one held-out clip (T, 3, H, W) and style (3, h, w), decoded by D as it is now (no colour
    finish). Returns image rows (the input, then one per alpha) and two scores at alphas[-1]."""
    D.eval()
    zc = stats.norm(E(clip.to(device))).cpu()
    ot = fit_ot(zc, stats.norm(E(style[None].to(device))).cpu(), eps)
    rows = [list(to_uint8(clip))]
    for a in alphas:
        y = D(ot.apply(zc, a)[None].to(device))[0].cpu()
        rows.append(list(to_uint8(y)))
    closed = colour_closed(*(t.movedim(-3, -1).numpy() for t in (y.clamp(0, 1), clip, style)))
    edges = float(np.mean([edge_corr(a, b) for a, b in zip(rows[-1], rows[0])]))
    D.train()
    return rows, {"preview/style_closed": closed, "preview/edge_corr": edges}


def train_decoder(cfg: Config, resume: str | None = None, mlflow: MlflowSettings | None = None) -> Path:
    """Stage 'decoder': D learns to decode the frozen encoder's (noisy) latents. Resumes from a last.pt checkpoint
    if given; mirrored to MLflow with `mlflow` (configs/mlflow.yaml). Returns the path of the best checkpoint."""
    dc = cfg.decoder
    device, ck, run = begin_stage(cfg, "decoder", "Train the causal decoder D on the frozen encoder's latents.",
                                  resume, mlflow)
    with run:
        run.note("What this stage does", DECODER_NOTE)
        run.add_stage("data", "Prepare data", "Cache videos and paintings as arrays; hold out validation clips.")
        run.add_stage("stats", "Measure latents", "Per-channel mean and std of the frozen encoder's latents.")
        run.add_stage("decoder", "Train decoder D", "Reconstruction with noisy latents.", total_steps=dc.steps)
        define_decoder_metrics(run, cfg)

        run.start_stage("data")
        split = prepare_data(cfg, log=run.event)
        train_s, val_vs, val_ps = make_samplers(cfg, split)
        run.event(f"{len(split.train_videos)} training videos, {len(split.val_videos)} validation videos, "
                  f"{len(split.train_paintings)} training paintings, {len(split.val_paintings)} validation paintings.")
        val_v = fixed_clips(val_vs, dc.val_clips, "video", seed=123) if split.val_videos else None
        val_p = fixed_clips(val_ps, dc.val_clips, "painting", seed=321) if split.val_paintings else None
        run.end_stage("data")

        spec = encoder_spec(cfg)
        E = build_encoder(**spec).to(device)
        describe_encoder(run, E)
        it = batches(train_s, dc.batch_clips, cfg.data.workers, cfg.run.seed + (ck["step"] if ck else 0))

        run.start_stage("stats")
        stats = (LatentStats.from_state(E.info.channels, ck["stats"]).to(device) if ck
                 else fit_latent_stats(E, it, dc.stats_batches, device))
        run.event(f"Latent channels: {E.info.channels}; raw std ranges {stats.std.min():.3g} to {stats.std.max():.3g}.")
        run.end_stage("stats")

        dargs = dict(widths=list(dc.widths), blocks=list(dc.blocks), expand=dc.expand, temporal=dc.temporal)
        D = CausalDecoder(E.info.channels, **dargs).to(device)
        run.add_model("D decoder", D, role="decoder", source="trained in this run",
                      description="Causal convolutional decoder: depthwise 7x7, previous frame's features, "
                                  "pointwise layers; bilinear x2 upsampling. No attention.")
        run.add_model("T transport", 0, trainable=False, role="style transfer",
                      source="closed form (no weights)", description="Clip-level Gaussian optimal-transport map "
                      "in latent space, recomputed for every clip and style; alpha slides along the path.")
        opt, sched, start = make_optimizer(D.parameters(), dc, ck, decoder=D)
        best = -1e9
        if ck:
            best = ck.get("best", best)
            run.event(f"Resumed from {resume} at step {start}.")

        ck_dir = Path(cfg.run.ckpt_dir) / "decoder" / run.id

        def payload(step: int) -> dict:
            return dict(kind="decoder", step=step, best=best, run_id=run.id, config=cfg.to_dict(),
                        encoder_spec=spec, stats=stats.state_dict(), decoder=D.state_dict(),
                        decoder_args=dargs, optimizer=opt.state_dict(), scheduler=sched.state_dict())

        run.set_gate("Paintings reconstruct like video", "pending", threshold=f"gap < {dc.gate_painting_gap_db:g} dB",
                     description="Held-out paintings decode almost as well as held-out frames: the frozen encoder "
                                 "keeps painted appearance, so style statistics measured with it are meaningful.")
        run.set_gate("Noisy latents still decode sharply", "pending", threshold=f"drop < {dc.gate_noise_drop_db:g} dB",
                     description="Transport moves latents away from the data; D must still render them cleanly.")

        preview_style = None
        if split.val_paintings:
            p = np.load(split.val_paintings[0])
            s = min(p.shape[:2])
            preview_style = F.interpolate(to_tensor(p[:s, :s])[None], size=(2 * cfg.data.crop,) * 2, mode="area")[0]

        run.start_stage("decoder", total_steps=dc.steps)
        D.train()
        t_last, frames_since = time.time(), 0
        for step in range(start, dc.steps):
            x, _ = next(it)
            x = x.to(device)
            with torch.no_grad():
                z = encode_clips(E, stats, x)
            sigma = torch.rand(x.shape[0], 1, 1, 1, 1, device=device) * dc.noise_max
            xh = D(z + sigma * torch.randn_like(z))
            flat_h, flat_x = xh.flatten(0, 1), x.flatten(0, 1)
            l1 = (flat_h - flat_x).abs().mean()
            s = ssim(flat_h.clamp(0, 1), flat_x)
            feat = (stats.norm(E(flat_h.clamp(0, 1))) - z.flatten(0, 1)).square().mean() if dc.w_feat > 0 else l1 * 0
            loss = dc.w_l1 * l1 + dc.w_ssim * (1 - s) + dc.w_feat * feat
            gn = optim_step(opt, sched, loss, dc.grad_clip)
            frames_since += x.shape[0] * x.shape[1]

            if step % dc.log_every == 0 or step == dc.steps - 1:
                now = time.time()
                vals = {"decoder/loss": loss.item(), "decoder/l1": l1.item(), "decoder/ssim": s.item(),
                        "decoder/feat": feat.item(), "optim/lr": sched.get_last_lr()[0], "optim/grad_norm": gn.item()}
                if now > t_last:
                    vals["speed/frames_per_s"] = frames_since / (now - t_last)
                t_last, frames_since = now, 0
                run.log(vals, step=step)
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"loss is {loss.item()} at step {step}")

            last = step == dc.steps - 1
            if step % dc.eval_every == 0 or last:
                ev, recon = eval_decoder(E, stats, D, val_v, val_p, cfg, device)
                run.log(ev, step=step)
                if "val/psnr_gap" in ev:
                    ok = ev["val/psnr_gap"] < dc.gate_painting_gap_db
                    run.set_gate("Paintings reconstruct like video", "pass" if ok else "fail",
                                 value=round(ev["val/psnr_gap"], 2), threshold=f"gap < {dc.gate_painting_gap_db:g} dB",
                                 description="Held-out paintings decode almost as well as held-out frames.")
                if "val/noise_drop" in ev:
                    ok = ev["val/noise_drop"] < dc.gate_noise_drop_db
                    run.set_gate("Noisy latents still decode sharply", "pass" if ok else "fail",
                                 value=round(ev["val/noise_drop"], 2), threshold=f"drop < {dc.gate_noise_drop_db:g} dB",
                                 description="Transport moves latents away from the data; D must still render them.")
                score = np.mean([ev.get("val/psnr_video", 0), ev.get("val/psnr_painting", ev.get("val/psnr_video", 0))])
                if score > best:
                    best = score
                    save_ckpt(ck_dir / "best.pt", payload(step + 1))
                    shutil.copyfile(ck_dir / "best.pt", Path(cfg.run.ckpt_dir) / "decoder.pt")

                if step % dc.sample_every == 0 or last:
                    rows = [[to_uint8(f) for f in (xv[i, 0], xh_[i, 0], xn_[i, 0], xv[i, -1], xh_[i, -1])]
                            for xv, xh_, xn_ in recon.values() for i in range(min(2, xv.shape[0]))]
                    if rows:
                        run.log_image("Reconstruction", grid_image(rows), step=step,
                                      caption="Columns: input frame 1, decoded, decoded from noisy latents, input "
                                              "last frame, decoded. Rows: held-out video clips, then paintings.")
                    if val_v is not None and preview_style is not None:
                        prow, pscores = stwm_preview(E, stats, D, val_v[0], preview_style,
                                                            [0.5 * cfg.transfer.alpha, cfg.transfer.alpha, 1.0],
                                                            cfg.transfer.eps, device)
                        thumb = to_uint8(F.interpolate(preview_style[None], size=prow[0][0].shape[:2], mode="area")[0])
                        img = grid_image([[thumb] + r for r in prow])
                        run.log_image("STWM preview", img, step=step,
                                      caption=f"Left: the style (a held-out painting). Rows: input clip, then "
                                              f"stylised at alpha = {0.5 * cfg.transfer.alpha:g}, "
                                              f"{cfg.transfer.alpha:g} and 1, decoded by the decoder as it is now "
                                              f"(no colour finish).")
                        run.log(pscores, step=step)

            if (step + 1) % dc.ckpt_every == 0 or last:
                save_ckpt(ck_dir / "last.pt", payload(step + 1))
        run.end_stage("decoder")
        run.event(f"Best checkpoint: {ck_dir / 'best.pt'} (copied to {Path(cfg.run.ckpt_dir) / 'decoder.pt'}).")
    return ck_dir / "best.pt"


# ---------------------------------------------------------------------------- stage: dynamics (optional)


def train_dynamics(cfg: Config, decoder_ckpt: str | None = None, resume: str | None = None) -> Path:
    """Optional stage: train P_dyn on the frozen encoder's latents, reusing a decoder checkpoint's latent statistics
    when there is one. Returns the path of the last checkpoint."""
    dy = cfg.dynamics
    device, ck, run = begin_stage(cfg, "dynamics", "Optional: train the world model P_dyn on frozen latents "
                                  "(predict the next latent from the last two).", resume)
    with run:
        run.note("What this stage does", "P_dyn predicts the next latent map from the previous two. It starts as "
                 "'copy the last latent' and every step of training is measured against that baseline. The "
                 "closed-form transfer does not need it; it shows how predictable (world-model-like) the frozen latent "
                 "is, and the planned energy-minimisation transfer uses it where optical flow fails.")
        m = run.define_metric
        m("dynamics/loss", "Prediction error", "Mean squared error between predicted and real next latents "
          "(standardised units).", goal="min", group="Training", scale="log", headline=True)
        m("dynamics/copy", "Copy-last error", "The same error for the trivial guess 'nothing moves'.", goal="min",
          group="Training", scale="log")
        m("val/gain_over_copy", "Gain over copying", "Copy-last error divided by prediction error on held-out video. "
          "Above 1 = the model has learned something about motion. Gate: above 1.05.", goal="max", group="Validation",
          headline=True, target=1.05)
        m("optim/lr", "Learning rate", "", group="Optimisation", scale="log")
        run.add_stage("data", "Prepare data")
        run.add_stage("dynamics", "Train P_dyn", total_steps=dy.steps)
        run.start_stage("data")
        split = prepare_data(cfg, log=run.event)
        clip_len = max(cfg.data.clip_len, dy.history + 2)
        train_s, val_vs, _ = make_samplers(cfg, split, clip_len=clip_len)
        train_s.painting_ratio = 0.0  # world dynamics are learned from real motion only
        val_v = fixed_clips(val_vs, 8, "video", seed=123)
        run.end_stage("data")

        E = build_encoder(**encoder_spec(cfg)).to(device)
        describe_encoder(run, E)
        it = batches(train_s, dy.batch_clips, cfg.data.workers, cfg.run.seed)
        if decoder_ckpt and Path(decoder_ckpt).exists():
            state = torch.load(decoder_ckpt, map_location="cpu", weights_only=False)["stats"]
            stats = LatentStats.from_state(E.info.channels, state).to(device)
        else:
            stats = fit_latent_stats(E, it, 8, device)
        P = Dynamics(E.info.channels, dy.width, dy.blocks, dy.history).to(device)
        run.add_model("P_dyn world model", P, role="dynamics", source="trained in this run")
        opt, sched, start = make_optimizer(P.parameters(), dy, ck, dynamics=P)
        run.set_gate("World model beats copying", "pending", threshold="gain > 1.05",
                     description="P_dyn predicts held-out latents better than 'nothing moves'.")
        ck_dir = Path(cfg.run.ckpt_dir) / "dynamics" / run.id
        run.start_stage("dynamics", total_steps=dy.steps)
        for step in range(start, dy.steps):
            x, _ = next(it)
            with torch.no_grad():
                z = encode_clips(E, stats, x.to(device))
            pred, tgt, copy_ = P.rollout_pairs(z)
            loss = (pred - tgt).square().mean()
            optim_step(opt, sched, loss, 1.0)
            if step % dy.log_every == 0:
                run.log({"dynamics/loss": loss.item(), "dynamics/copy": (copy_ - tgt).square().mean().item(),
                         "optim/lr": sched.get_last_lr()[0]}, step=step)
            last = step == dy.steps - 1
            if step % dy.eval_every == 0 or last:
                gain, _ = gain_over_copy(E, stats, P, val_v, device)
                run.log({"val/gain_over_copy": gain}, step=step)
                run.set_gate("World model beats copying", "pass" if gain > 1.05 else "fail", value=round(gain, 3),
                             threshold="gain > 1.05", description="P_dyn predicts held-out latents better than "
                             "'nothing moves'.")
            if (step + 1) % dy.ckpt_every == 0 or last:
                save_ckpt(ck_dir / "last.pt", dict(kind="dynamics", step=step + 1, run_id=run.id, config=cfg.to_dict(),
                                                   dynamics=P.state_dict(), stats=stats.state_dict(),
                                                   optimizer=opt.state_dict(), scheduler=sched.state_dict()))
        run.end_stage("dynamics")
    return ck_dir / "last.pt"


# ---------------------------------------------------------------------------- stage: jepa (fallback)


def train_jepa(cfg: Config, resume: str | None = None) -> Path:
    """Fallback stage: train the encoder E and P_dyn from scratch as a JEPA world model (next-latent prediction
    + SIGReg against collapse). Returns the path of the last checkpoint (usable as encoder.checkpoint)."""
    jc = cfg.jepa
    device, ck, run = begin_stage(cfg, "jepa", "Fallback: train the encoder E and world model P_dyn from scratch "
                                  "as a JEPA (next-latent prediction + SIGReg). Only if the frozen open-weight "
                                  "encoder fails its gates.", resume)
    with run:
        run.note("What this stage does", "A JEPA world model in the LeWorldModel recipe: encode every frame, predict "
                 "the next frame's latent from the last two with P_dyn, and minimise the prediction error. Alone that "
                 "would collapse (a constant latent predicts itself perfectly), so SIGReg pushes the latents of each "
                 "batch towards an isotropic Gaussian. No EMA target, no stop-gradient, no pixel reconstruction, and "
                 "no colour augmentation (the encoder must keep colour for style statistics).")
        m = run.define_metric
        m("jepa/loss", "Total loss", "prediction + SIGReg terms", goal="min", group="Training", scale="log")
        m("jepa/pred", "Prediction error", "MSE between predicted and real next latents.", goal="min",
          group="Training", scale="log", headline=True)
        m("jepa/sigreg", "SIGReg (pooled)", "Epps-Pulley distance of pooled embeddings from N(0, I) along random "
          "directions. Falls as the latents spread out; a collapse makes it jump.", goal="min", group="Training",
          scale="log")
        m("jepa/sigreg_local", "SIGReg (per position)", "The same on individual latent vectors (the design's proposal: "
          "keeps the per-position covariance well conditioned for transport).", goal="min", group="Training",
          scale="log")
        m("val/gain_over_copy", "Gain over copying", "Copy-last error / prediction error on held-out video. Gate: "
          "above 1.05.", goal="max", group="Validation", target=1.05, headline=True)
        m("val/rank_ratio", "Effective rank / channels", "RankMe of per-position latents divided by the channel "
          "count. 1 = every direction used; near 0 = collapse. Gate: above 0.25.", goal="max", group="Validation",
          target=0.25, headline=True)
        m("optim/lr", "Learning rate", "", group="Optimisation", scale="log")
        run.add_stage("data", "Prepare data")
        run.add_stage("jepa", "Train E + P_dyn", total_steps=jc.steps)
        run.start_stage("data")
        split = prepare_data(cfg, log=run.event)
        train_s, val_vs, _ = make_samplers(cfg, split, clip_len=jc.clip_len)
        val_v = fixed_clips(val_vs, 8, "video", seed=123)
        run.end_stage("data")

        E = JEPAEncoder(frozen=False).to(device)
        P = Dynamics(E.info.channels, cfg.dynamics.width, cfg.dynamics.blocks, cfg.dynamics.history).to(device)
        reg = SIGReg(jc.sigreg_proj, jc.sigreg_knots).to(device)
        run.add_model("E encoder", E, role="encoder", source="trained in this run", description=E.info.description)
        run.add_model("P_dyn world model", P, role="predictor", source="trained in this run")
        opt, sched, start = make_optimizer(list(E.parameters()) + list(P.parameters()), jc, ck, encoder=E, dynamics=P)
        it = batches(train_s, jc.batch_clips, cfg.data.workers, cfg.run.seed + start)
        ck_dir = Path(cfg.run.ckpt_dir) / "jepa" / run.id
        run.set_gate("Latents do not collapse", "pending", threshold="rank ratio > 0.25")
        run.set_gate("World model beats copying", "pending", threshold="gain > 1.05")
        run.start_stage("jepa", total_steps=jc.steps)
        for step in range(start, jc.steps):
            x, _ = next(it)
            s = encode_clips(E, None, x.to(device))                     # (B, T, C, h, w)
            pred, tgt, _ = P.rollout_pairs(s)
            l_pred = (pred - tgt).square().mean()
            pooled = s.mean((-2, -1)).transpose(0, 1)                   # (T, B, C)
            l_sig = reg(pooled)
            b, t, c, h, w = s.shape
            idx = torch.randint(0, h * w, (jc.local_positions,), device=device)
            local = s.flatten(-2)[..., idx].permute(1, 0, 3, 2).reshape(t, b * jc.local_positions, c)
            l_loc = reg(local) if jc.local_sigreg_weight > 0 else l_pred * 0
            loss = l_pred + jc.sigreg_weight * l_sig + jc.local_sigreg_weight * l_loc
            optim_step(opt, sched, loss, 1.0)
            if step % jc.log_every == 0:
                run.log({"jepa/loss": loss.item(), "jepa/pred": l_pred.item(), "jepa/sigreg": l_sig.item(),
                         "jepa/sigreg_local": l_loc.item(), "optim/lr": sched.get_last_lr()[0]}, step=step)
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"loss is {loss.item()} at step {step}")
            last = step == jc.steps - 1
            if step % jc.eval_every == 0 or last:
                gain, zv = gain_over_copy(E, None, P, val_v, device)
                vecs = zv.movedim(2, -1).reshape(-1, zv.shape[2])
                rr = effective_rank(vecs[torch.randperm(vecs.shape[0])[:4096]]) / zv.shape[2]
                run.log({"val/gain_over_copy": gain, "val/rank_ratio": rr}, step=step)
                run.set_gate("Latents do not collapse", "pass" if rr > 0.25 else "fail", value=round(rr, 3),
                             threshold="rank ratio > 0.25", description="RankMe of latents / channels.")
                run.set_gate("World model beats copying", "pass" if gain > 1.05 else "fail", value=round(gain, 3),
                             threshold="gain > 1.05", description="P_dyn beats 'nothing moves' on held-out video.")
            if (step + 1) % jc.ckpt_every == 0 or last:
                save_ckpt(ck_dir / "last.pt", dict(kind="jepa", step=step + 1, run_id=run.id, config=cfg.to_dict(),
                                                   encoder=E.state_dict(), dynamics=P.state_dict(),
                                                   optimizer=opt.state_dict(), scheduler=sched.state_dict()))
        run.end_stage("jepa")
        run.event(f"To use this encoder: --set encoder.kind=jepa --set encoder.checkpoint={ck_dir / 'last.pt'}")
    return ck_dir / "last.pt"
