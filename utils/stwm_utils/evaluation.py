"""The gate check every STWM version runs on held-out data (each version's scripts/evaluate.py).

Every (video, style) pair is stylised and scored: flicker relative to the input (gate <= 1.3),
edges kept (gate >= 0.5) and, with two or more styles, the reference swap (each output must be
closest to its own style). Only how a version stylises differs, so a version's evaluate.py adds
its own options and calls `run` with them; the data, the scores, the gates and the dashboard
are the same for all.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .data import IMAGE_EXTS, VIDEO_EXTS, crop_to_multiple, list_files, read_image, read_video
from .metrics import lab_cloud, sliced_w2, transfer_scores
from .scripting import grid_image
from .training import EXPERIMENT, prepare_data


def first(items: list, n: int) -> list:
    """The first n items (all of them for n <= 0)."""
    return items[:n] if n > 0 else items


def add_args(p: argparse.ArgumentParser, chunk: int, cache_mb: float) -> argparse._ArgumentGroup:
    """The options every evaluate.py has; returns the "transfer" group for the version's own options."""
    data = p.add_argument_group("data", "each defaults to the test set of the config (../datasets/davis/test/...), or to the "
                                "validation split when it is empty")
    data.add_argument("--videos", nargs="+", default=None, metavar="PATH", help="video files or folders")
    data.add_argument("--styles", nargs="+", default=None, metavar="PATH", help="style images or folders")
    data.add_argument("--max-videos", type=int, default=3, metavar="N",
                      help="use the first N videos, 0 = all (default: %(default)s)")
    data.add_argument("--max-styles", type=int, default=3, metavar="N",
                      help="use the first N styles, 0 = all (default: %(default)s)")
    data.add_argument("--frames", type=int, default=48, metavar="N",
                      help="frames per video (default: %(default)s)")
    data.add_argument("--size", type=int, default=256, metavar="PX",
                      help="short side of the evaluated frames, in pixels (default: %(default)s)")

    model = p.add_argument_group("model and config")
    model.add_argument("--ckpt", default="checkpoints/decoder.pt", metavar="PATH",
                       help="decoder checkpoint from `train.py decoder` (default: %(default)s)")
    model.add_argument("--config", default="configs/stwm.toml", metavar="PATH",
                       help="config for the device, the test set and the dashboard folder (default: %(default)s)")
    model.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                       help="override a config value, e.g. --set run.device=cuda (repeatable)")

    tr = p.add_argument_group("transfer")
    tr.add_argument("--alpha", type=float, default=None, metavar="A",
                    help="style strength, as in stylize.py (default: transfer.alpha of the config)")

    perf = p.add_argument_group("speed and memory")
    perf.add_argument("--chunk", type=int, default=chunk, metavar="N",
                      help="frames per encoder batch; more = more memory, rarely faster on a CPU "
                           "(default: %(default)s)")
    perf.add_argument("--cache-mb", type=float, default=cache_mb, metavar="MB",
                      help="keep the latents (float16) and encode once when they need at most this many MB; "
                           "0 = always encode twice (default: %(default)g)")
    return tr


def run(a: argparse.Namespace, cfg, model, options: dict, setting: str = "") -> None:
    """Stylise every (video, style) pair with `model.stylize(..., **options)`, score it, log it, set the gates.

    setting: how the version describes its options in captions (e.g. ", bands 0 4 16"), empty for none.
    """
    alpha = cfg.transfer.alpha if a.alpha is None else a.alpha

    from trainboard import Run

    vfiles = first(list_files(a.videos or cfg.data.test_video_dirs, VIDEO_EXTS), a.max_videos)
    sfiles = first(list_files(a.styles or cfg.data.test_painting_dirs, IMAGE_EXTS), a.max_styles)
    if a.videos and not vfiles:
        sys.exit(f"no videos found in {a.videos}")
    if a.styles and not sfiles:
        sys.exit(f"no style images found in {a.styles}")
    split = None if vfiles and sfiles else prepare_data(cfg)
    if vfiles:
        source_v = "given" if a.videos else "test set"
        videos = [(f.stem, crop_to_multiple(np.stack(read_video(f, short=a.size, max_frames=a.frames)[0]), model.stride))
                  for f in vfiles]
    else:
        source_v = "validation split"
        print(f"no test videos in {cfg.data.test_video_dirs}: using the validation videos of the training data")
        videos = [(v.stem, crop_to_multiple(np.load(v, mmap_mode="r")[lo:min(hi, lo + a.frames)], model.stride))
                  for v, lo, hi in first(split.val_videos, a.max_videos)]
    if sfiles:
        source_s = "given" if a.styles else "test set"
        styles = [(f.stem, read_image(f, short=cfg.transfer.style_size)) for f in sfiles]
    else:
        source_s = "validation split"
        print(f"no test paintings in {cfg.data.test_painting_dirs}: using the validation paintings of the training data")
        styles = [(s.stem, np.load(s)) for s in first(split.val_paintings, a.max_styles)]
    if not videos or not styles:
        sys.exit("nothing to evaluate: no videos or no styles found")
    print(f"evaluating {len(videos)} videos ({source_v}) x {len(styles)} styles ({source_s}) at alpha {alpha:g}")

    with Run(cfg.run.logdir, name=cfg.run.name or "evaluate-stwm", experiment=EXPERIMENT,
             config={**cfg.to_dict(), "eval": {"ckpt": a.ckpt, "alpha": alpha, **options,
                                               "videos": [v for v, _ in videos], "styles": [s for s, _ in styles]}},
             description="STWM on held-out videos and styles: flicker, edges, reference swap.",
             tags=["evaluate"]) as run:
        run.note("How to read this", "Each step is one (video, style) pair. The gates are the ones the design "
                 "sets for STWM. Flicker 1.0 means as steady as the input; above 1.3 is visible. A failed "
                 "reference swap means outputs do not depend on which style you give, i.e. no real transfer.")
        run.define_metric("eval/flicker", "Flicker relative to input", "Gate: at most 1.3.", goal="min",
                          group="STWM", target=1.3, headline=True)
        run.define_metric("eval/edges", "Edges kept", "Correlation of edge maps with the input. Gate: at least 0.5.",
                          goal="max", group="STWM", target=0.5, headline=True)
        run.define_metric("eval/colour_closed", "Colour distance closed", "1 - SWD(output, style) / SWD(input, "
                          "style) in Lab, after the colour finish.", goal="max", group="STWM")
        run.start_stage("eval", total_steps=len(videos) * len(styles))
        outs: dict[tuple[int, int], np.ndarray] = {}
        flick, edges = [], []
        for vi, (vname, src) in enumerate(videos):
            src = np.ascontiguousarray(src)
            every = max(1, len(src) // 4)
            rows = [list(src[::every][:4])]
            for si, (sname, style) in enumerate(styles):
                res = model.stylize(src, style, alpha=alpha, chunk=a.chunk, cache_mb=a.cache_mb, **options)
                outs[vi, si] = res.frames
                f, e, closed = transfer_scores(res.frames, src, style)
                flick.append(f)
                edges.append(e)
                run.log({"eval/flicker": f, "eval/edges": e, "eval/colour_closed": closed},
                        step=vi * len(styles) + si)
                run.event(f"{vname} x {sname}: flicker {f:.3f}, edges {e:.2f}, colour closed {closed:.2f}")
                rows.append(list(res.frames[::every][:4]))
            run.log_image(f"{vname}", grid_image(rows), step=vi,
                          caption=f"Row 1: input. Then one row per style ({', '.join(s for s, _ in styles)}), "
                                  f"alpha {alpha:g}{setting}.")

        worst_f = max(flick)
        run.set_gate("Flicker at most 1.3", "pass" if worst_f <= 1.3 else "fail", value=round(worst_f, 3),
                     threshold="<= 1.3 (worst pair)", description="Stylised clips are as steady as the input, "
                     "up to the margin calibrated in world-diffusion-model.")
        worst_e = min(edges)
        run.set_gate("Edges kept", "pass" if worst_e >= 0.5 else "warn", value=round(worst_e, 3),
                     threshold=">= 0.5 (worst pair)", description="Content structure survives the transfer.")
        if len(styles) >= 2:
            clouds, ok = [lab_cloud(s) for _, s in styles], 0
            for (_, si), out in outs.items():
                oc = lab_cloud(out)
                ok += int(np.argmin([sliced_w2(oc, c) for c in clouds]) == si)
            run.set_gate("Reference swap changes the output", "pass" if ok == len(outs) else "fail",
                         value=f"{ok}/{len(outs)}", threshold="every output nearest its own style",
                         description="Each output is closer to the style it was given than to the other styles.")
        run.end_stage("eval")
    print(f"flicker worst {worst_f:.3f}, edges worst {worst_e:.3f}; see the dashboard for details")
