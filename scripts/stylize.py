"""Move a video or an image into the world of one or more reference images, object by object."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stwm.config import StylizeCfg, load_config  # noqa: E402
from stwm.pipeline import SemanticSTWM  # noqa: E402
from stwm.semantic import draw_entities  # noqa: E402
from stwm_utils.data import read_image, read_video, write_image, write_video  # noqa: E402
from stwm_utils.metrics import rel_warp  # noqa: E402
from stwm_utils.scripting import contact_sheet, setup_logging  # noqa: E402

log = logging.getLogger("stylize")
D = StylizeCfg()

EXAMPLES = """examples:
  uv run scripts/stylize.py --video datasets/test/video/davis-car-roundabout.avi --style medieval.jpg
  uv run scripts/stylize.py --image street.jpg --style forest.jpg --cutoff-fraction 0.05 0.1 0.25
  uv run scripts/stylize.py --video clip.avi --style a.jpg b.jpg c.jpg            # one world from three images
  uv run scripts/stylize.py --video clip.avi --style a.jpg --slack 2 --background-fraction 0.3
  uv run scripts/stylize.py --video clip.avi --style a.jpg --strength 0.5 --colour 0.5
  uv run scripts/stylize.py --image street.jpg --style forest.jpg --seed 1         # another plausible detail"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    io = p.add_argument_group("input and output")
    src = io.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", metavar="PATH", help="the video to move (any format OpenCV reads)")
    src.add_argument("--image", metavar="PATH", help="the image to move")
    io.add_argument("--style", nargs="+", required=True, metavar="PATH",
                    help="reference image(s): together they pick the world (statistics and grain, no layout)")
    io.add_argument("--ckpt", default="checkpoints/semantic.pt", metavar="PATH",
                    help="checkpoint written by `train.py semantic`. Default: %(default)s")
    io.add_argument("--out", default="outputs", metavar="DIR",
                    help="folder for the results, the contact sheet and the scores. Default: %(default)s")
    io.add_argument("--config", default="configs/semantic.toml", metavar="PATH",
                    help="config whose [stylize] section gives every default below. Default: %(default)s")
    io.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set stylize.walk_steps=8 (repeatable). Default: none")

    sh = p.add_argument_group("shape: how much of each object survives")
    sh.add_argument("--cutoff-fraction", type=float, nargs="+", metavar="F",
                    help="each entity keeps its structure coarser than F x its thickness; several values = one "
                         f"result each. 0.05 keeps parts, 0.25 only the outline. Default: {D.cutoff_fraction}")
    sh.add_argument("--background-fraction", type=float, metavar="F",
                    help="the same for the background entity; < 0 = --cutoff-fraction. "
                         f"Default: {D.background_fraction}")
    sh.add_argument("--cutoff-min", type=float, metavar="CELLS",
                    help="smallest cutoff, in latent cells (8 px); 0 = the smallest G was trained on. "
                         f"Default: {D.cutoff_min}")
    sh.add_argument("--cutoff-max", type=float, metavar="CELLS",
                    help=f"largest cutoff; 0 = the largest G was trained on. Default: {D.cutoff_max}")
    sh.add_argument("--slack", type=int, metavar="CELLS",
                    help=f"cells an outline may move; 0 = exact outlines. Default: {D.slack}")

    wd = p.add_argument_group("world")
    wd.add_argument("--strength", type=float, metavar="S",
                    help=f"0 = the input after the transport, 1 = the generator's full result. Default: {D.strength}")
    wd.add_argument("--no-shift", dest="shift", action="store_const", const=False,
                    help="skip the zero-weight transport of the clip's statistics to the world's. Default: shift")
    wd.add_argument("--colour", type=float, metavar="B",
                    help=f"MKL colour finish toward the first reference, 0 = off, 1 = full. Default: {D.colour}")
    wd.add_argument("--seed", type=int, metavar="N",
                    help="the world texture, drawn once per clip and carried along the motion; another seed gives "
                         f"another plausible detail. Default: {D.seed}")

    en = p.add_argument_group("entities")
    en.add_argument("--entities", type=int, metavar="K",
                    help=f"entities per window; 0 = automatic (the most persistent cut). Default: {D.entities}")
    en.add_argument("--max-entities", type=int, metavar="K",
                    help=f"upper bound of the automatic cut. Default: {D.max_entities}")
    en.add_argument("--min-cells", type=int, metavar="N",
                    help=f"smaller entities join their parent in the tree. Default: {D.min_cells}")
    en.add_argument("--window", type=int, metavar="T", help=f"frames per space-time tree. Default: {D.window}")
    en.add_argument("--overlap", type=int, metavar="T",
                    help=f"frames neighbouring windows share. Default: {D.overlap}")
    en.add_argument("--walk-steps", type=int, metavar="N", help=f"soft entity edges; 0 = hard. Default: {D.walk_steps}")
    en.add_argument("--temporal", type=float, metavar="W",
                    help=f"memberships averaged along the flow, 0 to 1. Default: {D.temporal}")

    sz = p.add_argument_group("size and speed")
    sz.add_argument("--frame-size", type=int, metavar="PX",
                    help="short side processed; 0 = the largest scale G was trained at. "
                         f"Default: {D.frame_size}")
    sz.add_argument("--max-frames", type=int, metavar="N", help=f"at most the first N frames. Default: {D.max_frames}")
    sz.add_argument("--workers", type=int, metavar="N",
                    help="processes building the entity trees at once, same result; 0 = one per CPU core. Each "
                         f"takes about 0.8 GB at 480p. Default: {D.workers}")
    sz.add_argument("--device", default="cpu", help="torch device: cpu, cuda, mps. Default: %(default)s")
    sz.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                    help="Default: %(default)s")
    a = p.parse_args(argv)
    for path in [a.video or a.image, *a.style, a.ckpt]:
        if not Path(path).exists():
            p.error(f"no such file: {path}")
    return a


OPTIONS = ["background_fraction", "cutoff_min", "cutoff_max", "slack", "strength", "shift", "colour", "seed",
           "entities", "max_entities", "min_cells", "window", "overlap", "walk_steps", "temporal", "frame_size",
           "max_frames", "workers"]


def sheet_rows(source: np.ndarray, memberships: np.ndarray, results: list[np.ndarray], n: int = 4) -> list:
    """Up to n frames spread over the clip: input, its entities, then one column per result."""
    idx = np.unique(np.linspace(0, len(source) - 1, n).round().astype(int))
    scale = source.shape[1] // memberships.shape[2]
    return [[source[t], draw_entities(memberships[t], scale)] + [r[t] for r in results] for t in idx]


def main() -> None:
    a = parse_args()
    setup_logging(a.log_level)
    torch.manual_seed(0)  # an encoder with random weights (smoke configs) is rebuilt from the RNG: same seed, same run
    cfg = load_config(a.config, a.overrides)
    model = SemanticSTWM.load(a.ckpt, cfg.stylize, a.device)
    opts = {k: getattr(a, k) for k in OPTIONS}
    s = model.with_options(**opts)
    t_start = time.perf_counter()
    size = model.frame_size(s)
    if a.video:
        frames, fps = read_video(a.video, short=size, max_frames=s.max_frames)
        frames = np.stack(frames)
    else:
        frames, fps = read_image(a.image, short=size)[None], 0.0
    styles = [read_image(p) for p in a.style]
    prep = model.prepare(frames, styles, **opts)
    log.info("%d frames at %dx%d, %d entities", len(prep.source), prep.source.shape[2], prep.source.shape[1],
             prep.memberships.shape[1])

    out = Path(a.out)
    stem = f"{Path(a.video or a.image).stem}__{Path(a.style[0]).stem}"
    fractions = a.cutoff_fraction or [s.cutoff_fraction]
    results, scores = [], {}
    for f in fractions:
        r = model.render(prep, **opts, cutoff_fraction=f)
        name = f"{stem}__c{f:.2f}"
        if a.video:
            write_video(out / f"{name}.avi", list(r.frames), fps)
        else:
            write_image(out / f"{name}.png", r.frames[0])
        sc = {"entities": int(r.memberships.shape[1]), "background": r.background,
              "cutoffs_cells": [round(float(c), 3) for c in r.cutoffs], "timing_s": r.timing, "settings": r.settings}
        if len(r.frames) > 1:
            sc["flicker_rel_warp"] = rel_warp(list(r.frames), list(r.source))
        scores[f"{f:.2f}"] = sc
        results.append(r.frames)
        log.info("cutoff fraction %.2f: %s", f, out / name)
    write_image(out / f"{stem}__sheet.png", contact_sheet(styles[0], sheet_rows(prep.source, prep.memberships,
                                                                                 results)))
    (out / f"{stem}__scores.json").write_text(json.dumps(scores, indent=2))
    log.info("done in %.1f s: %s", time.perf_counter() - t_start, out / f"{stem}__sheet.png")


if __name__ == "__main__":
    main()
