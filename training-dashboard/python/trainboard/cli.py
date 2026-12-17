"""Command line: `trainboard serve` to open the dashboard, `trainboard demo` to see it move."""

from __future__ import annotations

import argparse
import math
import random
import time

from .logger import Run
from .server import serve


def demo(logdir: str, steps: int = 3000, delay: float = 0.01, seed: int = 0) -> None:
    """Write a fake two-stage run, live, so the dashboard can be tried without training anything."""
    rng = random.Random(seed)
    cfg = {"model": {"width": 128, "blocks": 4}, "optim": {"lr": 1e-3, "weight_decay": 0.01, "batch": 32},
           "data": {"crop": 128, "frames": 4}, "seed": seed}
    with Run(logdir, name="demo", experiment="trainboard-demo", config=cfg,
             description="A simulated run: curves are made up, to show what the dashboard does.",
             system_every_s=2.0) as run:
        run.note("What this is", "A fake run written by `trainboard demo`. Every number is simulated.")
        run.add_model("encoder", 1_241_088, trainable=False, source="open weights (frozen)", role="encoder",
                      description="A pretrained network reused without training.")
        run.add_model("decoder", 1_710_000, trainable=True, source="trained in this run", role="decoder")
        run.define_metric("loss/train", title="Training loss", description="What the optimiser minimises.",
                          goal="min", group="Losses", scale="log", headline=True)
        run.define_metric("loss/val", title="Validation loss", description="Same loss on held-out data.",
                          goal="min", group="Losses", scale="log", chart="loss")
        run.define_metric("loss/train_ref", title="Training loss (for comparison)", goal="min",
                          group="Losses", scale="log", chart="loss", description="The training loss again, "
                          "drawn next to the validation loss so that overfitting shows as a gap.")
        run.define_metric("quality/psnr", title="PSNR", unit="dB", goal="max", group="Quality", headline=True,
                          description="Peak signal-to-noise ratio of reconstructions. +3 dB is half the error.",
                          target=28.0)
        run.define_metric("optim/lr", title="Learning rate", group="Optimisation", scale="log",
                          description="Warm-up, then cosine decay.")
        run.add_stage("warmup", "Warm-up", "A short first stage.", total_steps=steps // 5)
        run.add_stage("train", "Main training", "The long stage.", total_steps=steps)
        for stage, n in (("warmup", steps // 5), ("train", steps)):
            run.start_stage(stage, total_steps=n)
            for step in range(n + 1):
                prog = step / n
                base = 0.02 + 0.5 * math.exp(-5 * prog) if stage == "train" else 0.6 - 0.1 * prog
                train = base * math.exp(rng.gauss(0, 0.08))
                vals = {"loss/train": train, "loss/train_ref": train,
                        "optim/lr": 1e-3 * min(1, step / 100) * 0.5 * (1 + math.cos(math.pi * prog))}
                if step % 50 == 0:
                    vals["loss/val"] = base * 1.1 * math.exp(rng.gauss(0, 0.03))
                    vals["quality/psnr"] = 10 * math.log10(1 / max(base * 0.05, 1e-6))
                run.log(vals, step=step)
                if step % max(1, n // 6) == 0:
                    import numpy as np

                    h = w = 96
                    yy, xx = np.mgrid[0:h, 0:w] / h
                    img = np.stack([np.sin(6 * xx + prog * 3) * 0.5 + 0.5, yy, 1 - xx], -1)
                    noisy = np.clip(img + np.random.default_rng(step).normal(0, 0.4 * (1 - prog), img.shape), 0, 1)
                    run.log_image("reconstruction", np.concatenate([img, noisy], 1), step=step,
                                  caption="left: target, right: reconstruction")
                if stage == "train" and step == n // 2:
                    run.set_gate("psnr", "pass" if vals.get("quality/psnr", 0) > 28 else "fail",
                                 value=vals.get("quality/psnr"), threshold="> 28 dB",
                                 description="Reconstructions are good enough to move on.")
                time.sleep(delay)
            run.end_stage(stage)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="trainboard", description="Watch training runs in a local dashboard.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="serve the dashboard for one or more log dirs")
    s.add_argument("--logdir", action="append", default=None,
                   help="folder that holds run folders (repeat to watch several; default: runs, unless --root is given)")
    s.add_argument("--root", action="append", default=None,
                   help="watch every runs/ folder under this folder, new ones included (repeatable); "
                        "e.g. --root .. from a project folder shows the whole repository")
    s.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1: this machine only)")
    s.add_argument("--port", type=int, default=6006)
    s.add_argument("--web", default=None, help="folder of the built UI (default: training-dashboard/web/dist)")
    d = sub.add_parser("demo", help="write a simulated run, live, to try the dashboard")
    d.add_argument("--logdir", default="runs")
    d.add_argument("--steps", type=int, default=3000)
    d.add_argument("--delay", type=float, default=0.01, help="seconds between fake steps")
    args = p.parse_args(argv)
    if args.cmd == "serve":
        logdirs = args.logdir or ([] if args.root else ["runs"])
        serve(logdirs, host=args.host, port=args.port, web_dir=args.web, roots=args.root)
    elif args.cmd == "demo":
        demo(args.logdir, steps=args.steps, delay=args.delay)


if __name__ == "__main__":
    main()
