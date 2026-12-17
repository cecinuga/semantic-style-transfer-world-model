"""The Track A benchmark harness (MPI Sintel), shared by every STWM version's scripts/benchmark.py.

The protocol of the feed-forward video style transfer papers: the same clips, styles and judges for
every method, the anchors (input, colour only, STWM at alpha 0) and AdaIN run in-process, other
published methods read back from folders. A version's benchmark.py adds its own STWM options to the
"methods" group and calls `main` with its model class; everything else is here. Each version's
docs/benchmark.md explains every score, method and option.
"""

import argparse
import csv
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import baselines, judges
from .config import load_config
from .data import IMAGE_EXTS, VIDEO_EXTS, crop_to_multiple, list_files, read_image, read_video, write_image, write_video
from .metrics import colour_closed, edge_corr, rel_warp, ssim
from .training import EXPERIMENT

ANCHORS = ["input", "colour", "stwm-a0"]
HEAVY = ["cfsd", "gram", "artfid"]                   # judges with a VGG or Inception pass, run on every --every frame
PAIRED = ["warp_1", "warp_long", "flicker", "lpips", "cfsd", "gram"]   # compared with --reference pair by pair
LOWER = {"warp_1", "warp_long", "drift", "flicker", "lpips", "cfsd", "gram", "fid_art", "artfid", "seconds_per_frame"}


# ------------------------------------------------------------------------------------------------ data

def load_clip(folder: Path, frames: int, scale: float, stride: int = 8):
    """A clip folder from get_sintel.py -> (frames (T, H, W, 3) uint8, ClipFlow): resized by `scale`, then
    centre-cropped to multiples of `stride`. Flow vectors scale with the image; a pixel stays valid only if
    every source pixel under it was visible (not occluded, not invalid). No flow.npz: DIS flow instead."""
    files = sorted(p for p in (folder / "frames").iterdir() if p.suffix.lower() in IMAGE_EXTS)[:frames or None]
    imgs = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in files]
    h, w = imgs[0].shape[:2]
    size = (round(w * scale), round(h * scale))
    src = np.stack([cv2.resize(im, size, interpolation=cv2.INTER_AREA) if scale != 1 else im for im in imgs])
    cropped = crop_to_multiple(src, stride)
    ch, cw = cropped.shape[1:3]
    y0, x0 = (src.shape[1] - ch) // 2, (src.shape[2] - cw) // 2
    if not (folder / "flow.npz").exists():
        return np.ascontiguousarray(cropped), judges.dis_clip_flow(cropped)
    z = np.load(folder / "flow.npz")
    flows, valid = [], []
    for t in range(len(src) - 1):
        f = z["flow"][t].astype(np.float32)
        ok = (~(z["occluded"][t] | z["invalid"][t])).astype(np.float32)
        if scale != 1:
            f = cv2.resize(f, size, interpolation=cv2.INTER_AREA) * scale
            ok = cv2.resize(ok, size, interpolation=cv2.INTER_AREA)
        flows.append(np.ascontiguousarray(f[y0:y0 + ch, x0:x0 + cw]))
        valid.append(ok[y0:y0 + ch, x0:x0 + cw] > 0.999)
    return np.ascontiguousarray(cropped), judges.ClipFlow(flows, valid, "ground truth")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_leakage(style_files: list[Path], train_dirs: list[str]) -> None:
    """Stop if any benchmark style image is byte-identical to a training painting."""
    train = {sha256(p): p for p in list_files(train_dirs, IMAGE_EXTS)}
    clash = [f"{s} = {train[sha256(s)]}" for s in style_files if sha256(s) in train]
    if clash:
        sys.exit("benchmark styles also in the training paintings:\n  " + "\n  ".join(clash))


def read_external(folder: Path, clip: str, style: str, shape: tuple) -> np.ndarray:
    """Another method's output for one pair: folder/<clip>__<style>/ holding one image per frame (sorted), or
    folder/<clip>__<style>.<video>. Resized to the benchmark's frame size if it differs."""
    d = folder / f"{clip}__{style}"
    if d.is_dir():
        frames = [read_image(p) for p in sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS)]
    else:
        vids = [d.with_suffix(e) for e in VIDEO_EXTS if d.with_suffix(e).exists()]
        if not vids:
            raise FileNotFoundError(f"no output for {clip} x {style} in {folder}")
        frames = read_video(vids[0])[0]
    t, h, w = shape[:3]
    if len(frames) < t:
        raise ValueError(f"{d}: {len(frames)} frames, the benchmark needs {t}")
    return np.stack([f if f.shape[:2] == (h, w) else cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
                     for f in frames[:t]])


# ------------------------------------------------------------------------------------------------ scoring

class Judges:
    """Every judge, built once. `skip` drops heavy judges (e.g. without network access for their weights)."""

    def __init__(self, pretrained: bool, skip: list[str], every: int, long_gap: int):
        self.every, self.long_gap = every, long_gap
        self.lpips = judges.LPIPSJudge(pretrained)
        self.vgg = judges.VGGJudge(pretrained) if {"cfsd", "gram"} - set(skip) else None
        self.art = judges.ArtInception(pretrained) if "artfid" not in skip else None
        self.skip = set(skip)

    def style_info(self, style: np.ndarray) -> dict:
        return {"grams": self.vgg.style_grams(style) if "gram" not in self.skip else None,
                "art": self.art(style[None]) if self.art is not None else None}

    def score(self, out: np.ndarray, src: np.ndarray, style: np.ndarray, sinfo: dict, cf: judges.ClipFlow):
        """Scores of one stylised clip and its art-Inception features (None when skipped)."""
        sub = slice(None, None, self.every)
        w1, wl = judges.warping_error(out, cf, 1), judges.warping_error(out, cf, self.long_gap)
        x, y = (torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255 for a in (out, src))
        s = {"warp_1": w1, "warp_long": wl, "drift": wl / max(w1, 1e-12),
             "flicker": rel_warp(list(out), list(src), list(zip(cf.flows, cf.valid))),
             "lpips": float(self.lpips(src, out).mean()),
             "ssim": float(np.mean([float(ssim(x[i:i + 4], y[i:i + 4])) for i in range(0, len(x), 4)])),
             "edges": float(np.mean([edge_corr(a, b) for a, b in zip(out[::4], src[::4])])),
             "colour_closed": colour_closed(out, src, style)}
        if "cfsd" not in self.skip:
            s["cfsd"] = float(self.vgg.cfsd(src[sub], out[sub]).mean())
        if "gram" not in self.skip:
            s["gram"] = float(self.vgg.gram_loss(out[sub], sinfo["grams"]).mean())
        feats = self.art(out[sub]) if self.art is not None else None
        return s, feats


def build_methods(a, cfg, pretrained: bool, load_model, options: dict) -> dict:
    """name -> callable(src, style) for every in-process method asked for (STWM loaded once, by
    `load_model(checkpoint, cfg)`, and run with the version's `options`)."""
    methods, model = {}, None
    for name in a.methods:
        if name.startswith("stwm") and model is None:
            if not Path(a.ckpt).exists():
                sys.exit(f"no STWM checkpoint at {a.ckpt}: train one (train.py decoder) or pass --ckpt")
            model = load_model(a.ckpt, cfg)
        if name == "input":
            methods[name] = baselines.identity
        elif name == "colour":
            methods[name] = baselines.colour_only
        elif name == "stwm-a0":
            methods[name] = baselines.model_method(model, 0.0, colour=0.0, **options)
        elif name == "stwm":
            colour = None if cfg.transfer.colour < 0 else cfg.transfer.colour
            for al in a.alphas:
                methods[f"stwm@{al:g}"] = baselines.model_method(model, al, colour, **options)
        elif name == "adain":
            methods[name] = baselines.AdaIN(alpha=a.adain_alpha, pretrained=pretrained)
    return methods


# ------------------------------------------------------------------------------------------------ summary

def summarise(rows: list[dict], feats: dict, style_feats: np.ndarray | None, reference: str | None,
              n_boot: int) -> list[dict]:
    """One row per method: mean and 95% interval of every per-pair score, set-level FID and ArtFID (interval
    from resampling pairs), and per-pair differences from the reference method."""
    by_method: dict[str, list[dict]] = {}
    for r in rows:
        by_method.setdefault(r["method"], []).append(r)
    keys = [k for k in rows[0] if k not in ("method", "clip", "style", "frames")]
    ref = {(r["clip"], r["style"]): r for r in by_method.get(reference, [])}
    out = []
    for m, rs in by_method.items():
        row = {"method": m, "pairs": len(rs)}
        for k in keys:
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = judges.bootstrap_ci([float(r[k]) for r in rs], n_boot)
        if style_feats is not None and all((m, r["clip"], r["style"]) in feats for r in rs):
            fs = [feats[m, r["clip"], r["style"]] for r in rs]
            lp = np.array([float(r["lpips"]) for r in rs])
            rng = np.random.default_rng(0)
            fid = judges.frechet_distance(np.concatenate(fs), style_feats)
            boots = []
            for _ in range(min(n_boot, 200)):
                idx = rng.integers(0, len(rs), len(rs))
                f = judges.frechet_distance(np.concatenate([fs[i] for i in idx]), style_feats)
                boots.append((f, (1 + lp[idx].mean()) * (1 + f)))
            boots = np.array(boots)
            row["fid_art"], row["fid_art_lo"], row["fid_art_hi"] = fid, *np.percentile(boots[:, 0], [2.5, 97.5])
            row["artfid"] = (1 + lp.mean()) * (1 + fid)
            row["artfid_lo"], row["artfid_hi"] = np.percentile(boots[:, 1], [2.5, 97.5])
        if ref and m != reference:
            for k in PAIRED:
                d = [float(r[k]) - float(ref[r["clip"], r["style"]][k]) for r in rs
                     if k in r and (r["clip"], r["style"]) in ref]
                if d:
                    row[f"{k}_vs_ref"], row[f"{k}_vs_ref_lo"], row[f"{k}_vs_ref_hi"] = judges.bootstrap_ci(d, n_boot)
        out.append(row)
    return out


def markdown(summary: list[dict], reference: str | None) -> str:
    """The summary as a Markdown table: mean [95% interval] per score; arrows say which way is better."""
    cols = [k for k in ["warp_1", "warp_long", "drift", "flicker", "lpips", "cfsd", "ssim", "edges", "gram",
                        "colour_closed", "fid_art", "artfid", "seconds_per_frame"] if k in summary[0]]
    head = "| method | " + " | ".join(f"{k} {'↓' if k in LOWER else '↑'}" for k in cols) + " |"
    lines = [head, "|" + " --- |" * (len(cols) + 1)]
    for r in summary:
        cells = [f"{r[k]:.4g} [{r[k + '_lo']:.3g}, {r[k + '_hi']:.3g}]" if f"{k}_lo" in r else f"{r.get(k, float('nan')):.4g}"
                 for k in cols]
        lines.append(f"| {r['method']} | " + " | ".join(cells) + " |")
    if reference:
        lines += ["", f"Differences from {reference} (method minus reference, 95% interval; an interval that "
                      "excludes 0 is a real difference on these pairs):", ""]
        ks = [k for k in PAIRED if any(f"{k}_vs_ref" in r for r in summary)]
        lines += ["| method | " + " | ".join(ks) + " |", "|" + " --- |" * (len(ks) + 1)]
        for r in summary:
            if f"{ks[0]}_vs_ref" in r:
                lines.append(f"| {r['method']} | " + " | ".join(
                    f"{r[k + '_vs_ref']:+.3g} [{r[k + '_vs_ref_lo']:+.3g}, {r[k + '_vs_ref_hi']:+.3g}]" for k in ks) + " |")
    return "\n".join(lines) + "\n"


def pareto_plot(summary: list[dict], style_key: str) -> np.ndarray:
    """Two panels drawn with OpenCV: content distance (LPIPS) against style distance (log scale), and against
    1-frame warping error. Lower-left is better in both; STWM's alphas are joined into a curve."""
    W, H, M = 560, 420, 70
    colours = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75),
               (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207)]
    panels = []
    for ykey, ylabel, logy in [(style_key, f"{style_key} (style distance, log)", True), ("warp_1", "warp_1 (flicker)", False)]:
        img = np.full((H, W, 3), 255, np.uint8)
        pts = [(r["method"], r["lpips"], r[ykey]) for r in summary if np.isfinite(r.get(ykey, np.nan))]
        if not pts:
            panels.append(img)
            continue
        xs = np.array([p[1] for p in pts])
        ys = np.log10(np.maximum([p[2] for p in pts], 1e-12)) if logy else np.array([p[2] for p in pts])
        x0, x1 = xs.min(), xs.max() + 1e-9
        y0, y1 = ys.min(), ys.max() + 1e-9
        px = lambda v: int(M + (v - x0) / (x1 - x0) * (W - 2 * M))         # noqa: E731
        py = lambda v: int(H - M + 20 - (v - y0) / (y1 - y0) * (H - 2 * M))  # noqa: E731
        cv2.line(img, (M - 10, H - M + 30), (W - M + 10, H - M + 30), (0, 0, 0), 1)
        cv2.line(img, (M - 10, H - M + 30), (M - 10, M - 30), (0, 0, 0), 1)
        cv2.putText(img, "LPIPS (content distance)", (W // 2 - 90, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.putText(img, ylabel, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        for v, s in [(x0, f"{x0:.3g}"), (x1, f"{x1:.3g}")]:
            cv2.putText(img, s, (px(v) - 10, H - M + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 80), 1)
        for v in (y0, y1):
            cv2.putText(img, f"{10 ** v if logy else v:.3g}", (4, py(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 80), 1)
        curve = sorted((float(m.split("@")[1]), px(x), py(y)) for (m, _, _), x, y in zip(pts, xs, ys) if m.startswith("stwm@"))
        for (_, ax, ay), (_, bx, by) in zip(curve, curve[1:]):
            cv2.line(img, (ax, ay), (bx, by), (31, 119, 180), 1, cv2.LINE_AA)
        placed: list[tuple[int, int]] = []
        for i, ((m, _, _), x, y) in enumerate(zip(pts, xs, ys)):
            c = (31, 119, 180) if m.startswith("stwm@") else colours[(i % 9) + 1]
            cv2.circle(img, (px(x), py(y)), 5, c, -1, cv2.LINE_AA)
            lx, ly = px(x) + 7, py(y) - 6
            while any(abs(lx - qx) < 70 and abs(ly - qy) < 13 for qx, qy in placed):  # labels must not overlap
                ly += 13
            placed.append((lx, ly))
            cv2.putText(img, m, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 40, 40), 1, cv2.LINE_AA)
        panels.append(img)
    return np.concatenate([panels[0], np.full((H, 10, 3), 255, np.uint8), panels[1]], 1)


# ------------------------------------------------------------------------------------------------ main

def make_parser(doc: str) -> tuple[argparse.ArgumentParser, argparse._ArgumentGroup]:
    """The shared options; returns the parser and its "methods" group, for the version's STWM options."""
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = p.add_argument_group("data")
    d.add_argument("--sintel", default="../datasets/sintel/clips", metavar="DIR",
                   help="clips from get_sintel.py, one folder each (default: %(default)s)")
    d.add_argument("--clips", nargs="+", default=None, metavar="NAME", help="clip folders to use (default: all)")
    d.add_argument("--frames", type=int, default=50, metavar="N", help="first N frames of each clip (default: %(default)s)")
    d.add_argument("--scale", type=float, default=0.5, metavar="S",
                   help="resize factor: Sintel's 1024 x 436 becomes 512 x 216 at 0.5, after cropping to multiples "
                        "of 8 (default: %(default)s)")
    d.add_argument("--styles", nargs="+", default=["../datasets/sintel/styles"], metavar="PATH",
                   help="style images or folders (default: %(default)s)")
    d.add_argument("--max-styles", type=int, default=10, metavar="N", help="first N styles, 0 = all (default: %(default)s)")
    d.add_argument("--style-size", type=int, default=None, metavar="PX",
                   help="short side of each style image as every method gets it (default: transfer.style_size)")

    m = p.add_argument_group("methods")
    m.add_argument("--methods", nargs="+", default=["input", "colour", "stwm-a0", "stwm", "adain"],
                   choices=["input", "colour", "stwm-a0", "stwm", "adain"], metavar="NAME",
                   help="in-process methods: input, colour, stwm-a0, stwm (one per --alphas), adain "
                        "(default: all of them)")
    m.add_argument("--alphas", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8, 1.0], metavar="A",
                   help="STWM's style strengths, one method each (default: %(default)s)")
    m.add_argument("--adain-alpha", type=float, default=1.0, metavar="A", help="AdaIN's style strength (default: %(default)s)")
    m.add_argument("--external", action="append", default=[], metavar="NAME=DIR",
                   help="score another method's outputs: DIR/<clip>__<style>/ (frames) or DIR/<clip>__<style>.avi, "
                        "made from --export-inputs (repeatable)")
    m.add_argument("--ckpt", default="checkpoints/decoder.pt", metavar="PATH", help="STWM decoder checkpoint (default: %(default)s)")
    m.add_argument("--config", default="configs/stwm.toml", metavar="PATH", help="STWM config (default: %(default)s)")
    m.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. --set run.device=cuda (repeatable)")

    j = p.add_argument_group("judges")
    j.add_argument("--every", type=int, default=10, metavar="N",
                   help="run the heavy judges (CFSD, Gram, art Inception) on every Nth frame (default: %(default)s)")
    j.add_argument("--long-gap", type=int, default=10, metavar="K", help="frame gap of the long-term warping error (default: %(default)s)")
    j.add_argument("--skip", nargs="+", default=[], choices=HEAVY, metavar="JUDGE",
                   help="leave out heavy judges: cfsd, gram, artfid (default: none)")
    j.add_argument("--reference", default=None, metavar="METHOD",
                   help="method the others are compared with pair by pair (default: stwm at transfer.alpha)")
    j.add_argument("--bootstrap", type=int, default=1000, metavar="N", help="bootstrap resamples (default: %(default)s)")
    j.add_argument("--judge-weights", choices=["pretrained", "random"], default="pretrained",
                   help="random builds every network with random weights: for tests only (default: %(default)s)")

    o = p.add_argument_group("output and modes")
    o.add_argument("--out", default="outputs/bench", metavar="DIR", help="results folder (default: %(default)s)")
    o.add_argument("--resume", action="store_true", help="skip the pairs results.csv in --out already has")
    o.add_argument("--save-videos", action="store_true", help="also write every stylised clip as MJPG .avi")
    o.add_argument("--export-inputs", default=None, metavar="DIR",
                   help="write the frames and styles exactly as the methods get them, then exit")
    o.add_argument("--time-judges", type=int, default=0, metavar="N",
                   help="time every method and judge on N frames of the first pair, estimate the full run, then exit")
    return p, m


def main(doc: str, load_model, add_options=None, options=None, config_cls=None) -> None:
    """A version's benchmark.py: `load_model(checkpoint, cfg)` builds its STWM; `add_options(parser, methods)` adds
    its own options (to the "methods" group or groups of its own); `options(args)` turns them into keyword
    arguments of its `stylize`; `config_cls` is its config class (default: the shared Config)."""
    p, m = make_parser(doc)
    if add_options is not None:
        add_options(p, m)
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides) if config_cls is None else load_config(a.config, a.overrides, config_cls)
    style_size = a.style_size or cfg.transfer.style_size
    pretrained = a.judge_weights == "pretrained"
    torch.manual_seed(0)

    root = Path(a.sintel)
    clips = a.clips or (sorted(d.name for d in root.iterdir() if (d / "frames").is_dir()) if root.is_dir() else [])
    if not clips:
        sys.exit(f"no clips in {root}: run ../utils/scripts/get_sintel.py first")
    sfiles = list_files(a.styles, IMAGE_EXTS)
    sfiles = sfiles[:a.max_styles] if a.max_styles > 0 else sfiles
    if not sfiles:
        sys.exit(f"no style images in {a.styles}: e.g. ../utils/scripts/get_paintings.py --count 10 --out ../datasets/sintel/styles "
                 "--exclude ../datasets/davis/train/paintings ../datasets/davis/test/paintings")
    check_leakage(sfiles, cfg.data.painting_dirs)
    styles = [(f.stem, read_image(f, short=style_size)) for f in sfiles]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.export_inputs:
        dst = Path(a.export_inputs)
        for c in clips:
            for i, f in enumerate(load_clip(root / c, a.frames, a.scale)[0]):
                write_image(dst / "frames" / c / f"frame_{i + 1:04d}.png", f)
        for name, s in styles:
            write_image(dst / "styles" / f"{name}.png", s)
        (dst / "pairs.csv").write_text("clip,style,output\n" + "".join(
            f"{c},{s},{c}__{s}\n" for c in clips for s, _ in styles))
        print(f"inputs in {dst}: frames/<clip>/, styles/, pairs.csv; put each output in <DIR>/<clip>__<style>/")
        return

    protocol = {"clips": clips, "frames": a.frames, "scale": a.scale, "styles": {f.stem: sha256(f) for f in sfiles},
                "style_size": style_size, "every": a.every, "long_gap": a.long_gap, "judge_weights": a.judge_weights,
                "skip": sorted(a.skip)}
    settings = out / "settings.json"
    if a.resume and settings.exists() and json.loads(settings.read_text())["protocol"] != protocol:
        sys.exit(f"{out} was run with other data or judges (settings.json): use a new --out")
    settings.write_text(json.dumps({"protocol": protocol, "args": vars(a)}, indent=1))

    methods = build_methods(a, cfg, pretrained, load_model, options(a) if options is not None else {})
    for spec in a.external:
        name, _, folder = spec.partition("=")
        methods[name] = ("external", Path(folder))
    reference = a.reference or (f"stwm@{cfg.transfer.alpha:g}" if f"stwm@{cfg.transfer.alpha:g}" in methods else None)

    J = Judges(pretrained, a.skip, a.every, a.long_gap)
    sinfo = {name: J.style_info(s) for name, s in styles}

    if a.time_judges:
        time_everything(a, J, methods, styles, sinfo, root / clips[0], len(clips))
        return

    results, feat_dir = out / "results.csv", out / "features"
    done = set()
    if a.resume and results.exists():
        with open(results) as f:
            done = {(r["method"], r["clip"], r["style"]) for r in csv.DictReader(f)}
    if not a.resume and results.exists():
        results.unlink()
    from trainboard import Run

    with Run(cfg.run.logdir, name=cfg.run.name or "benchmark-sintel",
             experiment=EXPERIMENT, config={**cfg.to_dict(), "benchmark": protocol, "methods": list(methods)},
             description="Track A: MPI Sintel with ground-truth flow, every method on the same pairs.",
             tags=["benchmark"]) as run:
        run.note("How to read this", "One step per (clip, style) pair, one curve per method and score. Lower is "
                 "better for warping error, flicker, LPIPS, CFSD, Gram loss and ArtFID; higher for SSIM and edges. "
                 "summary.md in the output folder has the means with 95% intervals.")
        total = len(methods) * len(clips) * len(styles)
        run.start_stage("benchmark", total_steps=total)
        step = 0
        for ci, clip in enumerate(clips):
            src, cf = load_clip(root / clip, a.frames, a.scale)
            for mname, method in methods.items():
                for si, (sname, style) in enumerate(styles):
                    step += 1
                    if (mname, clip, sname) in done:
                        continue
                    t0 = time.perf_counter()
                    if isinstance(method, tuple):
                        frames = read_external(method[1], clip, sname, src.shape)
                    else:
                        frames = crop_to_multiple(method(src, style), 8)
                    # reading another method's files says nothing about its speed
                    spf = float("nan") if isinstance(method, tuple) else (time.perf_counter() - t0) / len(src)
                    if frames.shape != src.shape:
                        sys.exit(f"{mname} returned {frames.shape} for a {src.shape} clip")
                    scores, feats = J.score(frames, src, style, sinfo[sname], cf)
                    if feats is not None:
                        (feat_dir / mname).mkdir(parents=True, exist_ok=True)
                        np.save(feat_dir / mname / f"{clip}__{sname}.npy", feats)
                    if a.save_videos:
                        write_video(out / "videos" / mname / f"{clip}__{sname}.avi", list(frames))
                    row = {"method": mname, "clip": clip, "style": sname, "frames": len(src), **scores,
                           "seconds_per_frame": spf}
                    new = not results.exists()
                    with open(results, "a", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(row))
                        if new:
                            w.writeheader()
                        w.writerow(row)
                    run.log({f"{mname}/{k}": v for k, v in scores.items()}, step=ci * len(styles) + si)
                    run.event(f"{mname}, {clip} x {sname}: warp {scores['warp_1']:.4f}, LPIPS {scores['lpips']:.3f}"
                              + (f", Gram {scores['gram']:.3g}" if "gram" in scores else ""))
                    print(f"[{step}/{total}] {mname:10s} {clip} x {sname}: " + ", ".join(
                        f"{k} {v:.4g}" for k, v in scores.items()), flush=True)
        run.end_stage("benchmark")

        with open(results) as f:
            rows = list(csv.DictReader(f))
        feats = {}
        if "artfid" not in a.skip:
            feats = {(r["method"], r["clip"], r["style"]): np.load(feat_dir / r["method"] / f"{r['clip']}__{r['style']}.npy")
                     for r in rows}
        style_feats = np.concatenate([s["art"] for s in sinfo.values()]) if "artfid" not in a.skip else None
        summary = summarise(rows, feats, style_feats, reference, a.bootstrap)
        with open(out / "summary.csv", "w", newline="") as f:
            keys = list(dict.fromkeys(k for r in summary for k in r))
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(summary)
        md = markdown(summary, reference)
        (out / "summary.md").write_text(md)
        style_key = "gram" if "gram" not in a.skip else "lpips"
        plot = pareto_plot(summary, style_key)
        write_image(out / "pareto.png", plot)
        run.log_image("pareto", plot, caption="Left: content distance against style distance. Right: against "
                      "flicker. Lower-left is better; the line joins STWM's alphas.")
        run.note("Summary", md)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**10
        print(md)
        print(f"results in {out}: results.csv, summary.csv, summary.md, pareto.png (peak RAM {peak:.0f} MB)")


def time_everything(a, J: Judges, methods: dict, styles: list, sinfo: dict, clip: Path, n_clips: int) -> None:
    """Seconds per frame of every method and judge on the first pair, and the full run they imply."""
    src, cf = load_clip(clip, a.time_judges, a.scale)
    sname, style = styles[0]
    print(f"timing on {len(src)} frames of {clip.name} at {src.shape[2]} x {src.shape[1]}, style {sname}")
    per_method, frames = {}, src
    for name, method in methods.items():
        if isinstance(method, tuple):
            continue
        t0 = time.perf_counter()
        frames = crop_to_multiple(method(src, style), 8)
        per_method[name] = (time.perf_counter() - t0) / len(src)
    timers = {"warping error (1 and long)": lambda o: (judges.warping_error(o, cf, 1), judges.warping_error(o, cf, a.long_gap)),
              "flicker": lambda o: rel_warp(list(o), list(src), list(zip(cf.flows, cf.valid))),
              "LPIPS": lambda o: J.lpips(src, o),
              "edges + colour": lambda o: ([edge_corr(x, y) for x, y in zip(o, src)], colour_closed(o, src, style))}
    heavy = {}
    if J.vgg is not None and "cfsd" not in J.skip:
        heavy["CFSD"] = lambda o: J.vgg.cfsd(src, o)
    if J.vgg is not None and "gram" not in J.skip:
        heavy["Gram"] = lambda o: J.vgg.gram_loss(o, sinfo[sname]["grams"])
    if J.art is not None:
        heavy["art Inception"] = lambda o: J.art(o)
    per_judge = {}
    for name, fn in {**timers, **heavy}.items():
        t0 = time.perf_counter()
        fn(frames)
        per_judge[name] = (time.perf_counter() - t0) / len(src)
    pairs = n_clips * len(styles)
    frames_per_pair = a.frames
    light = sum(v for k, v in per_judge.items() if k in timers)
    heavy_s = sum(v for k, v in per_judge.items() if k in heavy)
    score_s = pairs * frames_per_pair * (light + heavy_s / a.every)
    print("\nmethod                      s/frame   full run (h)")
    for k, v in per_method.items():
        print(f"  {k:24s} {v:8.3f}   {pairs * frames_per_pair * v / 3600:8.2f}")
    print("\njudge                       s/frame   used on")
    for k, v in per_judge.items():
        print(f"  {k:24s} {v:8.3f}   {'every frame' if k in timers else f'every {a.every}th frame'}")
    total = sum(per_method.values()) * pairs * frames_per_pair + score_s * len(per_method)
    print(f"\nfull run: {len(per_method)} methods x {pairs} pairs x {frames_per_pair} frames: about {total / 3600:.1f} h")

