"""Pieces every version's command-line scripts share: logging, the style-strength options, contact sheets.

Each version keeps its own scripts (stylize.py, evaluate.py, ...), because their options differ;
what is the same everywhere lives here, so that a fix reaches every version at once.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from .transfer import lam_to_alpha, rho_to_alpha


def setup_logging(level: str, names: tuple[str, ...] = ("stylize", "stwm", "stwm_utils", "timm")) -> None:
    """Timestamped logs from `names` at `level`; other libraries (HTTP) at WARNING."""
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    for name in names:
        logging.getLogger(name).setLevel(level)


def mib(path: Path) -> str:
    """A file's size in MiB, for log lines."""
    return f"{path.stat().st_size / 2**20:.1f} MiB"


def grid_image(rows: list[list[np.ndarray]], pad: int = 4) -> np.ndarray:
    """Tile equally sized RGB uint8 images into one picture with a light gutter."""
    h, w = rows[0][0].shape[:2]
    ncol = max(len(r) for r in rows)
    out = np.full((len(rows) * (h + pad) + pad, ncol * (w + pad) + pad, 3), 235, np.uint8)
    for i, r in enumerate(rows):
        for j, im in enumerate(r):
            y, x = pad + i * (h + pad), pad + j * (w + pad)
            out[y:y + h, x:x + w] = im[:h, :w]
    return out


def style_thumb(style: np.ndarray, like: np.ndarray) -> np.ndarray:
    """The style image scaled to the height of `like` and cut (or padded with black) to its width."""
    import cv2

    h = like.shape[0]
    thumb = np.zeros_like(like)
    st = cv2.resize(style, (int(style.shape[1] * h / style.shape[0]), h))[:, : thumb.shape[1]]
    thumb[:, : st.shape[1]] = st
    return thumb


def contact_sheet(style: np.ndarray, rows: list[list[np.ndarray]]) -> np.ndarray:
    """One picture of the runs: a row per run (the first is usually the input), the style at the left of each row."""
    thumb = style_thumb(style, rows[0][0])
    return grid_image([[thumb] + r for r in rows])


def add_strength_args(p: argparse.ArgumentParser, alpha: float = 0.6):
    """The "style strength" option group: --alpha, --lam, --rho, --sweep (one knob, four ways) and --colour."""
    strength = p.add_argument_group("style strength", "--alpha, --lam, --rho and --sweep set the same knob: "
                                    "give at most one")
    k = strength.add_mutually_exclusive_group()
    k.add_argument("--alpha", type=float, default=alpha, metavar="A",
                   help="position on the transport path: 0 = the input, 1 = the style's statistics "
                        "(default: %(default)s)")
    k.add_argument("--lam", type=float, metavar="L",
                   help="trade-off weight lambda of L_v + lambda L_s; alpha = lam / (1 + lam)")
    k.add_argument("--rho", type=float, metavar="R",
                   help="share of the (squared) style distance to close; alpha = 1 - sqrt(1 - rho)")
    k.add_argument("--sweep", type=float, nargs="+", metavar="A",
                   help="several alphas, one output each, all on one contact sheet")
    strength.add_argument("--colour", type=float, default=None, metavar="B",
                          help="strength of the Lab colour finish, 0 to 1 (default: the same as alpha)")
    return strength


def alphas_from_args(a: argparse.Namespace) -> tuple[list[float], str]:
    """The alphas the style-strength options ask for, and which option gave them."""
    if a.sweep:
        return list(a.sweep), "sweep"
    if a.lam is not None:
        return [lam_to_alpha(a.lam)], "lam"
    if a.rho is not None:
        return [rho_to_alpha(a.rho)], "rho"
    return [a.alpha], "alpha"
