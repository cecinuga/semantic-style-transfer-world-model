"""Pieces the command-line scripts share: logging and contact sheets."""

from __future__ import annotations

import logging

import numpy as np


def setup_logging(level: str, names: tuple[str, ...] = ("stylize", "stwm", "stwm_utils", "timm")) -> None:
    """Timestamped logs from `names` at `level`; other libraries (HTTP) at WARNING."""
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    for name in names:
        logging.getLogger(name).setLevel(level)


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
