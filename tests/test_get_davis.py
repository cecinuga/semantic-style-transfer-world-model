"""get_davis.py on small DAVIS-shaped zips placed in its cache folder, so no request leaves the machine:
which zips --split reads, merging their clips, and the frames written."""

from __future__ import annotations

import importlib.util
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

# Clip names per split; "bear" and "cows" are calm DEFAULT clips, so --count picks them first.
CLIPS = {"trainval": {"bear": 3, "cows": 2, "zebra": 2},
         "test-dev": {"aerobatics": 2, "carousel": 4},
         "test-challenge": {"swing-boy": 2}}


@pytest.fixture()
def gd():
    spec = importlib.util.spec_from_file_location("get_davis", ROOT / "scripts" / "get_davis.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_zip(path: Path, clips: dict[str, int]) -> None:
    """A zip laid out as DAVIS ships it: DAVIS/JPEGImages/480p/<clip>/<frame>.jpg, each frame a flat grey
    whose level is its index, so the frame order can be read back."""
    with zipfile.ZipFile(path, "w") as zf:
        for name, frames in clips.items():
            for i in range(frames):
                jpg = cv2.imencode(".jpg", np.full((16, 24, 3), 40 * i + 20, np.uint8))[1].tobytes()
                zf.writestr(f"DAVIS/JPEGImages/480p/{name}/{i:05d}.jpg", jpg)


@pytest.fixture()
def cache(gd, tmp_path):
    """The cache folder holding one fake zip per split, under the names the official URLs end in."""
    folder = tmp_path / "zip"
    folder.mkdir()
    for split, clips in CLIPS.items():
        make_zip(folder / gd.SPLITS[split].rsplit("/", 1)[-1], clips)
    return folder


def run(gd, monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["get_davis.py", *argv])
    gd.main()


def clips_in(folder: Path) -> set[str]:
    return {p.stem.removeprefix("davis-") for p in folder.glob("davis-*.avi")}


def test_default_split_reads_only_trainval(gd, cache, tmp_path, monkeypatch):
    out = tmp_path / "videos"
    run(gd, monkeypatch, "--count", "100", "--out", str(out), "--cache", str(cache))
    assert clips_in(out) == set(CLIPS["trainval"])


def test_split_all_merges_every_zip(gd, cache, tmp_path, monkeypatch):
    out = tmp_path / "videos"
    run(gd, monkeypatch, "--split", "all", "--count", "100", "--out", str(out), "--cache", str(cache))
    assert clips_in(out) == {name for clips in CLIPS.values() for name in clips}


def test_split_names_pick_their_zips(gd, cache, tmp_path, monkeypatch, capsys):
    run(gd, monkeypatch, "--split", "test-dev", "test-challenge", "--list", "--cache", str(cache))
    assert capsys.readouterr().out.split() == sorted([*CLIPS["test-dev"], *CLIPS["test-challenge"]])


def test_clip_from_a_second_zip_keeps_its_frames_in_order(gd, cache, tmp_path, monkeypatch):
    out = tmp_path / "videos"
    run(gd, monkeypatch, "--split", "trainval", "test-dev", "--sequences", "carousel",
        "--out", str(out), "--cache", str(cache))
    cap = cv2.VideoCapture(str(out / "davis-carousel.avi"))
    levels = []
    while (frame := cap.read())[0]:
        levels.append(float(frame[1].mean()))
    cap.release()
    assert len(levels) == CLIPS["test-dev"]["carousel"]
    assert levels == pytest.approx([40 * i + 20 for i in range(len(levels))], abs=3)  # JPEG rounding


def test_same_clip_in_two_zips_stops(gd, cache, tmp_path, monkeypatch):
    make_zip(cache / "twin.zip", {"bear": 2})
    with pytest.raises(SystemExit, match="bear"):
        run(gd, monkeypatch, "--url", gd.SPLITS["trainval"], "https://example.invalid/twin.zip",
            "--list", "--cache", str(cache))


def test_fetched_bytes_are_dropped_after_each_clip(gd, cache, tmp_path, monkeypatch):
    """With a remote reader, the bytes of a written clip must not stay in memory."""
    class Remote:
        def __init__(self):
            self.blocks, self.held = {}, []

        def prefetch(self, start, end):
            self.held.append(len(self.blocks))   # what was still held when the next clip started
            self.blocks[start] = b"x" * (end - start)

    remote = Remote()
    real_open = gd.open_zip
    monkeypatch.setattr(gd, "open_zip", lambda url, c: (real_open(url, c)[0], remote))
    run(gd, monkeypatch, "--count", "3", "--out", str(tmp_path / "videos"), "--cache", str(cache))
    assert remote.held == [0, 0, 0] and remote.blocks == {}
