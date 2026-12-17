"""The command-line scripts end to end on synthetic files, with the smoke checkpoints."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import cv2
import pytest
from conftest import ROOT, blobs_clip

from stwm_utils.data import write_video
from stwm_utils.testing import texture


def script(*args: str, ok: bool = True) -> subprocess.CompletedProcess:
    # the dashboard package as uv installs it; conftest.py only puts it on this process's path
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT.parent / "training-dashboard" / "python"),
                                                         os.environ.get("PYTHONPATH", "")])}
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, env=env)
    assert (r.returncode == 0) == ok, r.stdout[-3000:] + r.stderr[-3000:]
    return r


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("media")
    write_video(tmp / "blobs.avi", list(blobs_clip(8, 64, 96)), 12)
    cv2.imwrite(str(tmp / "style.png"), texture(80, 96, seed=10))
    return tmp


@pytest.mark.parametrize("name", ["train.py", "stylize.py"])
def test_help(name):
    out = script(f"scripts/{name}", "--help").stdout
    assert "examples:" in out and "Default:" in out


def test_train_needs_a_decoder(tmp_path):
    r = script("scripts/train.py", "semantic", "--decoder", str(tmp_path / "missing.pt"), ok=False)
    assert "train.py decoder" in r.stderr


def test_train_needs_mlflow_settings_or_no_mlflow(tmp_path):
    r = script("scripts/train.py", "decoder", "--mlflow", str(tmp_path / "missing.yaml"), ok=False)
    assert "--no-mlflow" in r.stderr


def test_stylize_video_sweep(media, smoke_ckpts):
    _, _, sem = smoke_ckpts
    out = media / "out"
    script("scripts/stylize.py", "--video", str(media / "blobs.avi"), "--style", str(media / "style.png"),
           "--ckpt", str(sem), "--config", "configs/smoke.toml", "--out", str(out), "--cutoff-fraction", "0.05", "0.25",
           "--slack", "1")
    assert (out / "blobs__style__c0.05.avi").exists() and (out / "blobs__style__c0.25.avi").exists()
    sheet = cv2.imread(str(out / "blobs__style__sheet.png"))
    assert sheet is not None and sheet.shape[1] > 5 * 80        # style, input, entities, two results
    scores = json.loads((out / "blobs__style__scores.json").read_text())
    assert set(scores) == {"0.05", "0.25"}
    assert scores["0.25"]["settings"]["slack"] == 1 and scores["0.25"]["flicker_rel_warp"] >= 0


def test_stylize_image(media, smoke_ckpts):
    _, _, sem = smoke_ckpts
    out = media / "img"
    script("scripts/stylize.py", "--image", str(media / "style.png"), "--style", str(media / "style.png"),
           str(media / "style.png"), "--ckpt", str(sem), "--config", "configs/smoke.toml", "--out", str(out))
    assert cv2.imread(str(out / "style__style__c0.10.png")) is not None
