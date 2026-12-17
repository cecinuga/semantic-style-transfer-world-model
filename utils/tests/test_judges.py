"""The benchmark's judges and baselines on synthetic clips with known answers, and get_sintel.py on a fake
pair of Sintel zips (random judge weights, no downloads)."""

import subprocess
import sys

import cv2
import numpy as np
import pytest

from stwm_utils import baselines, judges
from stwm_utils.testing import SCRIPTS, fake_sintel_zips, get_sintel, panning_clip, texture

read_flo, write_flo = get_sintel().read_flo, get_sintel().write_flo


def test_flo_round_trip(tmp_path):
    f = np.random.default_rng(0).normal(size=(5, 7, 2)).astype(np.float32)
    write_flo(tmp_path / "a.flo", f)
    assert np.array_equal(read_flo((tmp_path / "a.flo").read_bytes()), f)


def test_warping_error_sees_flicker_and_chains_flow():
    frames, cf = panning_clip()
    assert judges.warping_error(frames, cf, 1) < 1e-10                          # exact flow, no flicker
    assert judges.warping_error(frames, cf, 4) < 1e-10                          # chained over 4 frames
    fl, ok = cf.chain(3)[0]
    assert np.allclose(fl[ok][:, 0], 6) and ok[:, :-6].all() and not ok[:, -6:].any()
    noisy = np.clip(frames + np.random.default_rng(1).normal(0, 8, frames.shape), 0, 255).astype(np.uint8)
    blurred = np.stack([cv2.GaussianBlur(f, (0, 0), 2) for f in noisy])
    # independent noise of sd s in both frames, 3 channels summed: 3 * 2 * s^2 (pixels in [0, 1])
    assert judges.warping_error(noisy, cf, 1) == pytest.approx(6 * (8 / 255) ** 2, rel=0.1)
    assert judges.warping_error(blurred, cf, 1) < judges.warping_error(noisy, cf, 1)   # blur hides it: why LPIPS too


def test_frechet_distance_matches_the_textbook_formula():
    rng = np.random.default_rng(0)

    def textbook(a, b):
        s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
        w, v = np.linalg.eigh(s1)
        r = (v * np.sqrt(w.clip(0))) @ v.T
        tr = np.sqrt(np.linalg.eigvalsh(r @ s2 @ r).clip(0)).sum()
        d = a.mean(0) - b.mean(0)
        return d @ d + np.trace(s1) + np.trace(s2) - 2 * tr

    for na, nb, d in [(60, 10, 24), (300, 40, 16), (9, 5, 30)]:   # incl. rank-deficient sets, as with 10 styles
        a, b = rng.normal(size=(na, d)), rng.normal(size=(nb, d)) * 1.3 + 0.2
        assert judges.frechet_distance(a, b) == pytest.approx(textbook(a, b), rel=1e-6, abs=1e-6)
    a = rng.normal(size=(50, 8))
    assert judges.frechet_distance(a, a) == pytest.approx(0, abs=1e-9)


def test_content_judges_are_zero_for_identical_frames():
    frames, _ = panning_clip(t=3, h=40, w=48)
    assert np.allclose(judges.LPIPSJudge(pretrained=False)(frames, frames), 0)
    vgg = judges.VGGJudge(pretrained=False)
    assert np.allclose(vgg.cfsd(frames, frames), 0, atol=1e-6)
    assert vgg.gram_loss(frames[:1], vgg.style_grams(frames[0]))[0] == pytest.approx(0, abs=1e-8)
    assert judges.bootstrap_ci(np.ones(20))[0] == 1


def test_adain_keeps_the_frame_size():
    frames, _ = panning_clip(t=2, h=40, w=48)
    out = baselines.AdaIN(pretrained=False)(frames, texture(64, 64, 3))
    assert out.shape == frames.shape and out.dtype == np.uint8


@pytest.fixture(scope="module")
def sintel(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sintel")
    fake_sintel_zips(tmp / "cache")
    r = subprocess.run([sys.executable, str(SCRIPTS / "get_sintel.py"), "--sequences", "all", "--cache",
                        str(tmp / "cache"), "--out", str(tmp / "sintel")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return tmp, None


def test_get_sintel_writes_frames_flow_and_masks(sintel):
    tmp, _ = sintel
    clip = tmp / "sintel" / "alley_9"
    assert len(list((clip / "frames").glob("*.png"))) == 6
    z = np.load(clip / "flow.npz")
    assert z["flow"].shape == (5, 80, 96, 2) and z["flow"].dtype == np.float16
    assert z["occluded"][:, :, -2:].all() and not z["invalid"].any()
