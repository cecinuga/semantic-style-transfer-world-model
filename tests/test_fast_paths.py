"""The speed-ups of the shared modules change no result beyond float rounding: fast GRN, channels-last
decoding, and the colour finish worked out a few frames at a time."""

import numpy as np
import pytest
import timm
import torch
from timm.layers.grn import GlobalResponseNorm

from stwm_utils.decoder import CausalDecoder
from stwm_utils.encoders import build_encoder
from stwm_utils.nn import FastGRN, swap_grn


def grn_pair(c=16, seed=0):
    torch.manual_seed(seed)
    ref = GlobalResponseNorm(c, channels_last=True)
    with torch.no_grad():
        ref.weight.normal_(0, 0.5), ref.bias.normal_(0, 0.5)
    return ref, FastGRN(ref)


def test_fast_grn_matches_timm_values_and_gradients():
    ref, fast = grn_pair()
    x = torch.randn(2, 9, 11, 16, requires_grad=True)
    a, b = ref(x), fast(x)
    assert torch.allclose(a, b, rtol=1e-5, atol=1e-6)
    ga, = torch.autograd.grad(a.square().sum(), x)
    gb, = torch.autograd.grad(b.square().sum(), x)
    assert torch.allclose(ga, gb, rtol=1e-4, atol=1e-5)
    assert fast.weight is ref.weight and fast.bias is ref.bias  # shares the parameters, no copy


def test_fast_grn_does_not_overflow_in_float16():
    """64 x 64 positions of std 6: a float16 sum of squares would reach ~147,000, past the float16 limit (65,504)."""
    ref, fast = grn_pair()
    x = (torch.randn(1, 64, 64, 16, generator=torch.Generator().manual_seed(1)) * 6)
    out = fast(x.half())
    assert torch.isfinite(out).all()
    assert torch.allclose(out.float(), ref(x.half().float()), rtol=1e-2, atol=1e-2)


def test_encoder_swaps_every_grn_and_keeps_its_output():
    torch.manual_seed(0)
    enc = build_encoder("convnextv2", variant="convnextv2_atto.fcmae", pretrained=False)
    assert not any(isinstance(m, GlobalResponseNorm) for m in enc.modules())
    assert any(isinstance(m, FastGRN) for m in enc.modules())
    plain = timm.create_model("convnextv2_atto.fcmae", pretrained=False, features_only=True, out_indices=(1,))
    plain.load_state_dict(enc.body.state_dict())  # same keys: the swap keeps parameter names
    assert swap_grn(torch.nn.Identity()) == 0
    x = torch.rand(2, 3, 64, 96, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        a, b = plain(enc.normalize(x))[-1], enc(x)
    assert torch.allclose(a, b, rtol=1e-4, atol=1e-5)


def test_decoder_gives_the_same_frames_from_either_layout():
    torch.manual_seed(0)
    dec = CausalDecoder(32, widths=(32, 16, 16, 8), blocks=(1, 1, 1, 0)).eval()
    with torch.no_grad():
        for m in dec.modules():  # non-trivial branches, so every layer matters
            if getattr(m, "gamma", None) is not None:
                m.gamma.fill_(0.3)
        dec.head[1].weight.normal_(0, 0.1)
        z = torch.randn(3, 32, 6, 8)
        a = dec.step(z)[0]
        b = dec.step(z.contiguous(memory_format=torch.channels_last))[0]
    assert a.is_contiguous() and torch.allclose(a, b, atol=1e-5)


def clip(seed, t=5, h=48, w=64):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (t, h, w, 3), dtype=np.uint8)


def mkl_whole_clip(frames, style, beta, eps=1e-4):
    """The colour finish as it was before it worked in chunks: whole clip in float64, np.cov."""
    from stwm_utils.colour import lab_to_rgb, rgb_to_lab

    src = rgb_to_lab(frames).reshape(-1, 3).astype(np.float64)
    ref = rgb_to_lab(style).reshape(-1, 3).astype(np.float64)
    mu_x, mu_y = src.mean(0), ref.mean(0)
    Sx, Sy = np.cov(src, rowvar=False) + eps * np.eye(3), np.cov(ref, rowvar=False) + eps * np.eye(3)

    def sqrtm(S, inv=False):
        w, V = np.linalg.eigh(S)
        return (V * (np.clip(w, 1e-10, None) ** (-0.5 if inv else 0.5))) @ V.T

    rx, rxi = sqrtm(Sx), sqrtm(Sx, inv=True)
    A = rxi @ sqrtm(rx @ Sy @ rx) @ rxi
    out = src + beta * (mu_y + (src - mu_x) @ A.T - src)
    return lab_to_rgb(out.reshape(frames.shape).astype(np.float32))


@pytest.mark.parametrize("chunk", [1, 3, 100])
def test_colour_finish_in_chunks_matches_the_whole_clip_version(chunk):
    from stwm_utils.colour import mkl_colour, mkl_colour_uint8

    frames, style = clip(4, t=7, h=20, w=28), clip(5, t=1, h=24, w=30)[0]
    f, s = frames.astype(np.float32) / 255, style.astype(np.float32) / 255
    for beta in (0.3, 1.0):
        ref = mkl_whole_clip(f, s, beta)
        assert np.allclose(mkl_colour(f, s, beta, chunk=chunk), ref, atol=1e-6)
        u8 = mkl_colour_uint8(frames, style, beta, chunk=chunk).astype(int)
        assert np.abs(u8 - (ref * 255 + 0.5).astype(np.uint8)).max() <= 1  # 0 here; 1 allows rounding elsewhere
    assert np.array_equal(mkl_colour_uint8(frames, style, 0.0), frames)
