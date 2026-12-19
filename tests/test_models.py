import torch

from stwm_utils.decoder import CausalDecoder
from stwm_utils.dynamics import Dynamics
from stwm_utils.encoders import JEPAEncoder, LatentStats, build_encoder
from stwm_utils.nn import BlurPool, count_params


def test_decoder_shapes_and_grey_start():
    D = CausalDecoder(16, widths=(32, 16, 16, 8), blocks=(1, 1, 1, 0))
    z = torch.randn(2, 3, 16, 8, 8)
    x = D(z)
    assert x.shape == (2, 3, 3, 64, 64)
    assert torch.allclose(x, torch.full_like(x, 0.5))  # zero-initialised head: flat grey


def test_decoder_is_causal():
    """Frame t never depends on later frames: changing frame 2's latent leaves frames 0-1 untouched."""
    torch.manual_seed(0)
    D = CausalDecoder(8, widths=(16, 8, 8, 8), blocks=(2, 1, 1, 0))
    for p in D.parameters():  # make the head non-trivial
        torch.nn.init.normal_(p, std=0.1)
    z = torch.randn(1, 3, 8, 8, 8)
    z2 = z.clone()
    z2[:, 2] += 1.0
    a, b = D(z), D(z2)
    assert torch.allclose(a[:, :2], b[:, :2])
    assert not torch.allclose(a[:, 2], b[:, 2])


def test_streaming_step_equals_clip_forward():
    torch.manual_seed(1)
    D = CausalDecoder(8, widths=(16, 8, 8, 8), blocks=(1, 1, 1, 0))
    for p in D.parameters():
        torch.nn.init.normal_(p, std=0.1)
    z = torch.randn(1, 4, 8, 8, 8)
    full = D(z)
    state, outs = None, []
    for t in range(4):
        x, state = D.step(z[:, t], state)
        outs.append(x)
    assert torch.allclose(full, torch.stack(outs, 1), atol=1e-6)


def test_dynamics_starts_as_copy_last():
    P = Dynamics(8, width=16, blocks=1)
    s = torch.randn(2, 5, 8, 4, 4)
    pred, tgt, copy = P.rollout_pairs(s)
    assert pred.shape == tgt.shape == copy.shape == (2, 3, 8, 4, 4)
    assert torch.allclose(pred, copy)


def test_jepa_encoder_matches_its_stated_size():
    E = JEPAEncoder()
    assert E(torch.rand(1, 3, 64, 64)).shape == (1, 256, 8, 8)
    assert 3.2e6 < count_params(E) < 3.6e6  # encoders.py states 3.34M


def test_frozen_pretrained_architecture_without_download():
    E = build_encoder("convnextv2", "convnextv2_atto.fcmae", pretrained=False)
    z = E(torch.rand(2, 3, 64, 64))
    assert z.shape == (2, E.info.channels, 8, 8) and E.info.stride == 8
    assert not any(p.requires_grad for p in E.parameters())
    E.train()
    assert not E.training  # a frozen encoder stays in eval mode


def test_latent_stats_round_trip():
    z = torch.randn(4, 6, 5, 5) * 3 + 2
    st = LatentStats(6)
    st.fit([z])
    n = st.norm(z)
    assert torch.allclose(n.mean((0, 2, 3)), torch.zeros(6), atol=1e-5)
    assert torch.allclose(st.denorm(n), z, atol=1e-5)
    assert st.norm(z[None]).shape == (1, 4, 6, 5, 5)


def test_blurpool_halves():
    assert BlurPool(3)(torch.rand(1, 3, 32, 32)).shape == (1, 3, 16, 16)
