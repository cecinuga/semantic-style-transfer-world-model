"""The semantic stage: its state at initialisation, where gradients go, overfitting one batch, what the gates say
about known samplers, and the smoke run end to end with an exact resume."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import ROOT, smoke_overrides

from stwm.config import SemanticCfg, load_config
from stwm.generator import Generator
from stwm.scores import energy_score
from stwm.semantic import (GATES, Step, transported, ema_decay, evaluate, objective, recognised, references, set_gates,
                           sliced_distance, step_seed)
from stwm.world import fill, fixed_map, lowpass, random_entities, shift, world_code, world_texture


def batch(seed: int = 0, b: int = 2, c: int = 8, n: int = 8):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(b, c, n, n, generator=g)
    masks, sig = random_entities(b, 2, n, n, 1.5, 0.2, (0.5, 2.0), g)
    return z, masks, sig, fixed_map(masks, 0)


def world_like(mix: torch.Tensor, n: int, size: int, g: torch.Generator) -> torch.Tensor:
    """n crops (n, C, size, size) of a Gaussian world with channel mixing matrix `mix` (C, C)."""
    return torch.einsum("ij,njhw->nihw", mix, torch.randn(n, len(mix), size, size, generator=g))


def val_set(b: int = 32, c: int = 6, n: int = 12, worlds: int = 3):
    """A held-out set of Gaussian latents (so every claim about detail can be worked out by hand). The worlds have the
    same mean and spread in every channel and differ only in how the channels go together, which no shift can fix."""
    g = torch.Generator().manual_seed(9)
    z, masks, sig, fixed = batch(b=b, c=c, n=n)
    pairs = [torch.eye(c)]
    for w in range(1, worlds):
        q, _ = torch.linalg.qr(torch.randn(c, c, generator=g))
        m = q * torch.linspace(0.1, 1, c)
        pairs.append(m / m.norm(dim=1, keepdim=True))           # unit variance in every channel
    t = torch.cat([world_like(m, 1, n, g) for m in pairs])
    t_code = torch.cat([world_like(m, 1, n, g) for m in pairs])
    z_code = torch.randn(b, c, n, n, generator=g)
    moved = torch.stack([transported(z, z, x[None].expand(b, -1, -1, -1)) for x in t_code])
    return SimpleNamespace(z=z, z_code=z_code, t=t, t_code=t_code, moved=moved, masks=masks, sigmas=sig, fixed=fixed,
                           fit_sigmas=torch.full_like(sig, 1.0), textures=world_texture(z_code[:, None], n, n, 4, g),
                           world_textures=world_texture(t_code[:, None], n, n, b, g).transpose(0, 1), video=False)


def test_output_is_kept_bands_plus_texture_at_init():
    """Step 0: kept bands plus the texture's own detail, one output per texture from one pass of G."""
    z, masks, sig, fixed = batch()
    G = Generator(8, 16, [16], [2])
    step, calls = Step(G), []
    G.register_forward_hook(lambda *a: calls.append(1))
    w = world_code(z.flip(0))
    _, s = step.kept(z, world_code(z), w, masks, sig)
    textures = world_texture(z.flip(0)[:, None], 8, 8, 3, torch.Generator().manual_seed(0))
    out = step.write(s, w, masks, sig, fixed, textures)
    assert out.shape == (3, *z.shape) and len(calls) == 1
    zero, one = torch.zeros_like(s), torch.ones_like(s)
    for o, t in zip(out, textures):
        torch.testing.assert_close(o, fill(s, zero, one, t, masks, sig, fixed))


def test_objective_reaches_all_of_g():
    """Every weight of G learns from the one loss: once FiLM's and the head's zero layers have moved, no parameter is
    left without a gradient. The loss is the energy score of the outputs it returns."""
    z, masks, sig, _ = batch()
    G = Generator(8, 16, [16], [2])
    for m in (G.film[2], G.head[1], G.gain):
        torch.nn.init.normal_(m.weight, std=0.1)
    loss, outs = objective(Step(G), z, z.flip(0), masks, sig, torch.tensor([0, 1]), 3, torch.Generator().manual_seed(0))
    assert outs.shape == (3, *z.shape)
    zt = shift(z, world_code(z), world_code(z.flip(0)))
    torch.testing.assert_close(loss, energy_score(outs, zt).mean())
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in G.parameters())


def test_overfits_one_batch():
    """With its own world code G must be able to put back the detail the low-pass removed: on one fixed batch, where
    every bit of the detail can be learned, it stops using the texture and its samples land on the truth."""
    torch.manual_seed(0)
    z, masks, sig, _ = batch()
    G = Generator(8, 16, [32], [3])
    opt = torch.optim.Adam(G.parameters(), lr=3e-3)
    gen, slack = torch.Generator().manual_seed(0), torch.zeros(2, dtype=torch.long)
    losses = []
    for _ in range(300):
        loss, outs = objective(Step(G), z, z.flip(0), masks, sig, slack, 2, gen)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if len(losses) == 1:
            spread = (outs[0] - outs[1]).norm()
    assert losses[-1] < 0.2 * losses[0]
    assert (outs[0] - outs[1]).norm() < 0.2 * spread


def test_validation_numbers_at_init():
    """G at step 0 is the texture alone: its numbers are the reference line's, its samples are spread as they should
    be and distributed like real detail, and it knows nothing of the shape."""
    val = val_set()
    ref = references(val)
    ev, pics = evaluate(Generator(6, 12, [16], [2]), val, ref)
    for a, b in (("fit", "ref_fit"), ("score", "ref_score"), ("moved", "ref_moved_texture"),
                 ("recognised", "ref_recognised_texture")):
        assert ev[a] == pytest.approx(ev[b], abs=1e-5), a
    # an honest sampler that ignores the shape: 1 / sqrt(2) of the score of saying nothing in many channels (0.71),
    # a little more in 6; never above 1, so honesty is never worse than silence
    assert 0.68 < ev["fit"] < 0.78
    assert ev["calibration"] == pytest.approx(1, abs=0.1) and ev["realism"] < 0.05 and abs(ev["rho"]) < 0.1
    assert len(pics["outs"]) == 3 and len(pics["own"]) == 2 and "flicker" not in ev


def test_what_carries_the_world():
    """Worlds with the same mean and spread in every channel, apart only in how channels go together: the shift
    leaves the content's own correlations, so its detail is not recognised beyond chance (1 in 3); the texture and the
    full transport are taken for their world nearly always, as real detail is."""
    ref = references(val_set())
    assert ref["ref_recognised_shift"] < 0.5
    assert min(ref[f"ref_recognised_{k}"] for k in ("transport", "texture", "real")) > 0.9


class Oracle(torch.nn.Module):
    """A stand-in for G that knows the held-out set: for the code of item i it predicts `detail(z, w_src, code)`, and
    leaves `share` of the texture. project(s, g) = s + g - L g, so predicting z~ gives back z~ exactly."""

    def __init__(self, val, detail, share: float = 0.0):
        super().__init__()
        self.val, self.detail, self.share = val, detail, share

    def forward(self, s, guide, code, noise=None):
        return self.detail(self.val.z, world_code(self.val.z), code), torch.full_like(s, self.share)


def test_gates_tell_a_rebuild_from_a_transfer():
    """An oracle that puts back the content's own detail, with the channel statistics of whatever world it is given
    (AdaIN in disguise): a perfect rebuild, and no transfer (the target world is not recognised in its detail)."""
    val = val_set()
    ev, _ = evaluate(Oracle(val, shift), val, references(val))
    assert ev["fit"] < 0.01 and ev["score"] < 0.01 and ev["rho"] > 0.999
    assert ev["recognised"] < 0.5
    verdict = gate_verdicts(ev)
    assert verdict["Fits the shape"] == "pass"
    assert verdict["Target world recognised"] == "fail"


def test_natural_detail_has_a_drift_ratio_of_one():
    """The yardstick of the drift gate: the transported content's own detail put back."""
    val = val_set()
    same = {id_code(world_code(val.t_code[t:t + 1])): val.moved[t] for t in range(3)}
    ev, _ = evaluate(Oracle(val, lambda z, w_src, code: same.get(id_code(code[:1]), z)), val, references(val))
    assert ev["drift_ratio"] == pytest.approx(1, abs=1e-4)
    assert ev["recognised"] == ev["ref_recognised_transport"] and ev["moved"] == ev["ref_moved_transport"]


def id_code(code: torch.Tensor) -> tuple:
    return tuple(code[0].tolist())


def test_a_collapsed_generator_fails_calibration():
    """What version 1.1 ended as: one quiet answer whatever the noise. Spread 0, so calibration 0; and a blur is not
    distributed like real detail."""
    val = val_set()
    ev, _ = evaluate(Oracle(val, lambda z, w_src, code: 0.3 * shift(z, w_src, code)), val, references(val))
    assert ev["calibration"] < 0.01 and ev["energy"] == pytest.approx(0.3, abs=0.01)
    assert ev["realism"] > 0.1
    verdict = gate_verdicts(ev)
    assert verdict["Samples, not averages"] == verdict["Realistic detail"] == "fail"


def gate_verdicts(ev: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    run = SimpleNamespace(set_gate=lambda name, status, **kw: out.__setitem__(name, status))
    set_gates(run, SemanticCfg(), ev)
    return out


def test_gates_wait_for_numbers_and_read_the_right_ones():
    good = dict(fit=0.5, calibration=1.0, realism=0.01, recognised_gain=0.3, moved_share=0.8, drift_ratio=1.0,
                flicker=0.8)
    assert set(gate_verdicts(good)) == set(GATES) and set(gate_verdicts(good).values()) == {"pass"}
    bad = dict(fit=0.7, calibration=0.05, realism=0.2, recognised_gain=0.0, moved_share=0.1, drift_ratio=1.3,
               flicker=1.4)
    for (key, value), name in zip(bad.items(), GATES):
        verdict = gate_verdicts({**good, key: value})
        assert verdict.pop(name) == "fail" and set(verdict.values()) == {"pass"}, key
    assert gate_verdicts({**good, "calibration": 1.3})["Samples, not averages"] == "fail"    # too spread, too
    assert gate_verdicts({k: v for k, v in good.items() if k != "flicker"})["Steady on video"] == "pending"


def test_sliced_distance_of_a_known_move():
    """Every cell moved by the vector v: along a unit direction u the sorted projections move by u . v, so the squared
    distance is the mean of (u . v)^2 over the directions."""
    x = torch.randn(2, 3, 5, 6)
    v = torch.tensor([1.0, -2.0, 0.5])
    dirs = torch.linalg.qr(torch.randn(3, 3))[0]                # an orthonormal basis: the mean is |v|^2 / 3
    got = sliced_distance(x[:1] + v[:, None, None], x[0], dirs)
    assert got.item() == pytest.approx((v.square().sum() / 3).sqrt().item(), rel=1e-4)


def test_recognised_counts_the_nearest_world():
    g = torch.Generator().manual_seed(0)
    scales = (0.5, 1.0, 2.0)
    real = torch.stack([s * torch.randn(4, 3, 10, 10, generator=g) for s in scales])
    detail = torch.stack([s * torch.randn(4, 3, 10, 10, generator=g) for s in scales])
    assert recognised(detail, real) == 1.0
    assert recognised(detail.roll(1, 0), real) == 0.0           # every item gets another world's detail


def test_ema_decay_warms_up_then_holds():
    # step 0: the average moves 90% of the way to G; it never decays faster than asked, and reaches it by step 9,000
    assert ema_decay(0, 0.999) == 0.1
    seq = [ema_decay(t, 0.999) for t in range(0, 20_000, 500)]
    assert all(a <= b for a, b in zip(seq, seq[1:]))
    assert ema_decay(8_990, 0.999) == 0.999 and ema_decay(10**6, 0.999) == 0.999
    assert ema_decay(5, 0.5) == 0.4  # a small decay is reached sooner


def test_step_seed_depends_on_seed_and_step_only():
    assert step_seed(0, 5) == step_seed(0, 5)
    assert len({step_seed(s, t) for s in range(3) for t in range(100)}) == 300
    assert all(0 <= step_seed(1, t) < 2 ** 63 for t in range(10))


def test_smoke_run_and_resume(smoke_ckpts, capsys):
    from stwm.semantic import train_semantic

    tmp, dec, sem = smoke_ckpts
    ck = torch.load(sem, weights_only=False)
    assert ck["kind"] == "semantic" and ck["version"] == "1.2" and ck["step"] == 12 and "opt_g" not in ck
    assert ck["generator_args"]["texture"] and ck["cutoff_range"] == [0.5, 3.0]
    runs = sorted((tmp / "ck" / "semantic").iterdir())
    last = runs[-1] / "last.pt"
    full = torch.load(last, weights_only=False)
    assert {"opt_g", "generator_ema"} <= set(full)
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        out = train_semantic(load_config("configs/smoke.toml", smoke_overrides(tmp) + ["semantic.steps=14"]),
                             str(dec), resume=str(last))
    finally:
        os.chdir(cwd)
    assert torch.load(out, weights_only=False)["step"] == 14
    assert f"Resumed from {last} at step 12." in capsys.readouterr().out


def test_resume_equals_an_uninterrupted_run(smoke_ckpts, tmp_path):
    """AGENTS.md R2: 3 steps, a checkpoint, 3 resumed steps give the very same weights as 6 steps in one go (the same
    batches, entities, textures and learning rates)."""
    from stwm.semantic import train_semantic

    _, dec, _ = smoke_ckpts
    common = [f"data.cache_dir={tmp_path / 'cache'}", f"latents.cache_dir={tmp_path / 'cache' / 'latents'}",
              "semantic.eval_every=100", "semantic.sample_every=100"]
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        one = train_semantic(load_config("configs/smoke.toml", common + ["semantic.steps=6",
                                                                         f"run.ckpt_dir={tmp_path / 'one'}"]), str(dec))
        cfg = load_config("configs/smoke.toml", common + ["semantic.steps=6", f"run.ckpt_dir={tmp_path / 'two'}",
                                                          "semantic.ckpt_every=3"])
        saved = {}
        stop_at_step_3(cfg, dec, tmp_path / "two", saved)
        two = train_semantic(cfg, str(dec), resume=str(saved["path"]))
    finally:
        os.chdir(cwd)
    a, b = torch.load(one, weights_only=False), torch.load(two, weights_only=False)
    assert a["step"] == b["step"] == 6
    for k, v in a["generator"].items():
        assert torch.equal(v, b["generator"][k]), k
    fa = torch.load(next((tmp_path / "one" / "semantic").iterdir()) / "last.pt", weights_only=False)
    fb = torch.load(saved["path"], weights_only=False)
    for k, v in fa["generator"].items():
        assert torch.equal(v, fb["generator"][k]), k


def stop_at_step_3(cfg, dec, folder, saved: dict) -> None:
    """Run cfg and kill it right after its step-3 checkpoint, as a power cut would: the learning-rate schedule is the
    whole run's, so a shorter run (steps = 3) would not be the first half of it."""
    import stwm.semantic as sem

    save = sem.save_ckpt

    def save_and_stop(path, payload):
        save(path, payload)
        if path.name == "last.pt" and payload["step"] == 3:
            saved["path"] = path
            raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sem, "save_ckpt", save_and_stop)
        with pytest.raises(KeyboardInterrupt):
            sem.train_semantic(cfg, str(dec))


def test_what_a_run_logs(smoke_ckpts, tmp_path, monkeypatch):
    """The learning rate warms up and decays, and with one video held out the flicker number is measured; the
    validation numbers come with their reference lines."""
    from stwm.semantic import train_semantic
    from stwm_utils.tracking import TrainingRun

    logged = []
    monkeypatch.setattr(TrainingRun, "log", lambda self, values, step=None: logged.append((step, dict(values))))
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        train_semantic(load_config("configs/smoke.toml", smoke_overrides(tmp_path) + ["data.val_videos=1"]),
                       str(smoke_ckpts[1]))
    finally:
        os.chdir(cwd)
    lr = [v["optim/lr"] for _, v in logged if "optim/lr" in v]
    assert lr[0] < lr[1] and max(lr) > 0.9e-3 and lr[-1] < 0.2e-3
    assert all(np.isfinite(v["semantic/loss_g"]) for _, v in logged if "optim/lr" in v)
    val = [v for _, v in logged if "val/fit" in v]
    assert len(val) == 3 and all({"val/flicker", "val/ref_fit", "val/moved_share"} <= set(v) for v in val)


def test_the_test_folders_are_measured_once_at_the_end(smoke_ckpts, tmp_path, monkeypatch):
    """data.test_video_dirs and test_painting_dirs: read by no step of training, encoded in a cache folder of their
    own, their numbers logged after the last step."""
    from stwm.semantic import train_semantic
    from stwm_utils.data import make_synthetic, write_image, write_video
    from stwm_utils.tracking import TrainingRun

    vids, pics = make_synthetic(tmp_path / "raw", seed=5)
    for part, v, p in (("train", vids[:2], pics[:3]), ("test", vids[2:3], pics[3:6])):
        for i, x in enumerate(v):
            write_video(tmp_path / part / "video" / f"v{i}.avi", np.load(x))
        for i, x in enumerate(p):
            write_image(tmp_path / part / "styles" / "a" / f"p{i}.png", np.load(x))
    logged = []
    monkeypatch.setattr(TrainingRun, "log", lambda self, values, step=None: logged.append((step, set(values))))
    cfg = load_config("configs/smoke.toml", smoke_overrides(tmp_path) + ["semantic.steps=2", "data.synthetic=false"])
    cfg.data.video_dirs, cfg.data.painting_dirs = [str(tmp_path / "train" / "video")], []
    cfg.latents.art_dirs = [str(tmp_path / "train" / "styles")]
    cfg.data.test_video_dirs = [str(tmp_path / "test" / "video")]
    cfg.data.test_painting_dirs = [str(tmp_path / "test" / "styles")]
    train_semantic(cfg, str(smoke_ckpts[1]))
    assert [s for s, keys in logged if "test/fit" in keys] == [1]
    assert list((tmp_path / "cache" / "latents" / "test").glob("*/s64/art/a/*.npy"))


@pytest.mark.parametrize("version", ["1.0", "1.1"])
def test_an_older_run_cannot_be_resumed(smoke_ckpts, tmp_path, version):
    from stwm.semantic import train_semantic

    tmp, dec, _ = smoke_ckpts
    last = next((tmp / "ck" / "semantic").iterdir()) / "last.pt"
    old = torch.load(last, weights_only=False)
    old["version"] = version
    torch.save(old, tmp_path / "old.pt")
    with pytest.raises(ValueError, match=f"v{version}"):
        train_semantic(load_config("configs/smoke.toml", smoke_overrides(tmp_path)), str(dec),
                       resume=str(tmp_path / "old.pt"))


def test_config_checks():
    with pytest.raises(ValueError, match="samples"):
        load_config(None, ["semantic.samples=1"])
    with pytest.raises(ValueError, match="cutoff"):
        load_config(None, ["entities.cutoff_min=3", "entities.cutoff_max=2"])
    with pytest.raises(ValueError, match="calibration"):
        load_config(None, ["semantic.gate_calibration=1.2"])
    for gone in ("critic.widths=[8]", "semantic.w_fit=1", "semantic.balance=0.5", "semantic.w_temporal=1", "generator.noise=8"):
        with pytest.raises(KeyError):
            load_config(None, [gone])                           # v1.1's critic keys are gone, not silently ignored


def test_lowpass_detail_of_a_flat_latent_is_zero():
    """What the losses compare as detail, z - L z, holds nothing of an entity's flat colour: L keeps every entity's
    local mean, so a latent constant inside each entity has no detail at all."""
    _, masks, sig, _ = batch(b=2, c=4)
    hard = (masks == masks.amax(1, keepdim=True)).float()
    flat = torch.einsum("bkhw,bkc->bchw", hard, torch.randn(2, masks.shape[1], 4))
    assert (flat - lowpass(flat, hard, sig)).abs().max() < 1e-5
