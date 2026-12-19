"""The semantic stage: its state at initialisation, where gradients go, overfitting one batch, what the gates say
about known samplers, and the smoke run end to end with an exact resume."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from conftest import ROOT, smoke_overrides

from stwm.config import load_config
from stwm.critics import WorldCritic
from stwm.generator import Generator
from stwm.semantic import Step, adaptive_weight, critic_input, ema_decay, evaluate, step_seed
from stwm.world import GUIDE_CHANNELS, fixed_map, guide, lowpass, random_entities, shift, world_code


def batch(seed: int = 0, b: int = 2, c: int = 8, n: int = 8):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(b, c, n, n, generator=g)
    masks, sig = random_entities(b, 2, n, n, 1.5, 0.2, (0.5, 2.0), g)
    return z, masks, sig, fixed_map(masks, 0)


def val_set(b: int = 16, c: int = 8, n: int = 8, noise: int = 4):
    """A held-out set of iid Gaussian latents (so every claim about detail can be worked out by hand)."""
    z, masks, sig, fixed = batch(b=b, c=c, n=n)
    g = torch.Generator().manual_seed(9)
    t = torch.randn(2, c, n, n, generator=g) * 0.5 + 1
    return SimpleNamespace(z=z, z_code=torch.randn(b, c, n, n, generator=g), t=t, t_code=t.roll(1, -2), masks=masks,
                           sigmas=sig, fixed=fixed, fit_sigmas=torch.full_like(sig, 1.0),
                           noise=torch.randn(2, b, noise, n, n, generator=g), video=False)


def test_output_is_the_kept_bands_at_init():
    z, masks, sig, fixed = batch()
    G = Generator(8, 16, [16], [2], noise_channels=4)
    _, s, out = Step(G).run(z, world_code(z), world_code(z.flip(0)), masks, sig, fixed, torch.randn(2, 4, 8, 8))
    assert torch.equal(out, s)


def test_gradients_reach_only_the_module_being_trained():
    z, masks, sig, fixed = batch()
    G, C = Generator(8, 16, [16], [2], noise_channels=4), WorldCritic(2 * 8 + GUIDE_CHANNELS, 16, [16], [1])
    torch.nn.init.normal_(G.head[1].weight, std=0.1)
    w2 = world_code(z.flip(0))
    gd = guide(masks, sig, fixed)
    C.requires_grad_(False)
    _, s, out = Step(G).run(z, world_code(z), w2, masks, sig, fixed, torch.randn(2, 4, 8, 8))
    (-C(critic_input(s, out - s, gd), w2).mean() - C(critic_input(None, out - s, gd), w2).mean()).backward()
    assert all(p.grad is not None for p in G.parameters() if p.requires_grad)
    assert all(p.grad is None for p in C.parameters())
    G.zero_grad(set_to_none=True)
    G.requires_grad_(False)
    C.requires_grad_(True)
    C(critic_input(s, (out - s).detach(), gd), w2).mean().backward()
    assert all(p.grad is None for p in G.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in C.parameters())


def test_overfits_one_batch():
    """With its own world code and a fixed noise map G must be able to put back the detail the low-pass removed: on
    one fixed batch the rebuild error has to fall far below the error of the kept bands alone."""
    torch.manual_seed(0)
    z, masks, sig, fixed = batch(b=2)
    G = Generator(8, 16, [32], [3], noise_channels=4)
    noise = torch.randn(2, 4, 8, 8)
    opt = torch.optim.Adam(G.parameters(), lr=3e-3)
    step, w = Step(G), world_code(z)
    zt, s, _ = step.run(z, w, w, masks, sig, fixed, noise)
    start = (s - zt).abs().mean().item()
    for _ in range(300):
        zt, _, out = step.run(z, w, w, masks, sig, fixed, noise)
        loss = (out - zt).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.15 * start


def test_best_of_samples_does_not_average_two_modes():
    """Why the anchor keeps the best of k samples. A target that is +1 or -1 with equal odds: one prediction under L1
    sits anywhere between the modes (every point in [-1, 1] has the same expected error, so it drifts to the quiet
    middle with the critic's help), while two samples under min_j |p_j - x| go one to each mode (Li and Malik, 2018,
    IMLE)."""
    g = torch.Generator().manual_seed(0)
    p = torch.tensor([0.3, 0.1], requires_grad=True)
    opt = torch.optim.SGD([p], lr=0.05)
    for _ in range(400):
        x = torch.randint(0, 2, (64,), generator=g).float() * 2 - 1
        loss = (p[None] - x[:, None]).abs().min(1).values.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert sorted(round(v, 1) for v in p.tolist()) == [-1.0, 1.0]


def test_validation_numbers_at_init():
    """G writes nothing at step 0: realism, fit and rebuild ratios are exactly 1, there is no world effect, no
    spread and no drift."""
    val = val_set()
    ev, pics = evaluate(Generator(8, 16, [16], [2], noise_channels=4), val)
    assert ev["val/realism"] == ev["val/fit"] == ev["val/rec_ratio"] == 1.0
    assert ev["val/world_effect"] == 0.0 and ev["val/spread"] == 0.0 and ev["val/drift"] == 0.0
    # the low-pass is not a projection, so the content's own detail moves the kept bands: a positive floor
    assert ev["val/drift_identity"] > 0
    assert len(pics["outs"]) == 2 and len(pics["own"]) == 2 and "val/flicker" not in ev


class Oracle(torch.nn.Module):
    """A stand-in for G that knows the held-out set: for the world code of item i it writes `detail(i, code)`.
    project(s, g) = s + g - L g, so g = z~ gives back z~ exactly."""

    def __init__(self, val, detail):
        super().__init__()
        self.val, self.detail, self.noise_channels = val, detail, val.noise.shape[2]
        self.w_src = world_code(val.z)

    def forward(self, s, guide, code, noise=None):
        return self.detail(self.val, self.w_src, code)


def test_gates_tell_a_rebuild_from_a_transfer():
    """An oracle that puts back the content's own detail, shifted to whatever world it is given, is the channel shift
    (AdaIN) in disguise: a perfect rebuild (fit 0, realism near 0, drift equal to natural drift), and no transfer at
    all (it moves toward the target world exactly as far as the shift alone)."""
    val = val_set()
    ev, _ = evaluate(Oracle(val, lambda v, w_src, code: shift(v.z, w_src, code)), val)
    assert ev["val/fit"] < 1e-5 and ev["val/rec_ratio"] < 1e-5 and ev["val/realism"] < 0.1
    assert abs(ev["val/drift_ratio"] - 1) < 1e-4
    assert abs(ev["val/moved_gain"]) < 1e-6                     # fails the gate "moves further than the shift"


def test_real_detail_from_elsewhere_scores_root_two():
    """The theorem behind the fit gate: writing real but independent detail (here another sample of the same iid
    Gaussian world, the detail of z_code) is perfectly realistic, yet its rebuild error is sqrt(2) times the error
    of writing nothing, since E|X - Y| = sqrt(2) E|X| for iid zero-mean Gaussians. A rebuild gate below 1 therefore
    fails a perfect sampler of unpredictable detail; the fit gate measures where detail is mostly fixed by s."""
    val = val_set(b=64)

    def other(v, w_src, code):
        return shift(v.z_code, world_code(v.z_code), code)

    ev, _ = evaluate(Oracle(val, other), val, samples=1)
    assert ev["val/realism"] < 0.15
    assert 1.3 < ev["val/fit"] < 1.5 and 1.3 < ev["val/rec_ratio"] < 1.5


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
    assert ck["kind"] == "semantic" and ck["step"] == 12 and "world_critic" not in ck
    assert ck["generator_args"]["noise_channels"] == 8 and ck["cutoff_range"] == [0.5, 3.0]
    runs = sorted((tmp / "ck" / "semantic").iterdir())
    last = runs[-1] / "last.pt"
    full = torch.load(last, weights_only=False)
    assert {"world_critic", "opt_g", "opt_c", "ada", "generator_ema"} <= set(full) and "patch_critic" not in full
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
    batches, entities, noise, augmentations and ADA state)."""
    from stwm.semantic import train_semantic

    _, dec, _ = smoke_ckpts
    common = [f"data.cache_dir={tmp_path / 'cache'}", f"latents.cache_dir={tmp_path / 'cache' / 'latents'}",
              "semantic.steps=6", "semantic.eval_every=100", "semantic.sample_every=100", "semantic.r1_every=2"]
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        one = train_semantic(load_config("configs/smoke.toml", common + [f"run.ckpt_dir={tmp_path / 'one'}"]),
                             str(dec))
        cfg = load_config("configs/smoke.toml", common + [f"run.ckpt_dir={tmp_path / 'two'}", "semantic.ckpt_every=3"])
        cfg.semantic.steps = 3
        train_semantic(cfg, str(dec))
        last = next((tmp_path / "two" / "semantic").iterdir()) / "last.pt"
        assert torch.load(last, weights_only=False)["step"] == 3
        cfg.semantic.steps = 6
        two = train_semantic(cfg, str(dec), resume=str(last))
    finally:
        os.chdir(cwd)
    a, b = torch.load(one, weights_only=False), torch.load(two, weights_only=False)
    assert a["step"] == b["step"] == 6
    for k, v in a["generator"].items():
        assert torch.equal(v, b["generator"][k]), k
    fa = torch.load(next((tmp_path / "one" / "semantic").iterdir()) / "last.pt", weights_only=False)
    fb = torch.load(last, weights_only=False)
    for k, v in fa["world_critic"].items():
        assert torch.equal(v, fb["world_critic"][k]), k
    assert fa["ada"] == fb["ada"]


def test_aug_r_is_logged(smoke_ckpts, tmp_path, monkeypatch):
    """ADA's r used to be logged only when (step + 1) % aug_every == 0 and step % log_every == 0, which never
    happens when both are even (only the last step slipped through): it must be logged at the first log step after
    each update. The smoke run updates p every 2 steps and logs every 2 over 12 steps. With one video held out, the
    flicker number is measured too."""
    from stwm.semantic import train_semantic
    from stwm_utils.tracking import TrainingRun

    logged = []
    monkeypatch.setattr(TrainingRun, "log", lambda self, values, step=None: logged.append(dict(values)))
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        train_semantic(load_config("configs/smoke.toml", smoke_overrides(tmp_path) + ["data.val_videos=1"]),
                       str(smoke_ckpts[1]))
    finally:
        os.chdir(cwd)
    assert sum("aug/r" in v for v in logged) >= 5
    assert any("val/flicker" in v for v in logged)              # a held-out video gives frame pairs


def test_a_v1_0_run_cannot_be_resumed(smoke_ckpts, tmp_path):
    from stwm.semantic import train_semantic

    tmp, dec, _ = smoke_ckpts
    last = next((tmp / "ck" / "semantic").iterdir()) / "last.pt"
    old = torch.load(last, weights_only=False)
    old["patch_critic"] = {}
    torch.save(old, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="v1.0"):
        train_semantic(load_config("configs/smoke.toml", smoke_overrides(tmp_path)), str(dec),
                       resume=str(tmp_path / "old.pt"))


def test_config_checks():
    with pytest.raises(ValueError, match="samples"):
        load_config(None, ["semantic.samples=0"])
    with pytest.raises(ValueError, match="cutoff"):
        load_config(None, ["entities.cutoff_min=3", "entities.cutoff_max=2"])
    with pytest.raises(ValueError, match="balance"):
        load_config(None, ["semantic.balance=-1"])
    with pytest.raises(KeyError, match="sees"):
        load_config(None, ["critic.sees=detail"])               # v1.0's key is gone, not silently ignored


def test_adaptive_weight_ties_the_critic_push_to_the_anchor():
    """With the weight applied, the critic terms' gradient at the chosen layer is `balance` times the anchor's,
    whatever their own scale; the weight carries no gradient itself."""
    p = torch.randn(6, 4, requires_grad=True)
    x = torch.randn(4, 3)
    anchor = (p @ x).square().mean()
    for scale in (1e-3, 1.0, 50.0):
        adv = scale * torch.sin(p @ x).sum()
        lam = adaptive_weight(anchor, adv, p, 0.5)
        assert not lam.requires_grad
        g_anchor, = torch.autograd.grad(anchor, p, retain_graph=True)
        g_adv, = torch.autograd.grad(lam * adv, p, retain_graph=True)
        assert torch.allclose(g_adv.norm(), 0.5 * g_anchor.norm(), rtol=1e-5)


def test_lowpass_detail_of_a_flat_latent_is_zero():
    """What the critic is shown as detail, z - L z, holds nothing of an entity's flat colour: L keeps every entity's
    local mean, so a latent constant inside each entity has no detail at all."""
    _, masks, sig, _ = batch(b=2, c=4)
    hard = (masks == masks.amax(1, keepdim=True)).float()
    flat = torch.einsum("bkhw,bkc->bchw", hard, torch.randn(2, masks.shape[1], 4))
    assert (flat - lowpass(flat, hard, sig)).abs().max() < 1e-5
