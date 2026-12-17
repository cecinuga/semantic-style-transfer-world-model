"""The semantic stage: its state at initialisation, where gradients go, overfitting one batch, and the smoke run
end to end with a resume."""

from __future__ import annotations

import os

import pytest
import torch
from conftest import ROOT, smoke_overrides

from stwm.config import load_config
from stwm.critics import PatchCritic, WorldCritic, random_patches
from stwm.generator import Generator
from stwm.semantic import Step, critic_view
from stwm.world import fixed_map, lowpass, random_entities, world_code


def batch(seed: int = 0, b: int = 2, c: int = 8, n: int = 8):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(b, c, n, n, generator=g)
    masks, sig = random_entities(b, 2, n, n, 1.5, 0.2, (0.5, 2.0), g)
    return z, masks, sig, fixed_map(masks, 0)


def test_output_is_the_kept_bands_at_init():
    z, masks, sig, fixed = batch()
    G = Generator(8, 16, [16], [2])
    zt, s, out = Step(G).run(z, world_code(z), world_code(z.flip(0)), masks, sig, fixed)
    assert torch.equal(out, s)


def test_gradients_reach_only_the_module_being_trained():
    z, masks, sig, fixed = batch()
    G, C, P = Generator(8, 16, [16], [2]), WorldCritic(8, 16, [16], [1]), PatchCritic(8, 4, 16, 1, hidden=16)
    torch.nn.init.normal_(G.head[1].weight, std=0.1)
    w2 = world_code(z.flip(0))
    for m in (C, P):
        m.requires_grad_(False)
    _, _, out = Step(G).run(z, world_code(z), w2, masks, sig, fixed)
    (-C(out, w2).mean() - P(random_patches(out, 2, 4), random_patches(z, 2, 4)).mean()).backward()
    assert all(p.grad is not None for p in G.parameters() if p.requires_grad)
    assert all(p.grad is None for m in (C, P) for p in m.parameters())
    G.zero_grad(set_to_none=True)
    G.requires_grad_(False)
    for m in (C, P):
        m.requires_grad_(True)
    C(out.detach(), w2).mean().backward()
    assert all(p.grad is None for p in G.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in C.parameters())


def test_overfits_one_batch():
    """With its own world code G must be able to put back the detail the low-pass removed: on one fixed batch the
    rebuild error has to fall far below the error of the kept bands alone."""
    torch.manual_seed(0)
    z, masks, sig, fixed = batch(b=2)
    G = Generator(8, 16, [32], [3])
    opt = torch.optim.Adam(G.parameters(), lr=3e-3)
    step, w = Step(G), world_code(z)
    zt, s, _ = step.run(z, w, w, masks, sig, fixed)
    start = (s - zt).abs().mean().item()
    for _ in range(300):
        zt, _, out = step.run(z, w, w, masks, sig, fixed)
        loss = (out - zt).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.15 * start


def test_smoke_run_and_resume(smoke_ckpts, capsys):
    from stwm.semantic import train_semantic

    tmp, dec, sem = smoke_ckpts
    ck = torch.load(sem, weights_only=False)
    assert ck["kind"] == "semantic" and ck["step"] == 12 and "world_critic" not in ck
    runs = sorted((tmp / "ck" / "semantic").iterdir())
    last = runs[-1] / "last.pt"
    full = torch.load(last, weights_only=False)
    assert {"world_critic", "patch_critic", "opt_g", "opt_c", "ada", "generator_ema"} <= set(full)
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        out = train_semantic(load_config("configs/smoke.toml", smoke_overrides(tmp) + ["semantic.steps=14"]),
                             str(dec), resume=str(last))
    finally:
        os.chdir(cwd)
    assert torch.load(out, weights_only=False)["step"] == 14
    assert f"Resumed from {last} at step 12." in capsys.readouterr().out


def test_validation_numbers_at_init():
    """G writes nothing at step 0: the rebuild ratio is exactly 1, and there is no world effect and no drift."""
    from types import SimpleNamespace

    from stwm.semantic import evaluate

    z, masks, sig, fixed = batch(b=3)
    g = torch.Generator().manual_seed(9)
    t = torch.randn(2, 8, 8, 8, generator=g) * 0.5 + 1
    val = SimpleNamespace(z=z, z_code=z.roll(1, -1), t=t, t_code=t.roll(1, -2), masks=masks, sigmas=sig, fixed=fixed)
    ev, pics = evaluate(Generator(8, 16, [16], [2]), val)
    assert ev["val/rec_ratio"] == 1.0 and ev["val/world_effect"] == 0.0 and ev["val/drift"] == 0.0
    # the low-pass is not a projection, so the content's own detail moves the kept bands: a positive floor
    assert ev["val/drift_identity"] > 0
    assert len(pics["outs"]) == 2


def test_critic_view_latent_is_the_latent_itself():
    """The default view is the same tensor, so the default training path is unchanged."""
    z, masks, sig, _ = batch()
    assert critic_view(z, masks, sig, "latent") is z


def test_critic_view_detail_hides_the_coarse_layout():
    """L keeps every entity's local mean, so a latent that is constant inside each entity has no detail at all;
    added fine noise is what the critics see."""
    _, masks, sig, _ = batch(b=2, c=4)
    hard = (masks == masks.amax(1, keepdim=True)).float()
    flat = torch.einsum("bkhw,bkc->bchw", hard, torch.randn(2, masks.shape[1], 4))
    assert critic_view(flat, hard, sig, "detail").abs().max() < 1e-5
    noise = torch.randn_like(flat) * 0.1
    seen = critic_view(flat + noise, hard, sig, "detail")
    torch.testing.assert_close(seen, noise - lowpass(noise, hard, sig), rtol=1e-4, atol=1e-5)


def test_aug_r_is_logged(smoke_ckpts, tmp_path, monkeypatch):
    """ADA's r used to be logged only when (step + 1) % aug_every == 0 and step % log_every == 0, which never
    happens when both are even (only the last step slipped through): it must be logged at the first log step after
    each update. The smoke run updates p every 2 steps and logs every 2 over 12 steps."""
    from stwm.semantic import train_semantic
    from stwm_utils.tracking import TrainingRun

    logged = []
    monkeypatch.setattr(TrainingRun, "log", lambda self, values, step=None: logged.append(dict(values)))
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        train_semantic(load_config("configs/smoke.toml", smoke_overrides(tmp_path)), str(smoke_ckpts[1]))
    finally:
        os.chdir(cwd)
    assert sum("aug/r" in v for v in logged) >= 5


def test_critic_sees_detail_smoke(smoke_ckpts):
    from stwm.semantic import train_semantic

    tmp, dec, _ = smoke_ckpts
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        out = train_semantic(load_config("configs/smoke.toml", smoke_overrides(tmp / "detail")
                                         + ["critic.sees=detail", "semantic.steps=4"]), str(dec))
    finally:
        os.chdir(cwd)
    assert torch.load(out, weights_only=False)["step"] == 4


def test_critic_sees_is_checked():
    with pytest.raises(ValueError, match="critic.sees"):
        load_config(None, ["critic.sees=details"])
