"""Prove every rule of AGENTS.md marked with a check mark on the PyTorch installed here, on CPU.

Each check shows the pitfall happening and the fix working, and prints the evidence (numbers, dtypes,
warnings). A rule that no longer holds on a new PyTorch fails here first, so the guide never drifts
from the library it describes. The first check (IDS) makes sure the marked rules of AGENTS.md and the
checks below are the same set.

Usage:
  python tools/check_guidelines.py              # every check, under 30 s on 4 CPU cores
  python tools/check_guidelines.py G1 L6 T4     # only these rules
  python tools/check_guidelines.py --fast       # skip the timing and memory measurements
  python tools/check_guidelines.py --list       # rule ids and one-line descriptions
"""

from __future__ import annotations

import argparse
import io
import math
import random
import re
import sys
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlcheck import (
    LiveSaved,
    assert_grads,
    bench,
    decay_groups,
    optimizer_coverage,
    overfit_one_batch,
    peak_rss_mb,
    saved_tensor_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
CHECKS: dict[str, tuple[Callable[[], str], bool]] = {}  # id -> (check, slow)


def rule(rid: str, slow: bool = False):
    """Register a check for rule `rid`. slow = it times or measures memory (skipped by --fast)."""
    def wrap(fn: Callable[[], str]) -> Callable[[], str]:
        CHECKS[rid] = (fn, slow)
        return fn
    return wrap


def caught(fn: Callable[[], object], exc: type[BaseException] = Exception) -> str | None:
    """Run fn; return the message of the exception it raised (None if it raised nothing)."""
    try:
        fn()
    except exc as e:
        return str(e).splitlines()[0][:110]
    return None


def warned(fn: Callable[[], object]) -> list[str]:
    """Run fn and return the messages of the warnings it emitted."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fn()
    return [str(x.message).splitlines()[0][:110] for x in w]


def mb(n: float) -> str:
    return f"{n / 2**20:.1f} MB"


# ================================================================================ G: where gradients go


@rule("G1")
def g1() -> str:
    """.grad accumulates over backward calls until zero_grad."""
    torch.manual_seed(0)
    lin, x = nn.Linear(3, 1), torch.randn(4, 3)
    lin(x).sum().backward()
    g = lin.weight.grad.clone()
    lin(x).sum().backward()
    assert torch.allclose(lin.weight.grad, 2 * g)
    torch.optim.SGD(lin.parameters(), lr=0.1).zero_grad()
    assert lin.weight.grad is None
    return "two backward passes without zero_grad: grad = 2x one pass; after zero_grad: None"


@rule("G2")
def g2() -> str:
    """zero_grad defaults to set_to_none=True, and optimizers skip parameters whose grad is None."""
    import inspect
    assert inspect.signature(torch.optim.Optimizer.zero_grad).parameters["set_to_none"].default is True
    moved = {}
    for none in (True, False):
        p = nn.Parameter(torch.ones(2))
        opt = torch.optim.SGD([p], lr=0.1, momentum=0.9)
        p.grad = torch.ones(2)
        opt.step()
        before = p.detach().clone()
        opt.zero_grad(set_to_none=none)  # None: the next step skips p; zeros: momentum keeps moving it
        opt.step()
        moved[none] = (p - before).abs().max().item()
    assert moved[True] == 0 and moved[False] > 0
    moved = moved[False]
    return f"set_to_none=True default; step after None grad: p unchanged; after zero grad: p moved {moved:.3f} (momentum)"


@rule("G3")
def g3() -> str:
    """A frozen parameter left in an optimizer still moves when its grad is a zero tensor."""
    p = nn.Parameter(torch.ones(3))
    opt = torch.optim.AdamW([p], lr=0.1, weight_decay=0.1)
    p.requires_grad_(False)
    p.grad = torch.zeros(3)              # e.g. zero_grad(set_to_none=False) or a manual zero fill
    opt.step()
    decayed = 1 - p[0].item()
    assert abs(decayed - 0.01) < 1e-6
    q = nn.Parameter(torch.ones(3))
    opt2 = torch.optim.AdamW([q], lr=0.1, weight_decay=0.1)
    q.requires_grad_(False)
    opt2.step()                          # grad None: skipped
    assert torch.equal(q, torch.ones(3))
    return f"frozen param with zero grad in AdamW(lr=0.1, wd=0.1): shrunk by {decayed:.3f}/step; with grad None: unchanged"


@rule("G4")
def g4() -> str:
    """Targets from a teacher or EMA network need no_grad or detach, or gradients flow into the teacher."""
    torch.manual_seed(0)
    student, teacher, x = nn.Linear(4, 4), nn.Linear(4, 4), torch.randn(8, 4)
    F.mse_loss(student(x), teacher(x)).backward()
    leaked = teacher.weight.grad is not None
    student.zero_grad(), teacher.zero_grad()
    with torch.no_grad():
        target = teacher(x)
    F.mse_loss(student(x), target).backward()
    assert leaked and teacher.weight.grad is None and student.weight.grad is not None
    return "target without no_grad: teacher gets grads; with no_grad: teacher grad None, student trains"


@rule("G5")
def g5() -> str:
    """Two-player (GAN) steps: freeze D during G's step, detach the fake during D's step."""
    torch.manual_seed(0)
    G, D, z = nn.Linear(4, 4), nn.Linear(4, 1), torch.randn(8, 4)
    F.softplus(-D(G(z))).mean().backward()                       # G step, D not frozen
    d_leak = D.weight.grad is not None
    G.zero_grad(), D.zero_grad()
    D.requires_grad_(False)
    F.softplus(-D(G(z))).mean().backward()                       # G step, D frozen
    D.requires_grad_(True)
    assert_grads(list(G.named_parameters(prefix="G")) + list(D.named_parameters(prefix="D")),
                 trained=["G."], untouched=["D."])
    G.zero_grad()
    F.softplus(D(G(z))).mean().backward()                        # D step without detach
    g_leak = G.weight.grad is not None
    G.zero_grad(), D.zero_grad()
    F.softplus(D(G(z).detach())).mean().backward()               # D step with detach
    assert d_leak and g_leak and G.weight.grad is None and D.weight.grad is not None
    return "G step w/o freezing D: D gets grads; D step w/o detach: G gets grads (and a backward through G); fixed: none"


@rule("G6")
def g6() -> str:
    """A @torch.no_grad() helper inside the training path silently stops everything before it from training."""
    torch.manual_seed(0)
    enc, head, x = nn.Linear(4, 4), nn.Linear(4, 1), torch.randn(8, 4)

    @torch.no_grad()
    def features(t: torch.Tensor) -> torch.Tensor:
        return enc(t)

    head(features(x)).sum().backward()   # no error
    assert enc.weight.grad is None and head.weight.grad is not None
    return "loss.backward() raised nothing; encoder grad None, head grad set"


@rule("G7")
def g7() -> str:
    """.data hides in-place changes from autograd (wrong grads, no error); a real in-place op raises."""
    w = torch.tensor([2.0], requires_grad=True)
    y = w * w                            # saves w for backward: dy/dw = 2w = 4
    w.data.mul_(10)
    y.backward()
    wrong = w.grad.item()
    a = torch.tensor([2.0], requires_grad=True) * 1
    y2 = a * a
    a.mul_(10)
    err = caught(lambda: y2.backward(), RuntimeError)
    assert wrong == 40.0 and err and "modified by an inplace operation" in err
    return f"via .data: grad {wrong:.0f} instead of 4, no error; in-place: RuntimeError '{err[:60]}...'"


@rule("G8")
def g8() -> str:
    """assert_grads (tools/mlcheck.py) catches a wrong routing in one backward pass."""
    torch.manual_seed(0)
    m = nn.ModuleDict({"enc": nn.Linear(4, 4), "head": nn.Linear(4, 1)})
    m["enc"].requires_grad_(False)
    m["head"](m["enc"](torch.randn(8, 4))).sum().backward()
    assert_grads(m.named_parameters(), trained=["head."], untouched=["enc."])
    err = caught(lambda: assert_grads(m.named_parameters(), trained=["enc."]), AssertionError)
    assert err
    return "frozen encoder + trained head pass; claiming the encoder trains fails with the list of bad params"


@rule("G9")
def g9() -> str:
    """A tensor carried across steps (RNN state, cached features) must be detached, not retain_graph'ed."""
    torch.manual_seed(0)
    cell, x = nn.Linear(4, 4), torch.randn(1, 4)

    def run(detach: bool) -> str | None:
        h = torch.zeros(1, 4)
        for _ in range(2):
            if detach:
                h = h.detach()
            h = torch.tanh(cell(h + x))
            cell.zero_grad()
            err = caught(lambda h=h: h.sum().backward(), RuntimeError)
            if err:
                return err
        return None

    err = run(False)
    assert err and "second time" in err and run(True) is None
    return f"state not detached: step 2 raises '{err[:50]}...'; detached: fine"


@rule("G10")
def g10() -> str:
    """A custom autograd.Function is checked with gradcheck in float64."""
    class Cube(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x ** 3

        @staticmethod
        def backward(ctx, g):
            x, = ctx.saved_tensors
            return g * 3 * x ** 2

    class CubeWrong(Cube):
        @staticmethod
        def backward(ctx, g):
            x, = ctx.saved_tensors
            return g * 2 * x ** 2

    x = torch.randn(5, dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(Cube.apply, (x,))
    bad = torch.autograd.gradcheck(CubeWrong.apply, (x,), raise_exception=False)
    assert ok and not bad
    return "correct backward passes gradcheck, a wrong one fails"


# ======================================================================================= L: the loop


@rule("L2")
def l2() -> str:
    """scheduler.step() after optimizer.step(); the other order skips the first learning rate."""
    def lrs(sched_first: bool) -> tuple[list[float], list[str]]:
        p = nn.Parameter(torch.ones(1))
        opt = torch.optim.SGD([p], lr=1.0)
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        used = []

        def loop():
            for _ in range(3):
                p.grad = torch.ones(1)
                if sched_first:
                    sch.step()
                used.append(opt.param_groups[0]["lr"])
                opt.step()
                if not sched_first:
                    sch.step()
        return used, warned(loop)

    good, w_good = lrs(False)
    bad, w_bad = lrs(True)
    assert good == [1.0, 0.5, 0.25] and bad == [0.5, 0.25, 0.125]
    assert not w_good and any("before `optimizer.step()`" in w for w in w_bad)
    return f"right order lr {good}; scheduler first {bad} + warning"


@rule("L3")
def l3() -> str:
    """Gradient accumulation: divide each micro-batch loss by the number of micro-batches (not with BatchNorm)."""
    torch.manual_seed(0)
    x, y = torch.randn(16, 8), torch.randn(16, 1)

    def grads(model: nn.Module, micro: int, scale: bool) -> torch.Tensor:
        model.zero_grad()
        for xb, yb in zip(x.chunk(micro), y.chunk(micro)):
            loss = F.mse_loss(model(xb), yb)
            (loss / micro if scale else loss).backward()
        return torch.cat([p.grad.flatten() for p in model.parameters()])

    lin = nn.Linear(8, 1)
    full, acc, raw = grads(lin, 1, True), grads(lin, 4, True), grads(lin, 4, False)
    torch.testing.assert_close(acc, full)
    torch.testing.assert_close(raw, 4 * full)
    bn = nn.Sequential(nn.Linear(8, 8), nn.BatchNorm1d(8), nn.Linear(8, 1))
    gap = (grads(bn, 4, True) - grads(bn, 1, True)).abs().max().item()
    assert gap > 1e-3
    return f"4 micro-batches / 4 == full batch (assert_close); without /4: 4x; with BatchNorm: differs by {gap:.3f}"


@rule("L4")
def l4() -> str:
    """With a GradScaler, unscale_ before clipping; it skips the step when a gradient is inf."""
    torch.manual_seed(0)
    lin, x = nn.Linear(4, 1), torch.randn(8, 4)
    true = torch.autograd.grad(lin(x).pow(2).mean(), lin.weight)[0]
    opt = torch.optim.SGD(lin.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    scaler.scale(lin(x).pow(2).mean()).backward()
    scaled = lin.weight.grad.clone()
    scaler.unscale_(opt)
    torch.testing.assert_close(scaled / 1024, true)
    torch.testing.assert_close(lin.weight.grad, true)
    opt.zero_grad()
    scaler.update()
    before = lin.weight.detach().clone()
    scaler.scale(lin(x).pow(2).mean()).backward()
    lin.weight.grad[0, 0] = float("inf")
    scale0 = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    assert torch.equal(lin.weight, before) and scaler.get_scale() == scale0 / 2
    return "before unscale_ grads are 1024x (clipping them clips the wrong norm); inf grad: step skipped, scale halved"


@rule("L5")
def l5() -> str:
    """eval() and no_grad() do different jobs: validation needs both."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.Dropout(0.5), nn.Linear(8, 1))
    x = torch.randn(16, 4)
    m.eval()
    builds_graph = m(x).requires_grad
    m.train()
    rm = m[1].running_mean.clone()
    with torch.no_grad():
        a, b = m(x), m(x)
    stats_moved = not torch.equal(rm, m[1].running_mean)
    assert builds_graph and stats_moved and not torch.equal(a, b)
    m.eval()
    with torch.no_grad():
        c, d = m(x), m(x)
    assert torch.equal(c, d) and not c.requires_grad
    return "eval() alone: graph built; no_grad() alone: BN stats move, dropout random; both: deterministic, no graph"


@rule("L6")
def l6() -> str:
    """Summing loss tensors across iterations keeps every iteration's graph alive."""
    torch.manual_seed(0)
    m, x = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1)), torch.randn(512, 256)
    with LiveSaved(exclude=[*m.parameters(), x]) as live:
        total = 0
        for _ in range(20):
            loss = m(x).pow(2).mean()
            total = total + loss              # the pitfall
        leak = live.bytes()
    del total, loss
    with LiveSaved(exclude=[*m.parameters(), x]) as live:
        total = torch.zeros(())
        for _ in range(20):
            loss = m(x).pow(2).mean()
            total += loss.detach()            # or loss.item() at log time
        kept = live.bytes()
    assert leak > 15 * kept
    return f"20 iterations: {mb(leak)} of activations kept alive vs {mb(kept)} (only the last graph)"


@rule("L7")
def l7() -> str:
    """At initialisation, a C-class classifier's cross-entropy is close to ln C."""
    torch.manual_seed(0)
    C = 10
    m = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, C))
    x, y = torch.randn(512, 64), torch.randint(0, C, (512,))
    with torch.no_grad():
        ce = F.cross_entropy(m(x), y).item()
        m[2].weight.mul_(20)
        ce_bad = F.cross_entropy(m(x), y).item()
    assert abs(ce - math.log(C)) < 0.15 and ce_bad > 2 * math.log(C)
    return f"ln {C} = {math.log(C):.2f}; default init {ce:.2f}; last layer x20 {ce_bad:.2f} (too confident at step 0)"


@rule("L8")
def l8() -> str:
    """A correct model, loss and loop can overfit one small batch."""
    torch.manual_seed(0)
    x, y = torch.randn(16, 32), torch.randint(0, 10, (16,))
    m = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))
    good = overfit_one_batch(m, lambda mod: F.cross_entropy(mod(x), y), steps=150)
    m2 = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))
    bug = overfit_one_batch(m2, lambda mod: F.cross_entropy(mod(x).detach().requires_grad_(), y), steps=150)
    assert good[-1] < 0.01 and bug[-1] > 0.9 * bug[0]
    return f"150 Adam steps: loss {good[0]:.2f} -> {good[-1]:.4f}; with a detach bug: {bug[0]:.2f} -> {bug[-1]:.2f}"


@rule("L10", slow=True)
def l10() -> str:
    """Anomaly detection finds the op that produced a NaN in backward, at a large cost: debugging only."""
    torch.manual_seed(0)
    m, x = nn.Sequential(*[nn.Linear(64, 64) for _ in range(8)]), torch.randn(32, 64)

    def step():
        m.zero_grad()
        m(x).sum().backward()

    plain = bench(step, repeats=20)["median"]
    with torch.autograd.detect_anomaly(check_nan=True):
        slow = bench(step, repeats=20)["median"]
    t = torch.tensor([0.0], requires_grad=True)
    with torch.autograd.detect_anomaly():
        err = caught(lambda: (t * torch.sqrt(t)).sum().backward(), RuntimeError)
    assert err and "nan" in err.lower() and slow > 1.5 * plain
    return f"anomaly mode {slow / plain:.1f}x slower on a small MLP step; names the op: '{err[:60]}...'"


# ================================================================================= A: modules and state


@rule("A1")
def a1() -> str:
    """Submodules in a plain list are invisible: no parameters, not moved, not saved."""
    class Bad(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [nn.Linear(2, 2) for _ in range(3)]

    class Good(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(nn.Linear(2, 2) for _ in range(3))

    nb, ng = len(list(Bad().parameters())), len(list(Good().parameters()))
    assert nb == 0 and ng == 6 and not Bad().state_dict()
    return f"list: {nb} params, empty state_dict; ModuleList: {ng} params"


@rule("A2")
def a2() -> str:
    """Non-learned state goes in register_buffer: it follows .to() and is saved; a plain attribute is not."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.plain = torch.zeros(2)
            self.register_buffer("buf", torch.zeros(2))
            self.register_buffer("derived", torch.zeros(2), persistent=False)

    m = M().to(torch.float64)
    keys = set(m.state_dict())
    assert m.buf.dtype == torch.float64 and m.plain.dtype == torch.float32 and keys == {"buf"}
    return "after .to(float64): buffer float64, plain attribute still float32; state_dict keys: buf only"


@rule("A3")
def a3() -> str:
    """F.dropout is active in eval() unless training=self.training is passed."""
    torch.manual_seed(0)

    class M(nn.Module):
        def forward(self, x, fixed: bool):
            return F.dropout(x, 0.5, training=self.training) if fixed else F.dropout(x, 0.5)

    m, x = M().eval(), torch.ones(1000)
    zeros_bad = (m(x, False) == 0).float().mean().item()
    assert zeros_bad > 0.4 and torch.equal(m(x, True), x)
    return f"model.eval(): F.dropout(x, 0.5) still zeroes {zeros_bad:.0%}; with training=self.training: identity"


@rule("A4")
def a4() -> str:
    """BatchNorm in train mode updates running stats even under no_grad, and fails on one value per channel."""
    bn = nn.BatchNorm1d(4).train()
    with torch.no_grad():
        bn(torch.randn(8, 4) + 5)
    moved = bn.running_mean.mean().item()
    err = caught(lambda: bn(torch.randn(1, 4)), ValueError)
    assert moved > 0.3 and err and "more than 1 value per channel" in err
    return f"no_grad forward in train(): running_mean moved to {moved:.2f}; batch of 1: '{err[:50]}...'"


@rule("A5")
def a5() -> str:
    """model.train() switches a frozen pretrained submodule back to train mode."""
    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4)).eval().requires_grad_(False)
            self.head = nn.Linear(4, 1)

    class Fixed(Wrapper):
        def train(self, mode: bool = True):
            super().train(mode)
            self.encoder.eval()
            return self

    w, f = Wrapper().train(), Fixed().train()
    assert w.encoder.training and not f.encoder.training
    return "frozen encoder.training after parent.train(): True; with an overridden train(): False"


@rule("A6")
def a6() -> str:
    """Calling module.forward(x) directly skips hooks; call module(x)."""
    calls = []
    lin = nn.Linear(2, 2)
    lin.register_forward_hook(lambda *a: calls.append(1))
    lin.forward(torch.ones(2))
    n_forward = len(calls)
    lin(torch.ones(2))
    assert n_forward == 0 and len(calls) == 1
    return "forward hook ran 0 times for .forward(x), once for module(x)"


@rule("A7")
def a7() -> str:
    """Build the optimizer after the model is final; optimizer_coverage finds stale or missing parameters."""
    m = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    opt = torch.optim.AdamW(m.parameters())
    m[1] = nn.Linear(4, 3)                       # head replaced after the optimizer was built
    cov = optimizer_coverage(m, opt)
    assert cov["missing"] == ["1.weight", "1.bias"] and len(cov["foreign"]) == 2
    m[0].requires_grad_(False)
    cov2 = optimizer_coverage(m, torch.optim.AdamW(m.parameters()))
    assert cov2["frozen"] == ["0.weight", "0.bias"]
    return f"new head never trains (missing {cov['missing']}); frozen params in optimizer: {cov2['frozen']}"


@rule("A8")
def a8() -> str:
    """torch.compile wraps the module: its state_dict keys gain an _orig_mod. prefix."""
    m = nn.Linear(2, 2)
    c = torch.compile(m)                          # lazy: nothing is compiled until the first call
    keys = list(c.state_dict())
    assert keys == ["_orig_mod.weight", "_orig_mod.bias"] and c._orig_mod is m
    return f"compiled keys {keys}; save m.state_dict() (or c._orig_mod's) instead"


@rule("A9")
def a9() -> str:
    """A bias right before a normalisation layer is cancelled by it: use bias=False."""
    torch.manual_seed(0)
    conv = nn.Conv2d(3, 8, 3, bias=True)
    bn = nn.BatchNorm2d(8).train()
    x = torch.randn(4, 3, 16, 16)
    out = bn(conv(x))
    with torch.no_grad():
        conv.bias.add_(5.0)
    out2 = bn(conv(x))
    (out2 * torch.randn_like(out2)).sum().backward()
    torch.testing.assert_close(out, out2, rtol=1e-4, atol=1e-4)
    ratio = (conv.bias.grad.abs().max() / conv.weight.grad.abs().max()).item()
    assert ratio < 1e-4
    return f"shifting the bias by 5 leaves the BN output unchanged; its grad is rounding noise ({ratio:.0e} of the weight grad)"


# ===================================================================================== O: optimizers


@rule("O1")
def o1() -> str:
    """Adam(weight_decay) is L2 inside the adaptive step, not weight decay; AdamW decays by lr*wd."""
    p1, p2 = nn.Parameter(torch.ones(1)), nn.Parameter(torch.ones(1))
    a = torch.optim.Adam([p1], lr=0.01, weight_decay=1e-4)
    w = torch.optim.AdamW([p2], lr=0.01, weight_decay=1e-4)
    for p, o in ((p1, a), (p2, w)):
        p.grad = torch.zeros(1)                   # the loss does not depend on p
        o.step()
    da, dw = 1 - p1.item(), 1 - p2.item()
    assert abs(da - 0.01) < 1e-4 and abs(dw - 1e-6) < 1e-7
    return f"zero loss gradient, wd=1e-4, lr=0.01: Adam moves p by {da:.4f} (~lr, Adam normalises the L2 term), AdamW by {dw:.0e} (lr*wd)"


@rule("O2")
def o2() -> str:
    """decay_groups puts biases and norm scales (ndim < 2) in a no-decay group and skips frozen params."""
    m = nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.Conv2d(8, 8, 3))
    m[0].requires_grad_(False)
    g = decay_groups(m, 0.05)
    shapes = [[tuple(p.shape) for p in grp["params"]] for grp in g]
    assert shapes == [[(8, 8, 3, 3)], [(8,), (8,), (8,)]] and g[1]["weight_decay"] == 0.0
    return f"decay: {shapes[0]}; no decay: {shapes[1]}; frozen conv left out"


@rule("O3", slow=True)
def o3() -> str:
    """On CPU the optimizer default is the per-parameter loop; fused and foreach give the same weights, faster."""
    torch.manual_seed(0)
    shapes = [(64, 64)] * 200 + [(64,)] * 200
    init = [torch.randn(s) for s in shapes]
    grads = [torch.randn(s) for s in shapes]
    res, times = {}, {}
    for kind in ("loop", "foreach", "fused"):
        ps = [nn.Parameter(t.clone()) for t in init]
        kw = {"loop": {"foreach": False}, "foreach": {"foreach": True}, "fused": {"fused": True}}[kind]
        opt = torch.optim.AdamW(ps, lr=1e-3, **kw)

        def step(ps=ps, opt=opt):
            for p, g in zip(ps, grads):
                p.grad = g
            opt.step()
        times[kind] = bench(step, repeats=10)["median"]
        res[kind] = torch.cat([p.detach().flatten() for p in ps])
    torch.testing.assert_close(res["foreach"], res["loop"])
    torch.testing.assert_close(res["fused"], res["loop"])
    from torch.optim.optimizer import _default_to_fused_or_foreach  # private: what the default picks
    fused_default, foreach_default = _default_to_fused_or_foreach([nn.Parameter(torch.ones(1))], False, False)
    assert not fused_default and not foreach_default
    return (f"CPU default: the loop; 400 tensors, step time: loop {times['loop'] * 1e3:.1f} ms, foreach {times['foreach'] * 1e3:.1f} ms, "
            f"fused {times['fused'] * 1e3:.1f} ms (same weights)")


# ===================================================================================== N: numerics


@rule("N1")
def n1() -> str:
    """cross_entropy takes logits; a softmax before it caps how low the loss can go and shrinks gradients."""
    logits = torch.tensor([[20.0] + [0.0] * 9], requires_grad=True)
    y = torch.tensor([0])
    good = F.cross_entropy(logits, y)
    bad = F.cross_entropy(logits.softmax(-1), y)
    floor = math.log(1 + 9 / math.e)
    assert good.item() < 1e-6 and abs(bad.item() - floor) < 1e-3
    return f"confident right answer: loss {good.item():.1e} with logits, {bad.item():.3f} with softmax first (floor ln(1+9/e))"


@rule("N2")
def n2() -> str:
    """Use the *_with_logits / log_softmax forms: sigmoid then BCE saturates and its gradient vanishes."""
    z = torch.tensor([30.0], requires_grad=True)
    y = torch.tensor([0.0])
    F.binary_cross_entropy(torch.sigmoid(z), y).backward()
    g_bad = z.grad.item()
    z.grad = None
    loss = F.binary_cross_entropy_with_logits(z, y)
    loss.backward()
    assert g_bad == 0.0 and abs(z.grad.item() - 1.0) < 1e-6 and abs(loss.item() - 30.0) < 1e-4
    return f"logit 30, label 0: sigmoid+BCE grad {g_bad}, with_logits grad {z.grad.item():.1f} (loss {loss.item():.1f})"


@rule("N3")
def n3() -> str:
    """Shape mismatches broadcast silently in hand-written losses: (N,1) - (N,) is (N,N)."""
    pred, target = torch.zeros(8, 1), torch.zeros(8)
    shape = tuple(((pred - target) ** 2).shape)
    w = warned(lambda: F.mse_loss(pred, target))
    assert shape == (8, 8) and any("different to the input size" in m for m in w)
    return f"(pred - target)**2 has shape {shape}, no warning; F.mse_loss warns"


@rule("N4")
def n4() -> str:
    """float16 overflows above 65504; bfloat16 accumulation stalls. Accumulate in float32."""
    torch.manual_seed(0)
    x = (torch.randn(25000) * 2).half()
    s16 = (x * x).sum().item()
    s32 = (x.float() ** 2).sum().item()
    acc = torch.zeros((), dtype=torch.bfloat16)
    for _ in range(1000):
        acc += 1
    assert math.isinf(s16) and math.isfinite(s32) and acc.item() == 256.0
    return f"fp16 sum of 25k squares: {s16}; in fp32: {s32:.0f}; bf16 running sum of 1000 ones: {acc.item():.0f}"


@rule("N5")
def n5() -> str:
    """CPU autocast(bfloat16): matmuls run in bf16, some losses in fp32, but plain reductions stay bf16."""
    lin, x = nn.Linear(8, 8), torch.randn(4, 8)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h = lin(x)
        dts = {"linear": h.dtype, "mse_loss": F.mse_loss(h, torch.zeros_like(h)).dtype,
               "cross_entropy": F.cross_entropy(h, torch.zeros(4, dtype=torch.long)).dtype,
               "sum": h.sum().dtype, "softmax": h.softmax(-1).dtype}
    assert dts == {"linear": torch.bfloat16, "mse_loss": torch.float32, "cross_entropy": torch.float32,
                   "sum": torch.bfloat16, "softmax": torch.bfloat16}
    return ", ".join(f"{k} {str(v)[6:]}" for k, v in dts.items())


@rule("N6")
def n6() -> str:
    """uint8 arithmetic wraps around; / promotes to float but + and * do not."""
    px = torch.tensor([200], dtype=torch.uint8)
    wrapped = (px + 100).item()
    div = (px / 255).dtype
    assert wrapped == 44 and div == torch.float32 and (px * 2).dtype == torch.uint8
    return f"uint8 200 + 100 = {wrapped}; 200 / 255 is {str(div)[6:]}; 200 * 2 stays uint8"


@rule("N7")
def n7() -> str:
    """torch.from_numpy and .numpy() share memory; torch.tensor copies."""
    a = np.zeros(3, dtype=np.float32)
    shared, copied = torch.from_numpy(a), torch.tensor(a)
    a[0] = 7
    back = shared.numpy()
    back[1] = 5
    assert shared[0] == 7 and copied[0] == 0 and a[1] == 5
    return "editing the array changed from_numpy's tensor, not torch.tensor's; editing .numpy() changed the tensor"


@rule("N8")
def n8() -> str:
    """Float addition is not associative: compare results with assert_close and stated tolerances, not ==."""
    a, b, c = torch.tensor(1e8), torch.tensor(-1e8), torch.tensor(1.0)
    left, right = ((a + b) + c).item(), (a + (b + c)).item()
    torch.manual_seed(0)
    x = torch.randn(10000)
    s1, s2 = x.sum(), x[torch.randperm(10000)].sum()
    torch.testing.assert_close(s1, s2)
    assert left != right
    return f"float32 (1e8 - 1e8) + 1 = {left:.0f}, 1e8 + (-1e8 + 1) = {right:.0f}; a shuffled sum differs by {abs(s1 - s2).item():.1e}"


# ======================================================================================= D: data


class _RandomItems(torch.utils.data.Dataset):
    """Items made only of random draws, to see how DataLoader workers seed their generators."""

    def __len__(self) -> int:
        return 8

    def __getitem__(self, i: int) -> torch.Tensor:
        return torch.tensor([np.random.rand(), random.random(), torch.rand(()).item(), torch.get_num_threads()])


@rule("D1", slow=True)
def d1() -> str:
    """DataLoader workers: torch, random and numpy are seeded per worker from the main torch RNG."""
    def draw(seed: int) -> torch.Tensor:
        torch.manual_seed(seed)
        dl = torch.utils.data.DataLoader(_RandomItems(), batch_size=2, num_workers=2)
        return torch.cat(list(dl))

    a, b, c = draw(0), draw(0), draw(1)
    vals = a[:, :3].flatten()
    assert torch.equal(a, b) and not torch.equal(a[:, :3], c[:, :3]) and len(set(vals.tolist())) == len(vals)
    assert (a[:, 3] == 1).all()
    return "same torch seed: same numpy/random/torch draws in workers; no repeats across workers; 1 torch thread per worker"


class _MappedItems(torch.utils.data.Dataset):
    """A dataset that applies a transform given at construction time."""

    def __init__(self, transform: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self.transform = transform

    def __len__(self) -> int:
        return 2

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.transform(torch.full((2,), float(i)))


def _double(x: torch.Tensor) -> torch.Tensor:
    return 2 * x


@rule("D2", slow=True)
def d2() -> str:
    """With forkserver or spawn workers (Python 3.14's default on Linux) the dataset is pickled: no lambdas."""
    import multiprocessing as mp

    def first(ds, ctx):
        return next(iter(torch.utils.data.DataLoader(ds, batch_size=2, num_workers=1, multiprocessing_context=ctx)))

    lam = _MappedItems(lambda x: 2 * x)
    assert torch.equal(first(lam, "fork"), torch.tensor([[0.0, 0.0], [2.0, 2.0]]))
    err = caught(lambda: first(lam, "forkserver"))
    ok = first(_MappedItems(_double), "forkserver")
    assert err and torch.equal(ok, torch.tensor([[0.0, 0.0], [2.0, 2.0]]))
    return (f"default start method here: {mp.get_start_method()}; lambda transform works with fork, fails with "
            f"forkserver ('{err[:45]}...'); a module-level function works with both")


# ============================================================================ R: reproducibility


def _tiny_run(steps: int, state: dict | None = None, keep: tuple[str, ...] = ("model", "opt", "rng")):
    """A tiny training run with dropout and Adam; resumes from `state` restoring only the parts in `keep`."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 16), nn.Dropout(0.3), nn.Linear(16, 1))
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    x, y = torch.randn(32, 8), torch.randn(32, 1)
    if state:
        if "model" in keep:
            m.load_state_dict(state["model"])
        if "opt" in keep:
            opt.load_state_dict(state["opt"])
        if "rng" in keep:
            torch.set_rng_state(state["rng"])
    for _ in range(steps):
        loss = F.mse_loss(m(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    buf = io.BytesIO()
    torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "rng": torch.get_rng_state(), "step": steps}, buf)
    buf.seek(0)
    return torch.load(buf), torch.cat([p.detach().flatten() for p in m.parameters()])


@rule("R1")
def r1() -> str:
    """Same seed, same code, same CPU: bit-identical weights."""
    _, w1 = _tiny_run(20)
    _, w2 = _tiny_run(20)
    assert torch.equal(w1, w2)
    return "two 20-step runs with dropout: torch.equal on every weight"


@rule("R2")
def r2() -> str:
    """Resume = model + optimizer + RNG (+ scheduler, scaler, step): then it matches an uninterrupted run."""
    _, straight = _tiny_run(10)
    half, _ = _tiny_run(5)
    _, resumed = _tiny_run(5, half)
    _, no_opt = _tiny_run(5, half, keep=("model", "rng"))
    _, no_rng = _tiny_run(5, half, keep=("model", "opt"))
    assert torch.equal(resumed, straight) and not torch.equal(no_opt, straight) and not torch.equal(no_rng, straight)
    d_opt, d_rng = (no_opt - straight).abs().max().item(), (no_rng - straight).abs().max().item()
    return f"5+5 resumed == 10 straight (bit-identical); without optimizer state off by {d_opt:.1e}, without RNG {d_rng:.1e}"


class _Custom:
    """A class that only a full pickle can load."""


@rule("R3")
def r3() -> str:
    """torch.load is weights_only by default: tensors and plain containers load, arbitrary objects do not."""
    import inspect
    assert inspect.signature(torch.load).parameters["weights_only"].default is None   # None means True since 2.6
    buf = io.BytesIO()
    torch.save({"w": torch.ones(2), "step": 3, "cfg": {"lr": 0.1, "name": "x", "sizes": [1, 2]}}, buf)
    buf.seek(0)
    ok = torch.load(buf)
    buf = io.BytesIO()
    torch.save({"obj": _Custom()}, buf)
    buf.seek(0)
    err = caught(lambda: torch.load(buf))
    buf = io.BytesIO()
    torch.save({"arr": np.zeros(2)}, buf)
    buf.seek(0)
    err_np = caught(lambda: torch.load(buf))
    assert ok["step"] == 3 and err and "weights_only" in err.lower().replace(" ", "_") and err_np
    return "dict of tensors/ints/floats/str/lists loads; a custom object and a numpy array are refused"


# ================================================================================ T: time


@rule("T1", slow=True)
def t1() -> str:
    """A Python loop over tensor rows pays the per-op overhead once per row; vectorise."""
    x = torch.randn(2000, 64)
    loop = bench(lambda: torch.stack([r.norm() for r in x]), repeats=5)["median"]
    vec = bench(lambda: x.norm(dim=1), repeats=20)["median"]
    torch.testing.assert_close(torch.stack([r.norm() for r in x]), x.norm(dim=1))
    assert loop > 10 * vec
    return f"row norms of 2000x64: loop {loop * 1e3:.2f} ms, vectorised {vec * 1e3:.3f} ms ({loop / vec:.0f}x)"


@rule("T3", slow=True)
def t3() -> str:
    """torch.cat inside a loop copies everything each time (quadratic); collect in a list, cat once."""
    rows = [torch.randn(1, 2048) for _ in range(2000)]

    def grow():
        out = rows[0]
        for r in rows[1:]:
            out = torch.cat([out, r])
        return out

    slow, fast = bench(grow, repeats=3)["median"], bench(lambda: torch.cat(rows), repeats=10)["median"]
    assert torch.equal(grow(), torch.cat(rows)) and slow > 10 * fast
    return f"2000 rows: cat in a loop {slow * 1e3:.0f} ms, one cat {fast * 1e3:.1f} ms ({slow / fast:.0f}x)"


@rule("T4", slow=True)
def t4() -> str:
    """channels_last for conv nets on CPU: measure on your machine (oneDNN prefers it)."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
                        nn.Conv2d(64, 32, 3, padding=1))
    x = torch.randn(8, 32, 64, 64)

    def step(model, inp):
        model.zero_grad(set_to_none=True)
        model(inp).sum().backward()

    nchw = bench(lambda: step(net, x), repeats=5)["median"]
    out1 = net(x)
    net_cl, x_cl = net.to(memory_format=torch.channels_last), x.contiguous(memory_format=torch.channels_last)
    nhwc = bench(lambda: step(net_cl, x_cl), repeats=5)["median"]
    torch.testing.assert_close(net_cl(x_cl), out1, rtol=1e-4, atol=1e-4)
    return f"3-conv fwd+bwd, 8x32x64x64: NCHW {nchw * 1e3:.0f} ms, channels_last {nhwc * 1e3:.0f} ms ({nchw / nhwc:.2f}x)"


@rule("T5")
def t5() -> str:
    """Tensors made under inference_mode cannot be saved for backward later."""
    lin = nn.Linear(4, 4)
    with torch.inference_mode():
        feats = torch.randn(2, 4) * 2
    err = caught(lambda: lin(feats).pow(2).sum().backward(), RuntimeError)
    with torch.no_grad():
        feats2 = torch.randn(2, 4) * 2
    lin(feats2).pow(2).sum().backward()
    assert err and "inference" in err.lower()
    return f"inference_mode tensor into a trained layer: '{err[:60]}...'; a no_grad tensor works"


@rule("T7", slow=True)
def t7() -> str:
    """bf16 autocast on CPU: faster only with native bf16 units (AVX512-BF16/AMX); measure."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 1024))
    x = torch.randn(256, 1024)

    def step(bf16: bool):
        net.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            out = net(x)
        out.float().pow(2).mean().backward()
        return out

    f32, b16 = bench(lambda: step(False), repeats=5)["median"], bench(lambda: step(True), repeats=5)["median"]
    with torch.no_grad():
        a = net(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            b = net(x).float()
    rel = ((a - b).norm() / a.norm()).item()
    assert rel < 2e-2
    cap = torch.backends.cpu.get_cpu_capability()
    return f"CPU {cap}: MLP step fp32 {f32 * 1e3:.0f} ms, bf16 autocast {b16 * 1e3:.0f} ms ({f32 / b16:.2f}x), rel. error {rel:.1e}"


@rule("T8")
def t8() -> str:
    """TF32 defaults on NVIDIA GPUs: off for matmuls, on for cuDNN convolutions; fp32_precision is the new switch."""
    conv = torch.backends.cudnn.conv.fp32_precision
    mm = torch.backends.cuda.matmul.fp32_precision
    assert conv == "tf32" and mm != "tf32" and torch.get_float32_matmul_precision() == "highest"
    return f"cudnn.conv.fp32_precision={conv!r}, cuda.matmul.fp32_precision={mm!r}, matmul precision 'highest'"


@rule("T10", slow=True)
def t10() -> str:
    """Matrix chains: the multiplication order changes the cost by a factor of n."""
    torch.manual_seed(0)
    n = 1024
    A, B, v = torch.randn(n, n), torch.randn(n, n), torch.randn(n, 1)
    left = bench(lambda: (A @ B) @ v, repeats=5)["median"]
    right = bench(lambda: A @ (B @ v), repeats=20)["median"]
    torch.testing.assert_close((A @ B) @ v, A @ (B @ v), rtol=1e-3, atol=1e-2)
    assert left > 10 * right
    return f"n={n}: (A@B)@v {left * 1e3:.1f} ms (O(n^3)), A@(B@v) {right * 1e3:.2f} ms (O(n^2)), {left / right:.0f}x"


# ================================================================================ M: memory


@rule("M1")
def m1() -> str:
    """Activations saved for backward are the training memory; no_grad saves none."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1))
    x = torch.randn(4, 3, 64, 64)
    train = saved_tensor_bytes(lambda: net(x), exclude=net.parameters())
    with torch.no_grad():
        none = saved_tensor_bytes(lambda: net(x), exclude=net.parameters())
    assert train > 0 and none == 0
    return f"2-conv forward at 4x3x64x64: {mb(train)} saved for backward; under no_grad: {none} bytes"


@rule("M2", slow=True)
def m2() -> str:
    """Activation checkpointing: fewer saved bytes, same gradients, more time; pass use_reentrant explicitly."""
    from torch.utils.checkpoint import checkpoint
    torch.manual_seed(0)
    blocks = nn.ModuleList(nn.Sequential(nn.Linear(512, 2048), nn.GELU(), nn.Linear(2048, 512)) for _ in range(4))
    x = torch.randn(512, 512, requires_grad=True)

    def fwd(ck: bool) -> torch.Tensor:
        h = x
        for b in blocks:
            h = checkpoint(b, h, use_reentrant=False) if ck else b(h)
        return h

    plain = saved_tensor_bytes(lambda: fwd(False), exclude=blocks.parameters())
    ckpt = saved_tensor_bytes(lambda: fwd(True), exclude=blocks.parameters())
    g = [torch.autograd.grad(fwd(ck).sum(), x)[0] for ck in (False, True)]
    torch.testing.assert_close(g[0], g[1])
    t_plain = bench(lambda: fwd(False).sum().backward(), repeats=5)["median"]
    t_ckpt = bench(lambda: fwd(True).sum().backward(), repeats=5)["median"]
    w = warned(lambda: checkpoint(blocks[0], x))
    assert ckpt < plain / 3 and any("use_reentrant" in m for m in w)
    return (f"4 MLP blocks: saved {mb(plain)} -> {mb(ckpt)}, same grads, step {t_plain * 1e3:.0f} -> "
            f"{t_ckpt * 1e3:.0f} ms; no use_reentrant: warning")


@rule("M3")
def m3() -> str:
    """expand is a view (stride 0, no copy); repeat allocates."""
    x = torch.randn(1, 1000)
    e, r = x.expand(1000, 1000), x.repeat(1000, 1)
    assert e.data_ptr() == x.data_ptr() and e.stride() == (0, 1) and r.data_ptr() != x.data_ptr()
    return f"expand(1000, 1000): 0 new bytes; repeat: {mb(r.numel() * 4)}"


@rule("M4")
def m4() -> str:
    """After permute, view raises and reshape silently copies."""
    x = torch.randn(4, 8, 16)
    p = x.permute(0, 2, 1)
    err = caught(lambda: p.view(4, -1), RuntimeError)
    copied = p.reshape(4, -1).data_ptr() != x.data_ptr()
    same = x.reshape(4, -1).data_ptr() == x.data_ptr()
    assert err and copied and same
    return "permuted.view(): RuntimeError; permuted.reshape(): new storage; contiguous.reshape(): a view"


@rule("M5", slow=True)
def m5() -> str:
    """Pairwise distances: broadcasting materialises N*M*D floats; cdist (or a chunked loop) does not."""
    setup = "torch.manual_seed(0); a, b = torch.randn(1000, 64), torch.randn(1000, 64)"
    naive = peak_rss_mb("d = (a[:, None] - b[None]).norm(dim=-1)", setup)
    cd = peak_rss_mb("d = torch.cdist(a, b)", setup)
    a, b = torch.randn(200, 64), torch.randn(200, 64)
    torch.testing.assert_close(torch.cdist(a, b), (a[:, None] - b[None]).norm(dim=-1), rtol=1e-4, atol=1e-4)
    assert naive["delta"] > 5 * max(cd["delta"], 1.0)
    return f"1000x1000 distances, D=64: broadcast +{naive['delta']:.0f} MB peak, cdist +{cd['delta']:.0f} MB"


# ============================================================================ B: measuring


@rule("B1", slow=True)
def b1() -> str:
    """The first call is slower (lazy init, allocation); torch.utils.benchmark.Timer defaults to 1 thread."""
    import inspect

    import torch.utils.benchmark as tb
    assert inspect.signature(tb.Timer).parameters["num_threads"].default == 1
    torch.manual_seed(0)
    conv, x = nn.Conv2d(64, 64, 3, padding=1), torch.randn(4, 64, 56, 56)
    r = bench(lambda: conv(x), repeats=10)
    return f"conv first call {r['first'] * 1e3:.1f} ms vs median {r['median'] * 1e3:.1f} ms ({r['first'] / r['median']:.1f}x); Timer(num_threads=1) by default"


@rule("B3", slow=True)
def b3() -> str:
    """Peak memory cannot be compared within one process: the high-water mark stays at the earlier peak."""
    r = peak_rss_mb("""
        import resource
        big = torch.ones(2**27); del big          # 512 MB, freed
        small = torch.ones(2**24)                  # 64 MB
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print("RU", ru)
    """)
    fresh = peak_rss_mb("small = torch.ones(2**24)")
    assert r["delta"] > 400 and fresh["delta"] < 150
    return f"64 MB tensor measured after a freed 512 MB one: +{r['delta']:.0f} MB; in a fresh process: +{fresh['delta']:.0f} MB"


# ============================================================================== consistency


def marked_ids(path: Path) -> set[str]:
    """Rule ids marked as checked in AGENTS.md: bullets that start with **ID ✓**."""
    return set(re.findall(r"\*\*([A-Z]\d+) ✓\*\*", path.read_text(encoding="utf-8")))


def check_ids(path: Path) -> str:
    marked, have = marked_ids(path), set(CHECKS)
    assert marked == have, f"marked but no check: {sorted(marked - have)}; check but not marked: {sorted(have - marked)}"
    return f"{len(marked)} rules marked in {path.name}, {len(have)} checks"


# ===================================================================================== main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Prove the checked rules of AGENTS.md on the installed PyTorch (CPU).",
        epilog="examples:\n  python tools/check_guidelines.py\n  python tools/check_guidelines.py G1 L6 T4\n"
               "  python tools/check_guidelines.py --fast",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sel = ap.add_argument_group("what to run")
    sel.add_argument("ids", nargs="*", help="rule ids to check, e.g. G1 L6 (default: all)")
    sel.add_argument("--fast", action="store_true", help="skip the timing and memory measurements (default: off)")
    sel.add_argument("--list", action="store_true", help="print the rule ids and what each check proves, then exit")
    env = ap.add_argument_group("environment")
    env.add_argument("--threads", type=int, default=None, help="torch.set_num_threads for the run (default: torch's)")
    env.add_argument("--agents", type=Path, default=ROOT / "AGENTS.md",
                     help="the guide whose marked rules must match the checks (default: AGENTS.md at the repo root)")
    args = ap.parse_args(argv)

    if args.list:
        for rid, (fn, slow) in CHECKS.items():
            print(f"{rid:4} {'(slow) ' if slow else ''}{fn.__doc__.splitlines()[0]}")
        return 0
    if args.threads:
        torch.set_num_threads(args.threads)
    unknown = [i for i in args.ids if i not in CHECKS]
    if unknown:
        ap.error(f"unknown rule ids: {unknown}")

    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads, CPU {torch.backends.cpu.get_cpu_capability()}")
    todo = [("IDS", lambda: check_ids(args.agents))] if not args.ids else []
    todo += [(rid, fn) for rid, (fn, slow) in CHECKS.items()
             if (not args.ids or rid in args.ids) and not (args.fast and slow and rid not in args.ids)]
    failed = 0
    t_all = time.perf_counter()
    for rid, fn in todo:
        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ev, ok = fn(), True
        except Exception as e:  # noqa: BLE001 - report every failure, keep going
            ev, ok = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}", False
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} {rid:4} {time.perf_counter() - t0:5.1f}s  {ev}", flush=True)
    print(f"{len(todo) - failed}/{len(todo)} passed in {time.perf_counter() - t_all:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
