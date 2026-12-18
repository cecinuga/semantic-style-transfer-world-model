"""Small test helpers for PyTorch training code: where gradients go, what an optimizer covers, how much
memory autograd keeps, how long a step takes and how much RAM a piece of code peaks at.

AGENTS.md asks for these checks on every change to a model, a loss or a training loop. They are plain
functions with no state, so a test can import them from the repo root:

    from tools.mlcheck import grad_report, optimizer_coverage

and tools/check_guidelines.py uses them to prove the rules of AGENTS.md on the installed PyTorch.
Everything runs on CPU; nothing here imports the project's own code.
"""

from __future__ import annotations

import gc
import os
import statistics
import subprocess
import sys
import textwrap
import time
import weakref
from collections.abc import Callable, Iterable
from typing import Any, Self

import torch

# ------------------------------------------------------------------------------------------- gradients


def grad_report(named_params: Iterable[tuple[str, torch.Tensor]]) -> dict[str, str]:
    """Classify the .grad of every parameter after a backward pass.

    Returns {name: state} with state one of:
      "none"      the parameter got no gradient at all (not in the graph, frozen, or zeroed with set_to_none)
      "zero"      a gradient tensor that is exactly zero everywhere (in the graph, but the loss ignores it)
      "nonfinite" the gradient holds a NaN or an inf
      "ok"        a finite gradient that is not all zero
    """
    out = {}
    for name, p in named_params:
        g = p.grad
        if g is None:
            out[name] = "none"
        elif not torch.isfinite(g).all():
            out[name] = "nonfinite"
        elif not g.any():
            out[name] = "zero"
        else:
            out[name] = "ok"
    return out


def assert_grads(named_params: Iterable[tuple[str, torch.Tensor]], trained: Iterable[str] = (),
                 untouched: Iterable[str] = ()) -> dict[str, str]:
    """Assert the gradient routing of one backward pass.

    `trained` and `untouched` are name prefixes (as in model.named_parameters()). Every parameter under a
    `trained` prefix must have an "ok" gradient; every parameter under an `untouched` prefix must have none
    (grad is None). Parameters matching neither are not checked. Returns the full grad_report for logging.
    """
    rep = grad_report(named_params)
    trained, untouched = tuple(trained), tuple(untouched)
    bad = [f"{n}: {s} (expected ok)" for n, s in rep.items() if n.startswith(trained) and trained and s != "ok"]
    bad += [f"{n}: {s} (expected none)" for n, s in rep.items() if n.startswith(untouched) and untouched and s != "none"]
    assert not bad, "gradient routing is wrong:\n  " + "\n  ".join(bad)
    return rep


def optimizer_coverage(model: torch.nn.Module, *optimizers: torch.optim.Optimizer) -> dict[str, list[str]]:
    """Compare the model's parameters with what the optimizers will update.

    Returns three lists of parameter names (empty lists mean all is well):
      "missing"    requires_grad=True but in no optimizer: it never trains
      "frozen"     requires_grad=False but in an optimizer: weight decay or momentum can still move it
      "duplicated" in more than one param group or optimizer: it is updated twice per step
    Parameters that are in an optimizer but not in the model are reported as "foreign" (stale references,
    e.g. the optimizer was built before a layer was replaced).
    """
    names = {id(p): n for n, p in model.named_parameters()}
    seen: dict[int, int] = {}
    foreign = []
    for opt in optimizers:
        for group in opt.param_groups:
            for p in group["params"]:
                seen[id(p)] = seen.get(id(p), 0) + 1
                if id(p) not in names:
                    foreign.append(f"<{tuple(p.shape)} not in model>")
    out = {"missing": [], "frozen": [], "duplicated": [], "foreign": foreign}
    for n, p in model.named_parameters():
        k = seen.get(id(p), 0)
        if p.requires_grad and k == 0:
            out["missing"].append(n)
        if not p.requires_grad and k > 0:
            out["frozen"].append(n)
        if k > 1:
            out["duplicated"].append(n)
    return out


def decay_groups(model: torch.nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Two AdamW param groups: weight decay on matrices and conv kernels (ndim >= 2), none on biases, norm
    scales and other vectors. Frozen parameters are left out."""
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


# --------------------------------------------------------------------------------------------- memory


def saved_tensor_bytes(fn: Callable[[], Any], exclude: Iterable[torch.Tensor] = ()) -> int:
    """Bytes of the distinct storages that autograd saves for backward while fn() runs (activation memory).

    Storages of `exclude` (pass model.parameters()) are not counted, so the number is the activations only.
    Device independent and deterministic: use it to compare two versions of a forward pass.
    """
    skip = {t.untyped_storage().data_ptr() for t in exclude}
    seen: dict[int, int] = {}

    def pack(t: torch.Tensor) -> torch.Tensor:
        s = t.untyped_storage()
        if s.data_ptr() not in skip:
            seen[s.data_ptr()] = s.nbytes()
        return t.detach()  # returning t itself would tie a saved output to its own grad_fn: a cycle gc can't free

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn()
    return sum(seen.values())


class _Box:
    """What the graph holds instead of a saved tensor, so that its lifetime can be watched with a weakref (a
    tensor's own Python object can outlive the graph that saved it)."""

    __slots__ = ("__weakref__", "t")

    def __init__(self, t: torch.Tensor) -> None:
        self.t = t.detach()   # not t itself: a saved output's grad_fn points back to the box (a C++ cycle gc can't break)


class LiveSaved:
    """Track how many bytes saved for backward are still held by a graph, to catch graphs kept by mistake.

    with LiveSaved(exclude=[*model.parameters(), x]) as live:
        ... run several iterations ...
        print(live.bytes())    # bytes of saved tensors whose graph is still alive
    """

    def __init__(self, exclude: Iterable[torch.Tensor] = ()) -> None:
        self._skip = {t.untyped_storage().data_ptr() for t in exclude}   # e.g. parameters and inputs
        self._refs: list[weakref.ref] = []
        self._ctx = torch.autograd.graph.saved_tensors_hooks(self._pack, lambda box: box.t)

    def _pack(self, t: torch.Tensor) -> _Box:
        box = _Box(t)
        self._refs.append(weakref.ref(box))
        return box

    def bytes(self) -> int:
        gc.collect()
        alive = {}
        for r in self._refs:
            box = r()
            if box is not None:
                s = box.t.untyped_storage()
                if s.data_ptr() not in self._skip:
                    alive[s.data_ptr()] = s.nbytes()
        return sum(alive.values())

    def __enter__(self) -> Self:
        self._ctx.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        self._ctx.__exit__(*exc)


_CHILD_PRELUDE = """
import resource, sys, torch
if {threads} is not None:
    torch.set_num_threads({threads})

def _rss(field):
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(field):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # no /proc: whole-process peak
    return r / 1024 / (1024 if sys.platform == "darwin" else 1)

def _reset_peak():
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")  # resets VmHWM to the current RSS (Linux)
    except OSError:
        pass
"""


def peak_rss_mb(work: str, setup: str = "", threads: int | None = None, timeout: float = 300) -> dict[str, float]:
    """Run `setup` then `work` (Python source) in a fresh interpreter and return its memory in MB:
    {"base": RSS after setup, "peak": peak RSS during work, "delta": peak - base}.

    A fresh process per measurement, because the allocator keeps freed memory: a second variant measured in
    the same process would start from the first one's high-water mark. On Linux the peak is reset after
    setup (/proc/self/clear_refs), so "delta" is the work alone; elsewhere "peak" is the whole process.
    torch is imported before setup.
    """
    child = "\n".join([
        _CHILD_PRELUDE.format(threads=threads),
        textwrap.dedent(setup),
        "_base = _rss('VmRSS:')",
        "_reset_peak()",
        textwrap.dedent(work),
        "print('RSS', _base, _rss('VmHWM:'))",
    ])
    env = dict(os.environ, PYTHONHASHSEED="0")
    out = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, timeout=timeout, env=env,
                         check=False)
    if out.returncode != 0:
        raise RuntimeError(f"child failed:\n{out.stderr[-2000:]}")
    line = [x for x in out.stdout.splitlines() if x.startswith("RSS ")][-1]
    base, peak = map(float, line.split()[1:])
    return {"base": base, "peak": peak, "delta": peak - base}


# ----------------------------------------------------------------------------------------------- time


def bench(fn: Callable[[], Any], repeats: int = 10, warmup: int = 2) -> dict[str, float]:
    """Wall time of fn() in seconds: {"first": the very first call, "median", "q1", "q3"} over `repeats`
    calls after `warmup` calls. Synchronizes CUDA around each call when it is available, so the clock
    measures the work and not the launch."""
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    sync()
    t0 = time.perf_counter()
    fn()
    sync()
    first = time.perf_counter() - t0
    for _ in range(max(warmup - 1, 0)):
        fn()
    sync()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t0)
    q = statistics.quantiles(times, n=4) if len(times) > 1 else [times[0]] * 3
    return {"first": first, "median": statistics.median(times), "q1": q[0], "q3": q[2]}


# ---------------------------------------------------------------------------------------------- loops


def overfit_one_batch(model: torch.nn.Module, loss_fn: Callable[[torch.nn.Module], torch.Tensor],
                      steps: int = 200, lr: float = 1e-2) -> list[float]:
    """Train `model` on one fixed batch (loss_fn(model) computes the loss on it) with Adam and return the loss
    curve. A correct model, loss and loop drive it close to zero; a flat curve means a bug, not a bad
    hyper-parameter."""
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    curve = []
    for _ in range(steps):
        loss = loss_fn(model)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        curve.append(loss.item())
    return curve
