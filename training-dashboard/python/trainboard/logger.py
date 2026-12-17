"""The logging side: a Run writes one folder of plain files that the dashboard reads.

Layout of a run folder (format version 1):

    <logdir>/<run id>/
      run.json        everything that is not a time series: name, config, metric
                      definitions, stages, models, gates, progress, latest values
      scalars.jsonl   one line per log() call: {"t", "step", "stage", "values": {...}}
      events.jsonl    one line per event: {"t", "level", "msg", "stage"}
      media.jsonl     one line per image:  {"t", "step", "stage", "tag", "path", "caption"}
      media/          the PNG files that media.jsonl points to

Append-only JSON lines mean the server can tail a file from a byte offset and the
browser only ever downloads what is new. run.json is small and rewritten atomically
(write a temp file, then rename), so a reader never sees half of it.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import struct
import threading
import time
import traceback
import zlib
from pathlib import Path
from typing import Any, Iterable, Mapping

FORMAT_VERSION = 1
GOALS = {"min", "max", None}
GATE_STATUS = {"pass", "fail", "pending", "warn"}


# ---------------------------------------------------------------------------
# small helpers


def _now() -> float:
    return time.time()


def _slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "-", text.strip()).strip("-").lower()
    return s or "run"


def _clean(value: Any) -> Any:
    """Make a value JSON-safe: NaN and inf become None (JSON has no NaN), numpy and
    torch scalars become Python numbers, paths and other objects become strings."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_clean(v) for v in value]
    item = getattr(value, "item", None)  # numpy / torch scalars and 0-d tensors
    if callable(item):
        try:
            return _clean(item())
        except (TypeError, ValueError, RuntimeError):
            pass
    return str(value)


def _atomic_write_json(path: Path, data: Any) -> None:
    """Write to a temp file, then rename over the target: a reader never sees half a file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False))
    os.replace(tmp, path)


def encode_png(pixels: Any) -> bytes:
    """Encode an image as PNG with only zlib: (H, W), (H, W, 3) or (H, W, 4).

    uint8 arrays are written as they are; float arrays are taken to be in [0, 1].
    Accepts numpy arrays, torch tensors (moved to CPU) and nested lists.
    """
    import numpy as np  # only needed for images

    if hasattr(pixels, "detach"):
        pixels = pixels.detach().cpu().numpy()
    arr = np.asarray(pixels)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr.astype(np.float32), 0, 1) * 255 + 0.5).astype(np.uint8)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim != 3 or arr.shape[2] not in (1, 3, 4):
        raise ValueError(f"expected an (H, W), (H, W, 3) or (H, W, 4) image, got shape {arr.shape}")
    h, w, c = arr.shape
    color_type = {1: 0, 3: 2, 4: 6}[c]
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))  # filter type 0 per row

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


class _SystemSampler:
    """CPU and memory of this process and of the machine, without requiring psutil."""

    def __init__(self) -> None:
        try:
            import psutil  # type: ignore

            self._ps = psutil.Process()
            self._psutil = psutil
            self._ps.cpu_percent(None)
        except ImportError:
            self._ps = None
            self._psutil = None
        self._last_proc: tuple[float, float] | None = None
        self._last_stat: tuple[int, int] | None = None

    def sample(self) -> dict[str, float]:
        """Current readings; without psutil, CPU shares need two calls (they are differences over time)."""
        out: dict[str, float] = {}
        if self._ps is not None:
            out["system/process_cpu_percent"] = self._ps.cpu_percent(None)
            out["system/process_rss_gb"] = self._ps.memory_info().rss / 2**30
            out["system/machine_cpu_percent"] = self._psutil.cpu_percent(None)
            out["system/machine_ram_used_percent"] = self._psutil.virtual_memory().percent
            return out
        # Linux fallback through /proc
        try:
            t = time.monotonic()
            cpu = time.process_time()
            if self._last_proc is not None:
                dt = t - self._last_proc[0]
                if dt > 0:
                    out["system/process_cpu_percent"] = 100.0 * (cpu - self._last_proc[1]) / dt
            self._last_proc = (t, cpu)
            with open("/proc/self/statm") as f:
                pages = int(f.read().split()[1])
            out["system/process_rss_gb"] = pages * os.sysconf("SC_PAGE_SIZE") / 2**30
            with open("/proc/stat") as f:
                fields = [int(x) for x in f.readline().split()[1:]]
            idle, total = fields[3] + fields[4], sum(fields)
            if self._last_stat is not None:
                d_total = total - self._last_stat[1]
                if d_total > 0:
                    out["system/machine_cpu_percent"] = 100.0 * (1 - (idle - self._last_stat[0]) / d_total)
            self._last_stat = (idle, total)
            mem = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    mem[k] = int(v.split()[0])
            if "MemTotal" in mem and "MemAvailable" in mem:
                out["system/machine_ram_used_percent"] = 100.0 * (1 - mem["MemAvailable"] / mem["MemTotal"])
        except (OSError, ValueError, IndexError):
            pass
        return out


SYSTEM_METRICS = {
    "system/process_cpu_percent": dict(title="Process CPU", unit="%", group="System", goal=None,
                                       description="CPU used by the training process. 100% is one full core, "
                                                   "so a run using 4 cores shows about 400%."),
    "system/process_rss_gb": dict(title="Process memory", unit="GB", group="System", goal=None,
                                  description="Resident memory of the training process (RAM actually in use)."),
    "system/machine_cpu_percent": dict(title="Machine CPU", unit="%", group="System", goal=None,
                                       description="CPU used by the whole machine, all cores together, out of 100%."),
    "system/machine_ram_used_percent": dict(title="Machine RAM in use", unit="%", group="System", goal=None,
                                            description="Share of the machine's RAM in use by every process."),
    "system/steps_per_s": dict(title="Training speed", unit="steps/s", group="System", goal="max",
                               description="Optimisation steps per second, averaged over the last few logs."),
}


# ---------------------------------------------------------------------------
# the run


class Run:
    """One training run, written to `<logdir>/<id>/`.

    Thread-safe: the system sampler runs in a background thread next to your loop.
    Use it as a context manager so that a crash marks the run as failed, with the
    traceback in the event log, instead of leaving it "running" forever.
    """

    def __init__(
        self,
        logdir: str | os.PathLike = "runs",
        name: str = "run",
        experiment: str = "",
        config: Mapping[str, Any] | None = None,
        description: str = "",
        tags: Iterable[str] = (),
        run_id: str | None = None,
        system_every_s: float | None = 10.0,
        flush_every_s: float = 2.0,
        resume: bool = False,
    ) -> None:
        """resume=True with the run_id of an earlier run appends to it (same charts, same id)."""
        created = _now()
        self.id = run_id or time.strftime("%Y%m%d-%H%M%S", time.localtime(created)) + "-" + _slug(name)
        self.dir = Path(logdir) / self.id
        previous = read_run(self.dir) if (resume and run_id) else None
        if self.dir.exists() and run_id is None:  # two runs started in the same second
            self.id += f"-{os.getpid()}"
            self.dir = Path(logdir) / self.id
        (self.dir / "media").mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._flush_every = flush_every_s
        self._last_flush = 0.0
        self._rate: tuple[float, int, float] | None = None  # (time, step, smoothed steps/s)
        self._step = 0
        self._closed = False
        self.meta: dict[str, Any] = {
            "format": FORMAT_VERSION,
            "id": self.id,
            "name": name,
            "experiment": experiment,
            "description": description,
            "tags": list(tags),
            "created": created,
            "updated": created,
            "ended": None,
            "status": "running",
            "stage": None,
            "config": _clean(dict(config or {})),
            "metrics": {},
            "stages": [],
            "models": [],
            "gates": [],
            "notes": [],
            "latest": {},
            "progress": {"step": 0, "total_steps": None, "steps_per_s": None, "eta_s": None},
            "environment": {"python": platform.python_version(), "platform": platform.system(),
                            "pid": os.getpid()},
        }
        if previous:
            for k in ("created", "metrics", "stages", "models", "gates", "notes", "latest", "tags"):
                if k in previous:
                    self.meta[k] = previous[k]
            for st in self.meta["stages"]:
                if st.get("status") == "running":
                    st["status"] = "stopped"
        self._files = {k: open(self.dir / f"{k}.jsonl", "a", buffering=1) for k in ("scalars", "events", "media")}
        for k, spec in SYSTEM_METRICS.items():
            self.meta["metrics"][k] = {"name": k, **spec, "scale": "linear", "headline": False, "chart": None}
        self._flush(force=True)
        if previous:
            self.event("Run resumed.", level="info")
        self._sampler = _SystemSampler() if system_every_s else None
        self._stop = threading.Event()
        self._thread = None
        if system_every_s:
            self._thread = threading.Thread(target=self._system_loop, args=(system_every_s,), daemon=True)
            self._thread.start()

    # -- context manager -------------------------------------------------

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.finish("done")
        elif issubclass(exc_type, KeyboardInterrupt):
            self.event("Stopped by the user (Ctrl+C).", level="warn")
            self.finish("stopped")
        else:
            self.event("".join(traceback.format_exception(exc_type, exc, tb)), level="error")
            self.finish("failed")

    # -- describing the run ---------------------------------------------

    def define_metric(
        self,
        name: str,
        title: str | None = None,
        description: str = "",
        goal: str | None = None,
        group: str = "Metrics",
        unit: str = "",
        scale: str = "linear",
        headline: bool = False,
        chart: str | None = None,
        target: float | None = None,
    ) -> None:
        """Say what a metric means, so the dashboard can explain it.

        goal: "min" (lower is better), "max" (higher is better) or None.
        scale: "linear" or "log" (the default y axis; the viewer can switch).
        headline: show it as a stat tile at the top of the run page.
        chart: metrics with the same chart key are drawn in one chart (same unit!).
        target: an optional reference line (for example a gate threshold).
        """
        if goal not in GOALS:
            raise ValueError(f"goal must be 'min', 'max' or None, not {goal!r}")
        with self._lock:
            self.meta["metrics"][name] = _clean({
                "name": name, "title": title or name, "description": description, "goal": goal,
                "group": group, "unit": unit, "scale": scale, "headline": headline, "chart": chart,
                "target": target,
            })
            self._flush(force=True)

    def add_stage(self, name: str, title: str | None = None, description: str = "",
                  total_steps: int | None = None, optional: bool = False) -> None:
        """Declare a stage up front, so the dashboard can show what is still to come."""
        with self._lock:
            if self._find_stage(name) is None:
                self.meta["stages"].append({
                    "name": name, "title": title or name, "description": description,
                    "total_steps": total_steps, "status": "pending", "started": None, "ended": None,
                    "optional": optional,
                })
            self._flush(force=True)

    def add_model(self, name: str, params: int | Any, trainable: bool | int = True, source: str = "",
                  description: str = "", role: str = "") -> None:
        """Record a module: its size, whether this run trains it, and where its weights come from.

        params can be an int or a torch.nn.Module (then both totals are counted).
        trainable can be a bool or the number of trainable parameters.
        """
        if hasattr(params, "parameters"):
            n_train = sum(p.numel() for p in params.parameters() if p.requires_grad)
            params = sum(p.numel() for p in params.parameters())
        else:
            n_train = int(params)
        trainable = n_train if trainable is True else 0 if trainable is False else int(trainable)
        with self._lock:
            self.meta["models"] = [m for m in self.meta["models"] if m["name"] != name]
            self.meta["models"].append({"name": name, "role": role, "params": int(params),
                                        "trainable_params": int(trainable), "source": source,
                                        "description": description})
            self._flush(force=True)

    def note(self, title: str, body: str) -> None:
        """A short explanation shown on the overview (what this run is, how to read it)."""
        with self._lock:
            self.meta["notes"].append({"title": title, "body": body})
            self._flush(force=True)

    def set_config(self, config: Mapping[str, Any]) -> None:
        with self._lock:
            self.meta["config"] = _clean(dict(config))
            self._flush(force=True)

    # -- stages and progress --------------------------------------------

    def _find_stage(self, name: str) -> dict | None:
        return next((s for s in self.meta["stages"] if s["name"] == name), None)

    def start_stage(self, name: str, total_steps: int | None = None, title: str | None = None,
                    description: str = "") -> None:
        """Mark a stage running (declaring it if needed); step, speed and ETA restart from zero."""
        with self._lock:
            st = self._find_stage(name)
            if st is None:
                self.add_stage(name, title=title, description=description, total_steps=total_steps)
                st = self._find_stage(name)
            if total_steps is not None:
                st["total_steps"] = total_steps
            if description:
                st["description"] = description
            st["status"], st["started"] = "running", _now()
            self.meta["stage"] = name
            self.meta["progress"] = {"step": 0, "total_steps": st["total_steps"], "steps_per_s": None, "eta_s": None}
            self._rate = None
            self._step = 0
        self.event(f"Stage '{st['title']}' started.", level="info")

    def end_stage(self, name: str | None = None, status: str = "done") -> None:
        """Close a stage (default: the current one) as done, or with another status such as "failed"."""
        with self._lock:
            name = name or self.meta["stage"]
            st = self._find_stage(name) if name else None
            if st is None:
                return
            st["status"], st["ended"] = status, _now()
            if self.meta["stage"] == name:
                self.meta["progress"]["eta_s"] = 0 if status == "done" else None
        self.event(f"Stage '{st['title']}' {status}.", level="info" if status == "done" else "warn")

    def _update_rate(self, step: int) -> None:
        """Smoothed steps/s (moving average, updated at most once a second) and the ETA it implies."""
        t = _now()
        if self._rate is None:
            self._rate = (t, step, None)  # type: ignore[assignment]
            return
        t0, s0, r = self._rate
        if step <= s0 or t - t0 < 1.0:
            return
        inst = (step - s0) / (t - t0)
        r = inst if r is None else 0.7 * r + 0.3 * inst
        self._rate = (t, step, r)
        prog = self.meta["progress"]
        prog["steps_per_s"] = r
        total = prog.get("total_steps")
        prog["eta_s"] = (total - step) / r if total and r and r > 0 else None

    # -- logging ---------------------------------------------------------

    def log(self, values: Mapping[str, Any], step: int | None = None) -> None:
        """Log scalar values at a step (defaults to the last step seen)."""
        with self._lock:
            if step is None:
                step = self._step
            step = int(step)
            self._step = max(self._step, step)
            clean = {k: _clean(v) for k, v in values.items()}
            bad = [k for k, v in clean.items() if v is None and values[k] is not None]
            rec = {"t": _now(), "step": step, "stage": self.meta["stage"], "values": clean}
            self._files["scalars"].write(json.dumps(rec, allow_nan=False) + "\n")
            for k, v in clean.items():
                if v is not None:
                    self.meta["latest"][k] = {"value": v, "step": step, "stage": self.meta["stage"]}
            self.meta["progress"]["step"] = self._step
            self._update_rate(self._step)
            self._flush()
        if bad:
            self.event(f"Non-finite value (NaN or inf) for {', '.join(bad)} at step {step}.", level="error")

    def log_image(self, tag: str, image: Any, step: int | None = None, caption: str = "") -> str:
        """Save an image (H, W[, C], uint8 or float in [0, 1]) and index it under a tag."""
        data = encode_png(image)
        with self._lock:
            step = self._step if step is None else int(step)
            fname = f"{_slug(tag)}_{self.meta['stage'] or 'run'}_{step:08d}.png"
            (self.dir / "media" / fname).write_bytes(data)
            rec = {"t": _now(), "step": step, "stage": self.meta["stage"], "tag": tag,
                   "path": f"media/{fname}", "caption": caption}
            self._files["media"].write(json.dumps(rec) + "\n")
            self._flush()
        return fname

    def event(self, msg: str, level: str = "info") -> None:
        """A line in the run's log: info, warn or error."""
        with self._lock:
            rec = {"t": _now(), "level": level, "msg": str(msg), "stage": self.meta["stage"]}
            self._files["events"].write(json.dumps(rec) + "\n")
            self._flush()

    def set_gate(self, name: str, status: str, value: Any = None, threshold: str = "",
                 description: str = "", stage: str | None = None) -> None:
        """A pass/fail check the experiment defines (for example "PSNR gap below 2 dB")."""
        if status not in GATE_STATUS:
            raise ValueError(f"gate status must be one of {sorted(GATE_STATUS)}")
        with self._lock:
            gate = {"name": name, "status": status, "value": _clean(value), "threshold": threshold,
                    "description": description, "stage": stage or self.meta["stage"], "updated": _now()}
            gates = self.meta["gates"]
            for i, g in enumerate(gates):
                if g["name"] == name:
                    gates[i] = gate
                    break
            else:
                gates.append(gate)
            self._flush(force=True)

    # -- lifecycle -------------------------------------------------------

    def _system_loop(self, every: float) -> None:
        while not self._stop.wait(every):
            vals = self._sampler.sample() if self._sampler else {}
            with self._lock:
                if self._closed:
                    return
                r = self.meta["progress"].get("steps_per_s")
                if r is not None:
                    vals["system/steps_per_s"] = r
                if vals:
                    rec = {"t": _now(), "step": self._step, "stage": self.meta["stage"],
                           "values": _clean(vals)}
                    self._files["scalars"].write(json.dumps(rec, allow_nan=False) + "\n")
                self._flush()

    def _flush(self, force: bool = False) -> None:
        t = _now()
        if not force and t - self._last_flush < self._flush_every:
            return
        self.meta["updated"] = t
        _atomic_write_json(self.dir / "run.json", self.meta)
        self._last_flush = t

    def flush(self) -> None:
        with self._lock:
            for f in self._files.values():
                f.flush()
            self._flush(force=True)

    def finish(self, status: str = "done") -> None:
        """Set the final status, log it and close the files. Calling it again does nothing."""
        if self._closed:
            return
        self._stop.set()
        with self._lock:
            st = self._find_stage(self.meta["stage"]) if self.meta["stage"] else None
            if st is not None and st["status"] == "running":
                st["status"], st["ended"] = status, _now()
            self.meta["status"] = status
            self.meta["ended"] = _now()
            self.meta["progress"]["eta_s"] = None
            self.event(f"Run {status}.", level="info" if status == "done" else "warn")
            self._flush(force=True)
            for f in self._files.values():
                f.close()
            self._closed = True


# ---------------------------------------------------------------------------
# the reading side (used by the server, handy in notebooks too)


def read_run(run_dir: str | os.PathLike) -> dict | None:
    """The run.json of a run folder, or None if it is missing or unreadable."""
    p = Path(run_dir) / "run.json"
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def list_runs(logdir: str | os.PathLike) -> list[dict]:
    """Every run under logdir (searched up to two folders deep), newest first."""
    root = Path(logdir)
    if not root.exists():
        return []
    found = []
    for p in list(root.glob("*/run.json")) + list(root.glob("*/*/run.json")):
        meta = read_run(p.parent)
        if meta is not None:
            meta["_dir"] = str(p.parent)
            found.append(meta)
    found.sort(key=lambda m: m.get("created", 0), reverse=True)
    return found


def read_jsonl(path: str | os.PathLike, offset: int = 0, max_bytes: int = 8 << 20) -> tuple[list[dict], int]:
    """Complete lines from a byte offset; returns (records, next offset).

    A line still being written (no trailing newline yet) is left for the next call.
    """
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        return [], offset
    if offset > size:  # the file was replaced: start over
        offset = 0
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read(max_bytes)
    end = data.rfind(b"\n")
    if end < 0:
        return [], offset
    out = []
    for line in data[: end + 1].splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out, offset + end + 1
