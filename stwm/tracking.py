"""MLflow tracking for the training stages: every call a stage makes on its trainboard run is mirrored to MLflow.

Why a mirror and not a replacement: trainboard (../training-dashboard) explains a run while it trains (what each
metric means, the pass gates, the stages still to come); MLflow keeps the runs of every machine in one searchable
store, compares them side by side and keeps their files (pictures, checkpoints) next to their numbers. The stages
keep writing to one object with trainboard's interface; `MlflowRun` hands each call to the trainboard run unchanged
and writes its MLflow counterpart:

    trainboard call                MLflow
    the run's config               params "section.key", and "environment.*" (torch, threads, device, python)
    log(values, step)              metrics with the same names and steps ("semantic/loss_g", "val/rec_ratio", ...)
    log_image(tag, image, step)    an image under the key `tag`, with a step slider
    set_gate(name, status, ...)    tags "gate.<name>" = pass | fail | pending, "gate.<name>.value", ".threshold"
    add_model(name, module)        params "model.<name>.params" and "model.<name>.trainable"
    note, define_metric            the run's description (Markdown): the notes, then a table of every metric
    event(msg)                     a line of the artifact events.log, written when the stage ends
    start_stage(name)              tag "stage"
    the end of `with run:`         status FINISHED, KILLED (Ctrl+C) or FAILED (an exception); the stage's checkpoints
                                   as artifacts (settings.checkpoints)

A resumed stage (train.py --resume) continues the same MLflow run: the run is found by the trainboard run id it
carries in the tag "trainboard.run_id", which the checkpoint keeps. MLflow params cannot change once logged, so a
config key changed on resume keeps its first value there; the change is written to the event log.

Settings live in configs/mlflow.yaml (`MlflowSettings`). MLflow is imported only when a run is mirrored, after its
telemetry switch is set, so training without it costs nothing (importing it takes about 1.2 s and 180 MB).

Failures: anything that goes wrong while the MLflow run is being opened (an unreachable server, a bad URI) raises at
once, before hours of training. A failure later (the server goes down at step 30,000) does not stop training: it is
written to trainboard's event log and to stderr, the MLflow run is closed as FAILED if the store still answers, and
the stage goes on with trainboard alone.
"""

from __future__ import annotations

import math
import numbers
import os
import re
import sys
import time
import traceback
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from stwm_utils import training as _shared

# The shared begin_stage, kept before mirror_shared_stages can swap the module's attribute for ours.
_shared_begin_stage = _shared.begin_stage

CHECKPOINTS = ("none", "inference", "all")
TAG_RUN_ID = "trainboard.run_id"


@dataclass
class MlflowSettings:
    """What configs/mlflow.yaml can set. Every key is optional; the defaults are below."""

    enabled: bool = True                  # false = trainboard alone, as before
    tracking_uri: str = "sqlite:///mlflow.db"   # where runs go: a database file, or http://host:5000 for a server.
                                                # MLFLOW_TRACKING_URI, when set, wins
    experiment: str = "semantic-style-transfer-world-model"   # MLFLOW_EXPERIMENT_NAME, when set, wins
    artifact_location: str = ""           # where a NEW experiment keeps its files; "" = the store's default:
                                          # ./mlruns in the folder train.py runs from (with a database file), the
                                          # server's own artifact store (with a server)
    run_name: str = ""                    # "" = the trainboard run id, e.g. 20261217-210512-semantic
    tags: dict[str, str] = field(default_factory=dict)  # added to every run, e.g. {machine: desktop}
    images: bool = True                   # the stages' preview pictures
    checkpoints: str = "inference"        # at the end of a stage: none, inference (<ckpt_dir>/<stage>.pt) or all
                                          # (also <ckpt_dir>/<stage>/<run id>/last.pt, to resume elsewhere)
    async_logging: bool = False           # queue metrics and send them from a background thread
    system_metrics: bool = False          # MLflow's own CPU, RAM and disk charts (needs psutil installed)
    telemetry: bool = False               # MLflow 3 sends anonymous usage data to its developers unless this is false


def load_mlflow_settings(path: str | Path) -> MlflowSettings:
    """Defaults, then the YAML file at `path`, then the environment: MLFLOW_TRACKING_URI and MLFLOW_EXPERIMENT_NAME,
    when set, win over the file (the same rule as .env: what the shell says wins). Unknown keys and wrong types raise
    a ValueError that names them."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected key: value pairs at the top level")
    known = {f.name: f for f in fields(MlflowSettings)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ValueError(f"{path}: unknown key(s) {unknown}; known keys: {sorted(known)}")
    defaults = MlflowSettings()
    for k, v in data.items():
        want = type(getattr(defaults, k))
        if want is bool and not isinstance(v, bool):
            raise ValueError(f"{path}: {k} must be true or false, not {v!r}")
        if want is dict:
            if v is None:
                v = {}
            if not isinstance(v, dict):
                raise ValueError(f"{path}: {k} must be a mapping of names to values, not {v!r}")
            data[k] = {str(a): str(b) for a, b in v.items()}
        elif want is str:
            data[k] = "" if v is None else str(v)
    s = MlflowSettings(**data)
    if s.checkpoints not in CHECKPOINTS:
        raise ValueError(f"{path}: checkpoints must be one of {list(CHECKPOINTS)}, not {s.checkpoints!r}")
    s.tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") or s.tracking_uri
    s.experiment = os.environ.get("MLFLOW_EXPERIMENT_NAME") or s.experiment
    return s


# ---------------------------------------------------------------------------------------------- opening a stage


def begin_stage(cfg, stage: str, description: str, resume: str | None, mlflow: MlflowSettings | None = None):
    """stwm_utils.training.begin_stage (seeds, threads, device, the checkpoint to resume from, the trainboard run),
    with the run mirrored to MLflow when `mlflow` is given and enabled. Returns (device, checkpoint or None, run)."""
    device, ck, run = _shared_begin_stage(cfg, stage, description, resume)
    if mlflow is None or not mlflow.enabled:
        return device, ck, run
    return device, ck, MlflowRun(run, mlflow, stage, description, Path(cfg.run.ckpt_dir),
                                 tags={"encoder": cfg.encoder.kind})


@contextmanager
def mirror_shared_stages(settings: MlflowSettings | None) -> Iterator[None]:
    """Inside the block, the stages that live in ../utils (stwm_utils.training, e.g. the decoder stage) are mirrored
    to MLflow too. They open their run through stwm_utils.training.begin_stage, a module this repository does not
    hold, so the block swaps that function for `begin_stage` above and puts the original back on exit. Does nothing
    when settings is None or disabled."""
    if settings is None or not settings.enabled:
        yield
        return
    _shared.begin_stage = lambda cfg, stage, description, resume: begin_stage(cfg, stage, description, resume,
                                                                              settings)
    try:
        yield
    finally:
        _shared.begin_stage = _shared_begin_stage


def _import_mlflow(settings: MlflowSettings):
    """Import MLflow with its telemetry switch set first: the telemetry client starts when the package is imported."""
    if not settings.telemetry:
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow

    return mlflow


# ---------------------------------------------------------------------------------------------- the mirror


def _slug(name: str) -> str:
    """A gate or model name as a tag or param key: "Keeps the shape" -> "keeps_the_shape"."""
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


def flatten(tree: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Nested config dict -> {"section.key": "value"}; lists and other leaves as their str()."""
    out: dict[str, str] = {}
    for k, v in tree.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping):
            out.update(flatten(v, key + "."))
        else:
            out[key] = str(v)
    return out


class MlflowRun:
    """A trainboard run whose every call is also written to one MLflow run (module docstring: what goes where).

    Anything this class does not define (id, dir, meta, flush, ...) is the trainboard run's own attribute. Use it as
    trainboard's: `with run:` marks the end of the stage."""

    def __init__(self, run, settings: MlflowSettings, stage: str, description: str, ckpt_dir: Path,
                 tags: Mapping[str, str] | None = None):
        self._run, self._s, self._stage, self._ckpt_dir = run, settings, stage, ckpt_dir
        self._sync = not settings.async_logging
        self._description = description
        self._notes: list[tuple[str, str]] = []
        self._metrics: dict[str, dict[str, Any]] = {}
        self._events: list[str] = []
        self._params: dict[str, str] = {}
        self._dirty = True          # the description needs writing
        self._broken = False        # set after a failure: from then on trainboard alone
        self._opening = True        # failures raise until the run is open
        try:
            self._mlflow = _import_mlflow(settings)
            self.run_id = self._open(dict(tags or {}))
        except BaseException as e:  # the trainboard run is open already: close it as failed, then raise
            run.__exit__(type(e), e, e.__traceback__)
            raise
        self._opening = False

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):  # only trainboard's public attributes; also no recursion before _run is set
            raise AttributeError(name)
        return getattr(self._run, name)

    def _open(self, tags: dict[str, str]) -> str:
        """Start the MLflow run, or continue the one that mirrors the same trainboard run. Returns its id."""
        mlflow, s, run = self._mlflow, self._s, self._run
        mlflow.set_tracking_uri(s.tracking_uri)
        exp = mlflow.get_experiment_by_name(s.experiment)
        exp_id = exp.experiment_id if exp else mlflow.create_experiment(s.experiment, s.artifact_location or None)
        previous = mlflow.search_runs([exp_id], filter_string=f"tags.`{TAG_RUN_ID}` = '{run.id}'",
                                      output_format="list", max_results=1)
        tags = {"stage": self._stage, TAG_RUN_ID: run.id, "trainboard.logdir": str(Path(run.dir).parent),
                **s.tags, **tags}
        if previous:
            self._params = dict(previous[0].data.params)
            active = mlflow.start_run(run_id=previous[0].info.run_id, tags=tags,
                                      log_system_metrics=s.system_metrics)
            self._event(f"MLflow: continuing run {active.info.run_id} ({s.tracking_uri}).")
        else:
            active = mlflow.start_run(experiment_id=exp_id, run_name=s.run_name or run.id, tags=tags,
                                      log_system_metrics=s.system_metrics)
            self._event(f"MLflow: run {active.info.run_id} in experiment '{s.experiment}' ({s.tracking_uri}).")
        self._log_params(flatten(run.meta.get("config", {})), run_id=active.info.run_id)
        return active.info.run_id

    # ---- the guard every MLflow write goes through

    def _mirror(self, write, *args, **kwargs) -> None:
        """Call write(*args, **kwargs) on MLflow, unless an earlier write failed. A failure is reported (trainboard's
        event log, stderr) and ends the mirroring; training goes on."""
        if self._broken:
            return
        try:
            write(*args, **kwargs)
        except Exception as e:
            if self._opening:
                raise
            self._broken = True
            msg = (f"MLflow stopped mirroring this run ({type(e).__name__}: {e}); trainboard keeps logging. "
                   f"{traceback.format_exc(limit=3)}")
            print(msg, file=sys.stderr)
            self._run.event(msg, level="error")
            try:
                self._mlflow.end_run("FAILED")
            except Exception as e2:
                print(f"MLflow: could not mark run {self.run_id} as failed: {e2}", file=sys.stderr)

    def _event(self, msg: str, level: str = "info") -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        stage = self._run.meta.get("stage") or "-"
        self._events.append(f"{stamp} [{level}] ({stage}) {msg}")

    def _log_params(self, params: Mapping[str, str], run_id: str | None = None) -> None:
        """Log the params not logged yet; a changed value keeps its first one (MLflow params are immutable)."""
        new = {}
        for k, v in params.items():
            old = self._params.get(k)
            if old is None:
                new[k] = v
            elif old != v:
                self._event(f"MLflow: param {k} is now {v!r} but stays {old!r} in MLflow (params cannot change).",
                            level="warn")
        if new:
            self._mirror(self._mlflow.log_params, new, synchronous=self._sync, run_id=run_id or self.run_id)
            self._params.update(new)

    def _write_description(self) -> None:
        """The run's description (Markdown, shown on its overview page): the stage, its notes, its metrics."""
        if not self._dirty:
            return
        parts = [f"**{self._description}**", f"trainboard run `{self._run.id}`"]
        for title, body in self._notes:
            parts.append(f"### {title}\n\n{body}")
        if self._metrics:
            rows = ["| Metric | Name | Goal | What it means |", "|---|---|---|---|"]
            for key, m in self._metrics.items():
                desc = m["description"].replace("|", "\\|").replace("\n", " ")
                rows.append(f"| `{key}` | {m['title']} | {m['goal'] or ''} | {desc} |")
            parts.append("### Metrics\n\n" + "\n".join(rows))
        self._mirror(self._mlflow.set_tag, "mlflow.note.content", "\n\n".join(parts))
        self._dirty = False

    # ---- trainboard's interface

    def __enter__(self) -> MlflowRun:
        self._run.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Close the trainboard run, then the MLflow run with the matching status, its events and checkpoints."""
        self._run.__exit__(exc_type, exc, tb)
        if exc_type is None:
            status = "FINISHED"
        elif issubclass(exc_type, KeyboardInterrupt):
            status = "KILLED"
        else:
            status = "FAILED"
            self._event("".join(traceback.format_exception(exc_type, exc, tb)), level="error")
        if self._broken:
            return
        try:
            self._write_description()
            self._log_checkpoints(status)
            self._mirror(self._mlflow.log_text, "\n".join(self._events) + "\n", "events.log")
            if self._s.async_logging:
                self._mirror(self._mlflow.flush_async_logging)
        finally:
            if not self._broken:
                self._mirror(self._mlflow.end_run, status)

    def _log_checkpoints(self, status: str) -> None:
        """settings.checkpoints: the inference checkpoint of a finished stage, and with "all" the resume checkpoint
        whatever the status. Paths follow the stages' convention: <ckpt_dir>/<stage>.pt and
        <ckpt_dir>/<stage>/<run id>/last.pt."""
        if self._s.checkpoints == "none":
            return
        files = [self._ckpt_dir / f"{self._stage}.pt"] if status == "FINISHED" else []
        if self._s.checkpoints == "all":
            files.append(self._ckpt_dir / self._stage / self._run.id / "last.pt")
        for f in files:
            if f.exists():
                self._mirror(self._mlflow.log_artifact, str(f), "checkpoints")

    def define_metric(self, name: str, title: str | None = None, description: str = "", goal: str | None = None,
                      **kwargs: Any) -> None:
        self._run.define_metric(name, title, description, goal, **kwargs)
        self._metrics[name] = {"title": title or name, "description": description, "goal": goal}
        self._dirty = True

    def note(self, title: str, body: str) -> None:
        self._run.note(title, body)
        self._notes.append((title, body))
        self._dirty = True

    def set_config(self, config: Mapping[str, Any]) -> None:
        self._run.set_config(config)
        self._log_params(flatten(self._run.meta.get("config", {})))

    def add_model(self, name: str, params: int | Any, trainable: bool | int = True, **kwargs: Any) -> None:
        self._run.add_model(name, params, trainable, **kwargs)
        m = next(m for m in self._run.meta["models"] if m["name"] == name)
        key = f"model.{_slug(name)}"
        self._log_params({f"{key}.params": str(m["params"]), f"{key}.trainable": str(m["trainable_params"])})

    def start_stage(self, name: str, *args: Any, **kwargs: Any) -> None:
        self._run.start_stage(name, *args, **kwargs)
        self._event(f"Stage '{name}' started.")
        self._mirror(self._mlflow.set_tag, "stage", name, synchronous=self._sync)
        self._write_description()

    def end_stage(self, name: str | None = None, status: str = "done") -> None:
        self._run.end_stage(name, status)
        self._event(f"Stage '{name or self._run.meta.get('stage')}' {status}.")

    def event(self, msg: str, level: str = "info") -> None:
        self._run.event(msg, level)
        self._event(msg, level)

    def log(self, values: Mapping[str, Any], step: int | None = None) -> None:
        self._run.log(values, step)
        step = self._run.meta["progress"]["step"] if step is None else int(step)
        # trainboard reports non-finite values in its event log; MLflow gets the finite numbers only
        metrics = {k: float(v) for k, v in values.items()
                   if isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v)}
        if metrics:
            self._mirror(self._mlflow.log_metrics, metrics, step=step, synchronous=self._sync, run_id=self.run_id)

    def log_image(self, tag: str, image: Any, step: int | None = None, caption: str = "") -> str:
        fname = self._run.log_image(tag, image, step, caption)
        if self._s.images:
            step = self._run.meta["progress"]["step"] if step is None else int(step)
            self._mirror(self._mlflow.log_image, image, key=tag, step=step, synchronous=self._sync)
        return fname

    def set_gate(self, name: str, status: str, value: Any = None, threshold: str = "", **kwargs: Any) -> None:
        self._run.set_gate(name, status, value, threshold, **kwargs)
        key = f"gate.{_slug(name)}"
        tags = {key: status, f"{key}.threshold": threshold}
        if value is not None:
            tags[f"{key}.value"] = str(value)
        self._mirror(self._mlflow.set_tags, tags, synchronous=self._sync)
