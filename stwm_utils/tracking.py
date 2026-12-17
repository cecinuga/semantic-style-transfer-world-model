"""Experiment tracking for the training stages, in MLflow: the MLflow UI is the training dashboard.

Every stage describes itself to one `TrainingRun` while it trains, and the run writes it to MLflow:

    the stage does                    MLflow gets
    opens the run with its config     params "section.key", and "environment.*" (torch, threads, device, python)
    log(values, step)                 metrics with the same names and steps ("semantic/loss_g", "val/rec_ratio", ...);
                                      the UI groups their charts by the part before "/"
    log_image(tag, image, step)       an image under the key `tag`, with a step slider
    set_gate(name, status, ...)       tags "gate.<name>" = pass | fail | pending, "gate.<name>.value", ".threshold"
    add_model(name, module)           params "model.<name>.params" and "model.<name>.trainable"
    note, add_stage, add_model,       the run's description (Markdown, on its Overview page): what the stage does,
      set_gate, define_metric           its parts, the models, the gates and what every metric means
    start_stage(name)                 tag "stage"; while it trains, tag "progress" (step, speed, time left)
    event(msg)                        a line on the console, and in the artifact events.log at the end
    the end of `with run:`            status FINISHED, KILLED (Ctrl+C) or FAILED (an exception); the stage's
                                      checkpoints as artifacts (settings.checkpoints)

MLflow also records the machine's CPU, memory and disk every 10 s (settings.system_metrics, MLflow's System metrics
tab).

Every run has an id: the time it started and its name, e.g. 20261217-210512-semantic. It names the run in MLflow
(unless settings.run_name does), the stage's checkpoint folder (<ckpt_dir>/<stage>/<id>/), and it is kept in the
checkpoints. A stage resumed from its last.pt (train.py --resume) continues the same MLflow run, found by the tag
"stwm.run_id". MLflow params cannot change once logged, so a config key changed on resume keeps its first value
there; the change is written to the event log.

Settings live in configs/mlflow.yaml (`MlflowSettings`). With MLflow off (enabled: false, train.py --no-mlflow) the
run prints its events and records nothing; MLflow is not even imported (importing it takes about 1.2 s and 180 MB).

Failures: anything that goes wrong while the MLflow run is being opened (an unreachable server, a bad URI) raises at
once, before hours of training. A failure later (the server goes down at step 30,000) does not stop training: it is
printed, the MLflow run is closed as FAILED if the store still answers, and the stage goes on untracked, still
writing its checkpoints.
"""

from __future__ import annotations

import math
import numbers
import os
import re
import sys
import time
import traceback
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

CHECKPOINTS = ("none", "inference", "all")
TAG_RUN_ID = "stwm.run_id"
GATE_STATUS = ("pending", "pass", "fail")
MAX_DESCRIPTION = 8000  # MLflow cuts longer tag values (the description is one)
PROGRESS_EVERY_S = 30.0


@dataclass
class MlflowSettings:
    """What configs/mlflow.yaml can set. Every key is optional; the defaults are below."""

    enabled: bool = True                  # false = no tracking: the stage prints its events and nothing else
    tracking_uri: str = "sqlite:///mlflow.db"   # where runs go: a database file, or http://host:5000 for a server.
                                                # MLFLOW_TRACKING_URI, when set, wins
    experiment: str = "semantic-style-transfer-world-model"   # MLFLOW_EXPERIMENT_NAME, when set, wins
    artifact_location: str = ""           # where a NEW experiment keeps its files; "" = the store's default:
                                          # ./mlruns in the folder train.py runs from (with a database file), the
                                          # server's own artifact store (with a server)
    run_name: str = ""                    # "" = the run id, e.g. 20261217-210512-semantic
    tags: dict[str, str] = field(default_factory=dict)  # added to every run, e.g. {machine: desktop}
    images: bool = True                   # the stages' preview pictures
    checkpoints: str = "inference"        # at the end of a stage: none, inference (<ckpt_dir>/<stage>.pt) or all
                                          # (also <ckpt_dir>/<stage>/<run id>/last.pt, to resume elsewhere)
    async_logging: bool = False           # queue metrics and send them from a background thread
    system_metrics: bool = True           # CPU, memory and disk every 10 s, in the run's System metrics tab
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


def _import_mlflow(settings: MlflowSettings):
    """Import MLflow with its telemetry switch set first: the telemetry client starts when the package is imported."""
    if not settings.telemetry:
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # a note for coding assistants, printed at import
    import mlflow

    return mlflow


# ---------------------------------------------------------------------------------------------- the run


def _slug(name: str) -> str:
    """A gate or model name as a tag or param key: "Keeps the shape" -> "keeps_the_shape"."""
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


def run_id(name: str, when: float | None = None) -> str:
    """A new run's id: the local start time and the name, e.g. "20261217-210512-semantic"."""
    tail = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-").lower() or "run"
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(when)) + "-" + tail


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


def _cell(text: Any) -> str:
    """Text for one cell of a Markdown table."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def reflow(text: str) -> str:
    """Join the lines of each paragraph of wrapped source text, so Markdown (which keeps single line breaks in
    MLflow's UI) shows flowing paragraphs. Lists, tables and indented blocks keep their lines."""
    keep = re.compile(r"\s*([-*|>]|\d+[.)])\s|\s{4}")
    paras = text.strip().split("\n\n")
    return "\n\n".join(p if any(keep.match(line) for line in p.splitlines()) else " ".join(p.split()) for p in paras)


def _duration(s: float) -> str:
    return f"{s / 3600:.1f} h" if s >= 5400 else f"{s / 60:.0f} min" if s >= 90 else f"{s:.0f} s"


class TrainingRun:
    """One training stage's run in MLflow (module docstring: what goes where); with `settings` None or disabled, the
    events on the console and nothing else. Use it as a context manager: the end of `with run:` closes the run with
    the matching status.

    name: the second half of the id; stage: the stage's name, which is also its checkpoint folder under ckpt_dir;
    config: the nested config, logged as params; tags: added to the MLflow run; resume_id: the id of the run to
    continue (from a checkpoint)."""

    def __init__(self, name: str, stage: str, description: str, config: Mapping[str, Any], ckpt_dir: str | Path,
                 settings: MlflowSettings | None = None, tags: Mapping[str, str] | None = None,
                 resume_id: str | None = None):
        self.id = resume_id or run_id(name)
        self.stage, self._description, self._ckpt_dir = stage, description, Path(ckpt_dir)
        if resume_id is None and (self._ckpt_dir / stage / self.id).exists():  # two runs started in the same second
            self.id += f"-{os.getpid()}"
        self._s = settings if settings is not None and settings.enabled else None
        self._config = flatten(config)
        self._notes: list[tuple[str, str]] = []
        self._parts: dict[str, dict[str, Any]] = {}
        self._models: dict[str, dict[str, Any]] = {}
        self._gates: dict[str, dict[str, Any]] = {}
        self._metrics: dict[str, dict[str, Any]] = {}
        self._pictures: dict[str, str] = {}
        self._events: list[str] = []
        self._params: dict[str, str] = {}
        self._part: str | None = None           # the part of the stage running now (start_stage)
        self._step = 0
        self._total: int | None = None
        self._rate: tuple[float, int, float | None] | None = None   # (time, step, smoothed steps/s)
        self._last_progress = 0.0
        self._ml = None                         # the mlflow module while tracking works; None when off or broken
        self._sync = self._s is None or not self._s.async_logging
        self.mlflow_run_id: str | None = None
        if self._s is not None:
            mlflow = _import_mlflow(self._s)
            self.mlflow_run_id = self._open(mlflow, dict(tags or {}), resumed=resume_id is not None)
            self._ml = mlflow
        if resume_id is not None:
            self.event("Run resumed.")

    def _open(self, mlflow, tags: dict[str, str], resumed: bool) -> str:
        """Start the MLflow run, or continue the one with the same id. Returns MLflow's run id. Raises on failure,
        with the MLflow run (if it started) closed as FAILED."""
        s = self._s
        mlflow.set_tracking_uri(s.tracking_uri)
        exp = mlflow.get_experiment_by_name(s.experiment)
        exp_id = exp.experiment_id if exp else mlflow.create_experiment(s.experiment, s.artifact_location or None)
        previous = mlflow.search_runs([exp_id], filter_string=f"tags.`{TAG_RUN_ID}` = '{self.id}'",
                                      output_format="list", max_results=1) if resumed else []
        tags = {"stage": self.stage, TAG_RUN_ID: self.id, **s.tags, **tags}
        if previous:
            self._params = dict(previous[0].data.params)
            active = mlflow.start_run(run_id=previous[0].info.run_id, tags=tags, log_system_metrics=s.system_metrics)
            self.event(f"MLflow: continuing run {active.info.run_id} ({s.tracking_uri}).")
        else:
            active = mlflow.start_run(experiment_id=exp_id, run_name=s.run_name or self.id, tags=tags,
                                      log_system_metrics=s.system_metrics)
            self.event(f"MLflow: run {active.info.run_id} in experiment '{s.experiment}' ({s.tracking_uri}).")
        try:
            new = self._new_params(self._config)
            if new:
                mlflow.log_params(new, synchronous=self._sync, run_id=active.info.run_id)
        except BaseException:
            mlflow.end_run("FAILED")
            raise
        return active.info.run_id

    # ---- the guard every MLflow write goes through

    def _write(self, method: str, *args: Any, **kwargs: Any) -> None:
        """mlflow.<method>(*args, **kwargs), unless tracking is off or broke earlier. A failure is printed and ends
        the tracking; training goes on."""
        ml = self._ml
        if ml is None:
            return
        try:
            getattr(ml, method)(*args, **kwargs)
        except Exception as e:
            self._ml = None
            self.event(f"MLflow stopped tracking this run ({type(e).__name__}: {e}); training goes on without it.\n"
                       f"{traceback.format_exc(limit=3)}", level="error")
            try:
                ml.end_run("FAILED")
            except Exception as e2:
                print(f"MLflow: could not mark run {self.mlflow_run_id} as failed: {e2}", file=sys.stderr)

    def _new_params(self, params: Mapping[str, str]) -> dict[str, str]:
        """The params not logged yet; a changed value keeps its first one (MLflow params are immutable)."""
        new = {}
        for k, v in params.items():
            old = self._params.get(k)
            if old is None:
                new[k] = v
            elif old != v:
                self.event(f"MLflow: param {k} is now {v!r} but stays {old!r} in MLflow (params cannot change).",
                           level="warn")
        self._params.update(new)
        return new

    def _description_md(self) -> str:
        """The run's description: what the stage is, its parts, notes, models, gates, pictures and metrics."""
        out = [f"**{self._description}**", f"Run `{self.id}`."]
        if self._parts:
            rows = ["| Part | What it does | Steps | Status |", "|---|---|---|---|"]
            rows += [f"| {_cell(p['title'])} | {_cell(p['description'])} | {p['total_steps'] or ''} | {p['status']} |"
                     for p in self._parts.values()]
            out.append("### Parts\n\n" + "\n".join(rows))
        out += [f"### {title}\n\n{reflow(body)}" for title, body in self._notes]
        if self._gates:
            rows = ["| Gate | Status | Value | Threshold | What it checks |", "|---|---|---|---|---|"]
            rows += [f"| {_cell(n)} | **{g['status']}** | {'' if g['value'] is None else g['value']} | "
                     f"{_cell(g['threshold'])} | {_cell(g['description'])} |" for n, g in self._gates.items()]
            out.append("### Gates\n\n" + "\n".join(rows))
        if self._models:
            rows = ["| Model | Role | Parameters | Trained here | Weights from | What it is |",
                    "|---|---|---:|---:|---|---|"]
            rows += [f"| {_cell(n)} | {_cell(m['role'])} | {m['params']:,} | {m['trainable']:,} | {_cell(m['source'])} "
                     f"| {_cell(m['description'])} |" for n, m in self._models.items()]
            out.append("### Models\n\n" + "\n".join(rows))
        if self._pictures:
            out.append("### Pictures\n\n" + "\n".join(f"* **{_cell(t)}**: {c}" for t, c in self._pictures.items()))
        if self._metrics:
            rows = ["| Metric | Name | Goal | What it means |", "|---|---|---|---|"]
            for key, m in sorted(self._metrics.items(), key=lambda kv: kv[1]["group"]):
                goal = {"min": "lower", "max": "higher"}.get(m["goal"], "")
                unit = f" ({m['unit']})" if m["unit"] else ""
                rows.append(f"| `{key}` | {_cell(m['title'])}{_cell(unit)} | {goal} | {_cell(m['description'])} |")
            out.append("### Metrics\n\n" + "\n".join(rows))
        return "\n\n".join(out)

    def _write_description(self) -> None:
        """The description as the MLflow run's note; past MLflow's limit, the metrics table is left to run.md."""
        if self._ml is None:
            return
        text = self._description_md()
        if len(text) > MAX_DESCRIPTION:
            cut = text.rfind("### Metrics")
            text = text[:cut] + "### Metrics\n\nWhat every metric means is in the artifact run.md."
            self._write("log_text", self._description_md(), "run.md")
        self._write("set_tag", "mlflow.note.content", text[:MAX_DESCRIPTION], synchronous=self._sync)

    def _progress(self, step: int) -> None:
        """Steps per second (smoothed, measured at most once a second) and, every PROGRESS_EVERY_S, the tag
        "progress" with the step, the speed and the time left."""
        now = time.time()
        if self._rate is None:
            self._rate = (now, step, None)
            return
        t0, s0, r = self._rate
        if step <= s0 or now - t0 < 1.0:
            return
        inst = (step - s0) / (now - t0)
        r = inst if r is None else 0.7 * r + 0.3 * inst
        self._rate = (now, step, r)
        if now - self._last_progress < PROGRESS_EVERY_S:
            return
        self._last_progress = now
        text = f"{self._part or self.stage}: step {step:,}"
        if self._total:
            text += f" of {self._total:,} ({100 * step / self._total:.0f}%)"
        text += f", {r:.2f} steps/s" if r < 10 else f", {r:.0f} steps/s"
        if self._total and r > 0:
            text += f", about {_duration((self._total - step) / r)} left"
        self._write("set_tag", "progress", text, synchronous=self._sync)

    # ---- what a stage calls

    def __enter__(self) -> TrainingRun:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Close the run: its status, the description, the events and the checkpoints."""
        if exc_type is None:
            status, word = "FINISHED", "finished"
        elif issubclass(exc_type, KeyboardInterrupt):
            status, word = "KILLED", "stopped (Ctrl+C)"
        else:
            status, word = "FAILED", "failed"
            self.event("".join(traceback.format_exception(exc_type, exc, tb)), level="error")
        if self._part is not None and self._parts.get(self._part, {}).get("status") == "running":
            self._parts[self._part]["status"] = word
        self.event(f"Run {word}.", level="info" if status == "FINISHED" else "warn")
        if self._ml is None:
            return
        self._write_description()
        self._write("set_tag", "progress", f"{word} at step {self._step:,}", synchronous=self._sync)
        self._log_checkpoints(status)
        self._write("log_text", "\n".join(self._events) + "\n", "events.log")
        if self._s.async_logging:
            self._write("flush_async_logging")
        self._write("end_run", status)

    def _log_checkpoints(self, status: str) -> None:
        """settings.checkpoints: the inference checkpoint of a finished stage, <ckpt_dir>/<stage>.pt, and with "all"
        the resume checkpoint <ckpt_dir>/<stage>/<id>/last.pt whatever the status."""
        if self._s.checkpoints == "none":
            return
        files = [self._ckpt_dir / f"{self.stage}.pt"] if status == "FINISHED" else []
        if self._s.checkpoints == "all":
            files.append(self._ckpt_dir / self.stage / self.id / "last.pt")
        for f in files:
            if f.exists():
                self._write("log_artifact", str(f), "checkpoints")

    def note(self, title: str, body: str) -> None:
        """A section of the run's description: what the stage does, how to read it."""
        self._notes.append((title, body))

    def define_metric(self, name: str, title: str | None = None, description: str = "", goal: str | None = None,
                      group: str = "", unit: str = "") -> None:
        """What a metric means, for the description's table. goal: "min" (lower is better), "max" or None."""
        if goal not in ("min", "max", None):
            raise ValueError(f"goal must be 'min', 'max' or None, not {goal!r}")
        self._metrics[name] = dict(title=title or name, description=description, goal=goal, group=group, unit=unit)

    def add_stage(self, name: str, title: str | None = None, description: str = "",
                  total_steps: int | None = None) -> None:
        """Declare a part of the stage up front (data, statistics, training ...), so the description lists it."""
        self._parts.setdefault(name, dict(title=title or name, description=description, total_steps=total_steps,
                                          status="pending"))

    def start_stage(self, name: str, total_steps: int | None = None) -> None:
        """A part starts: tag "stage", the step and the speed count from here."""
        part = self._parts.setdefault(name, dict(title=name, description="", total_steps=None, status="pending"))
        if total_steps is not None:
            part["total_steps"] = total_steps
        part["status"] = "running"
        self._part, self._total, self._step, self._rate = name, part["total_steps"], 0, None
        self.event(f"Stage '{part['title']}' started.")
        self._write("set_tag", "stage", name, synchronous=self._sync)
        self._write_description()

    def end_stage(self, name: str | None = None, status: str = "done") -> None:
        """A part ends (default: the current one), as done or with another status such as "failed"."""
        part = self._parts.get(name or self._part or "")
        if part is None:
            return
        part["status"] = status
        self.event(f"Stage '{part['title']}' {status}.", level="info" if status == "done" else "warn")

    def add_model(self, name: str, params: int | Any, trainable: bool | int = True, source: str = "",
                  description: str = "", role: str = "") -> None:
        """A module of the stage: params can be a count or a torch module (counted), trainable a bool or a count."""
        if hasattr(params, "parameters"):
            n_train = sum(p.numel() for p in params.parameters() if p.requires_grad)
            params = sum(p.numel() for p in params.parameters())
        else:
            n_train = int(params)
        n_train = n_train if trainable is True else 0 if trainable is False else int(trainable)
        self._models[name] = dict(params=int(params), trainable=n_train, source=source, description=description,
                                  role=role)
        key = f"model.{_slug(name)}"
        new = self._new_params({f"{key}.params": str(int(params)), f"{key}.trainable": str(n_train)})
        if new:
            self._write("log_params", new, synchronous=self._sync, run_id=self.mlflow_run_id)

    def event(self, msg: str, level: str = "info") -> None:
        """A line on the console (warnings and errors on stderr) and in the events.log artifact."""
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        self._events.append(f"{stamp} [{level}] ({self._part or '-'}) {msg}")
        print(f"{stamp[11:]} {self.stage}: {msg}", file=sys.stdout if level == "info" else sys.stderr, flush=True)

    def log(self, values: Mapping[str, Any], step: int | None = None) -> None:
        """Scalar values at a step (default: the last step seen). NaN and inf are not logged but reported."""
        step = self._step if step is None else int(step)
        self._step = max(self._step, step)
        metrics: dict[str, float] = {}
        bad = []
        for k, v in values.items():
            if isinstance(v, numbers.Real) and not isinstance(v, bool):
                if math.isfinite(v):
                    metrics[k] = float(v)
                else:
                    bad.append(k)
        if bad:
            self.event(f"Non-finite value (NaN or inf) for {', '.join(bad)} at step {step}.", level="error")
        if metrics:
            self._write("log_metrics", metrics, step=step, synchronous=self._sync, run_id=self.mlflow_run_id)
        self._progress(self._step)

    def log_image(self, tag: str, image: Any, step: int | None = None, caption: str = "") -> None:
        """A picture (H, W[, C], uint8 or float in [0, 1]) under `tag`, at a step; the caption goes in the
        description, once per tag."""
        if caption and tag not in self._pictures:
            self._pictures[tag] = caption
        if self._s is not None and self._s.images:
            self._write("log_image", image, key=tag, step=self._step if step is None else int(step),
                        synchronous=self._sync)

    def set_gate(self, name: str, status: str, value: Any = None, threshold: str = "", description: str = "") -> None:
        """A pass/fail check the stage defines: tags gate.<name>, .value, .threshold, and a row of the description."""
        if status not in GATE_STATUS:
            raise ValueError(f"gate status must be one of {list(GATE_STATUS)}, not {status!r}")
        before = self._gates.get(name)
        self._gates[name] = dict(status=status, value=value, threshold=threshold, description=description)
        key = f"gate.{_slug(name)}"
        tags = {key: status, f"{key}.threshold": threshold}
        if value is not None:
            tags[f"{key}.value"] = str(value)
        self._write("set_tags", tags, synchronous=self._sync)
        if before is not None and (before["status"], before["value"]) != (status, value):
            self._write_description()
