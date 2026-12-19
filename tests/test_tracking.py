"""MLflow tracking: the settings file, both smoke stages tracked (every value they log, same weights as untracked),
resuming into the same MLflow run, the run's bookkeeping on known inputs, and what happens when a stage or the store
fails."""

from __future__ import annotations

import math
import numbers
import os
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from conftest import ROOT, smoke_overrides

import stwm_utils.tracking as tracking
import stwm_utils.training as shared
from stwm.config import load_config
from stwm.semantic import train_semantic
from stwm_utils.tracking import MlflowSettings, TrainingRun, load_mlflow_settings

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
mlflow = pytest.importorskip("mlflow")
DECODER_STEPS = ["decoder.steps=4", "decoder.eval_every=2", "decoder.sample_every=2", "decoder.ckpt_every=2"]


def settings_for(tmp, **kw) -> MlflowSettings:
    """A store of its own for each test: a database file and an artifact folder in tmp. No system metrics unless
    asked: they arrive on a timer, so they would make the stored metrics depend on how long a test takes."""
    kw.setdefault("system_metrics", False)
    return MlflowSettings(tracking_uri=f"sqlite:///{tmp / 'mlflow.db'}", artifact_location=str(tmp / "mlruns"),
                          experiment="test", **kw)


def runs_by_name(settings: MlflowSettings) -> dict:
    client = mlflow.MlflowClient(settings.tracking_uri)
    exp = client.get_experiment_by_name(settings.experiment)
    return {r.data.tags[tracking.TAG_RUN_ID]: r for r in client.search_runs([exp.experiment_id])}


def history(settings: MlflowSettings, run_id: str, key: str) -> list[tuple[int, float]]:
    client = mlflow.MlflowClient(settings.tracking_uri)
    return sorted((m.step, m.value) for m in client.get_metric_history(run_id, key))


def artifact_text(settings: MlflowSettings, run_id: str, path: str, tmp) -> str:
    return Path(mlflow.MlflowClient(settings.tracking_uri).download_artifacts(run_id, path, str(tmp))).read_text()


def train_both(tmp, s: MlflowSettings | None) -> tuple:
    """Both smoke stages, as conftest.smoke_ckpts trains them, tracked in MLflow when s is given. Returns the two
    checkpoint paths and the trained weights, read at once (later tests resume these runs and overwrite the files)."""
    over = smoke_overrides(tmp)
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        shared.train_decoder(load_config("configs/smoke.toml", over + DECODER_STEPS), mlflow=s)
        dec = tmp / "ck" / "decoder.pt"
        sem = train_semantic(load_config("configs/smoke.toml", over), str(dec), mlflow=s)
    finally:
        os.chdir(cwd)
    weights = {"decoder": torch.load(dec, weights_only=False)["decoder"],
               "generator": torch.load(sem, weights_only=False)["generator"]}
    return dec, sem, weights


@pytest.fixture(scope="module")
def tracked(tmp_path_factory):
    """(tmp folder, settings, decoder checkpoint, semantic checkpoint, weights, calls) of the smoke stages with
    MLflow on; calls holds, per run id, every (values, step) the stages passed to run.log and every picture tag."""
    tmp = tmp_path_factory.mktemp("tracked")
    s = settings_for(tmp)
    calls: dict[str, dict[str, list]] = {}
    log, log_image = TrainingRun.log, TrainingRun.log_image

    def spy_log(self, values, step=None):
        calls.setdefault(self.id, {"log": [], "images": []})["log"].append((dict(values), step))
        log(self, values, step)

    def spy_image(self, tag, image, step=None, caption=""):
        calls.setdefault(self.id, {"log": [], "images": []})["images"].append((tag, step))
        log_image(self, tag, image, step, caption)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(TrainingRun, "log", spy_log)
        mp.setattr(TrainingRun, "log_image", spy_image)
        return (tmp, s, *train_both(tmp, s), calls)


# ---------------------------------------------------------------------------------------------- settings


def test_settings_file_holds_the_defaults(monkeypatch):
    """configs/mlflow.yaml spells out the defaults (only the tags differ), so the file documents them truthfully."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    s = load_mlflow_settings(ROOT / "configs" / "mlflow.yaml")
    assert replace(s, tags={}) == MlflowSettings()
    assert s.tags == {"model": "sstwm-v1.1"}


def test_environment_wins_over_the_file(tmp_path, monkeypatch):
    f = tmp_path / "m.yaml"
    f.write_text("tracking_uri: sqlite:///a.db\nexperiment: from-file\n")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://example.org:5000")
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    s = load_mlflow_settings(f)
    assert (s.tracking_uri, s.experiment) == ("http://example.org:5000", "from-file")


@pytest.mark.parametrize("text, message", [("trackin_uri: x\n", "unknown key"),
                                           ("images: 1\n", "true or false"),
                                           ("checkpoints: best\n", "checkpoints must be"),
                                           ("tags: [a, b]\n", "mapping"),
                                           ("- a\n", "key: value")])
def test_bad_settings_say_what_is_wrong(tmp_path, text, message):
    f = tmp_path / "m.yaml"
    f.write_text(text)
    with pytest.raises(ValueError, match=message):
        load_mlflow_settings(f)


# ---------------------------------------------------------------------------------------------- both stages


def test_tracking_does_not_change_training(tracked, tmp_path):
    """Same seeds, same config: the stages trained with MLflow on hold the same weights, bit for bit, as without."""
    on = tracked[4]
    off = train_both(tmp_path, None)[-1]
    for key in ("decoder", "generator"):
        assert on[key].keys() == off[key].keys()
        assert all(torch.equal(on[key][k], off[key][k]) for k in on[key]), key


def test_mlflow_holds_every_value_the_stages_log(tracked, tmp_path):
    tmp, s, calls = tracked[0], tracked[1], tracked[5]
    runs = runs_by_name(s)
    assert set(runs) == set(calls) and len(runs) == 2
    stages = {r.data.tags["stage"] for r in runs.values()}
    assert stages == {"decoder", "semantic"}      # the last part each stage ran is its training
    for rid, r in runs.items():
        assert r.info.status == "FINISHED" and r.info.run_name == rid
        assert (tmp / "ck" / r.data.tags["stage"] / rid / "last.pt").exists()   # the id names the checkpoint folder
        # every finite number the stage logged, at its step, and nothing else
        expected: dict[str, list[tuple[int, float]]] = {}
        for values, step in calls[rid]["log"]:
            assert step is not None
            for k, v in values.items():
                if isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v):
                    expected.setdefault(k, []).append((step, float(v)))
        assert set(r.data.metrics) == set(expected)
        for key, points in expected.items():
            assert history(s, r.info.run_id, key) == sorted(points), key
        # the config and the models as params, the gates as tags, the parts and notes in the description
        assert r.data.params["run.seed"] == "0" and r.data.params["data.crop"] == "64"
        assert "environment.torch" in r.data.params
        assert r.data.params["model.e_encoder.trainable"] == "0"
        assert all(r.data.tags[k] in ("pass", "fail", "pending") for k in r.data.tags
                   if k.startswith("gate.") and k.count(".") == 1)
        note = r.data.tags["mlflow.note.content"]
        assert len(note) <= tracking.MAX_DESCRIPTION
        for section in ("### Parts", "### What this stage does", "### Gates", "### Models", "### Metrics"):
            assert section in note, section
        assert r.data.tags["progress"].startswith("finished at step")
        # the pictures, the events, the inference checkpoint
        client = mlflow.MlflowClient(s.tracking_uri)
        pngs = [a for a in client.list_artifacts(r.info.run_id, "images") if a.path.endswith(".png")]
        assert len(pngs) == len(calls[rid]["images"]) > 0
        stage = r.data.tags[tracking.TAG_RUN_ID].split("-", 2)[-1]
        assert stage == "smoke"
        ck = [a.path for a in client.list_artifacts(r.info.run_id, "checkpoints")]
        assert ck in (["checkpoints/decoder.pt"], ["checkpoints/semantic.pt"])
        assert "Run finished." in artifact_text(s, r.info.run_id, "events.log", tmp_path)
    sem = next(r for r in runs.values() if r.data.params.get("semantic.steps"))
    assert sem.data.params["semantic.steps"] == "12"
    assert sem.data.params["model.g_generator.params"] == str(sum(p.numel() for p in torch.load(
        tracked[3], weights_only=False)["generator"].values()))


def test_resume_continues_the_same_mlflow_run(tracked, tmp_path):
    tmp, s, dec = tracked[:3]
    last = next((tmp / "ck" / "semantic").glob("*/last.pt"))
    before = runs_by_name(s)[last.parent.name]
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        train_semantic(load_config("configs/smoke.toml", smoke_overrides(tmp) + ["semantic.steps=14"]), str(dec),
                       resume=str(last), mlflow=s)
    finally:
        os.chdir(cwd)
    runs = runs_by_name(s)
    after = runs[last.parent.name]
    assert len(runs) == 2 and after.info.run_id == before.info.run_id and after.info.status == "FINISHED"
    assert history(s, after.info.run_id, "semantic/loss_g")[-1][0] == 13
    # params cannot change in MLflow: the first value stays, the change is in the event log
    assert after.data.params["semantic.steps"] == "12"
    events = artifact_text(s, after.info.run_id, "events.log", tmp_path)
    assert "semantic.steps is now '14'" in events and "Run resumed." in events


# ---------------------------------------------------------------------------------------------- the run itself


def bare_run(tmp, settings: MlflowSettings | None) -> TrainingRun:
    return TrainingRun("bare", "bare", "A bare stage.", {"a": {"b": 1}}, tmp / "ck", settings)


def test_the_run_on_known_inputs(tmp_path, capsys):
    s = settings_for(tmp_path)
    with bare_run(tmp_path, s) as run:
        run.note("How to read it", "One wrapped\nparagraph.\n\n- a list\n- stays")
        run.add_model("Lin layer", torch.nn.Linear(3, 4))                  # 3 x 4 + 4 = 16 weights
        run.add_model("Frozen", torch.nn.Linear(3, 4), trainable=False)
        run.add_model("Closed form", 0, trainable=False)
        run.set_gate("Loss is low", "pending", threshold="loss < 0.5", description="A toy gate.")
        run.start_stage("train", total_steps=10)
        run.log({"loss": 1.0, "bad": float("nan"), "note": "text"}, step=0)
        run.log({"loss": 0.25}, step=5)
        run.set_gate("Loss is low", "pass", value=0.25, threshold="loss < 0.5", description="A toy gate.")
        run.log_image("Picture", torch.rand(8, 8, 3).numpy(), step=5, caption="A random picture.")
    r = runs_by_name(s)[run.id]
    assert r.info.run_name == run.id and run.id.endswith("-bare") and r.info.status == "FINISHED"
    assert {k: v for k, v in r.data.params.items() if k.startswith("model.")} == {
        "model.lin_layer.params": "16", "model.lin_layer.trainable": "16", "model.frozen.params": "16",
        "model.frozen.trainable": "0", "model.closed_form.params": "0", "model.closed_form.trainable": "0"}
    assert r.data.params["a.b"] == "1"
    assert history(s, r.info.run_id, "loss") == [(0, 1.0), (5, 0.25)] and set(r.data.metrics) == {"loss"}
    assert r.data.tags["gate.loss_is_low"] == "pass" and r.data.tags["gate.loss_is_low.value"] == "0.25"
    assert r.data.tags["stage"] == "train"
    note = r.data.tags["mlflow.note.content"]
    assert "| Loss is low | **pass** | 0.25 | loss < 0.5 | A toy gate. |" in note
    assert "| Lin layer |  | 16 | 16 |" in note and "A random picture." in note
    assert "### How to read it\n\nOne wrapped paragraph.\n\n- a list\n- stays" in note
    out = capsys.readouterr()
    assert "bare: Stage 'train' started." in out.out
    assert "Non-finite value (NaN or inf) for bad at step 0." in out.err


def test_progress_says_step_speed_and_time_left(tmp_path, monkeypatch):
    """Two logs 10 s apart, 20 steps apart: 2 steps/s, and 80 steps left of 100 take 40 s."""
    clock = iter([1000.0, 1010.0])
    monkeypatch.setattr(tracking, "time", SimpleNamespace(time=lambda: next(clock), strftime=time.strftime,
                                                         localtime=time.localtime))
    s = settings_for(tmp_path)
    run = bare_run(tmp_path, s)
    run.start_stage("train", total_steps=100)
    run.log({"loss": 1.0}, step=0)
    run.log({"loss": 0.5}, step=20)
    r = runs_by_name(s)[run.id]
    assert r.data.tags["progress"] == "train: step 20 of 100 (20%), 2.00 steps/s, about 40 s left"
    mlflow.end_run()


def test_system_metrics_reach_the_run(tmp_path, monkeypatch):
    """CPU and memory, sampled by MLflow (with psutil) while the stage runs."""
    monkeypatch.setenv("MLFLOW_SYSTEM_METRICS_SAMPLING_INTERVAL", "0.2")
    monkeypatch.setenv("MLFLOW_SYSTEM_METRICS_SAMPLES_BEFORE_LOGGING", "1")
    s = settings_for(tmp_path, system_metrics=True)
    with bare_run(tmp_path, s) as run:
        time.sleep(1.5)
    keys = set(runs_by_name(s)[run.id].data.metrics)
    assert {"system/cpu_utilization_percentage", "system/system_memory_usage_megabytes"} <= keys


def test_without_mlflow_the_run_only_prints(tmp_path, capsys):
    with bare_run(tmp_path, None) as run:
        run.start_stage("train", total_steps=2)
        run.log({"loss": 1.0}, step=0)
        run.set_gate("Loss is low", "fail", value=1.0)
    assert run.mlflow_run_id is None and not (tmp_path / "mlflow.db").exists()
    assert "bare: Run finished." in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------- failures


@pytest.mark.parametrize("error, status, said", [(RuntimeError, "FAILED", "RuntimeError: boom"),
                                                (KeyboardInterrupt, "KILLED", "Run stopped (Ctrl+C).")])
def test_a_failed_stage_fails_its_mlflow_run(tmp_path, error, status, said):
    s = settings_for(tmp_path)
    run = bare_run(tmp_path, s)
    with pytest.raises(error), run:
        run.log({"loss": 1.0}, step=0)
        raise error("boom")
    r = runs_by_name(s)[run.id]
    assert r.info.status == status and r.data.params["a.b"] == "1"
    assert said in artifact_text(s, r.info.run_id, "events.log", tmp_path)


def test_a_broken_store_does_not_stop_training(tmp_path, monkeypatch, capsys):
    s = settings_for(tmp_path)
    run = bare_run(tmp_path, s)

    def down(*args, **kwargs):
        raise ConnectionError("store is down")

    with run:
        run.log({"loss": 1.0}, step=0)
        monkeypatch.setattr(mlflow, "log_metrics", down)
        run.log({"loss": 0.5}, step=1)       # fails: reported, tracking stops
        run.log({"loss": 0.25}, step=2)      # untracked, no error
    r = runs_by_name(s)[run.id]
    assert r.info.status == "FAILED" and history(s, r.info.run_id, "loss") == [(0, 1.0)]
    err = capsys.readouterr().err
    assert "store is down" in err and err.count("MLflow stopped tracking") == 1


def test_a_bad_store_fails_before_training(tmp_path):
    with pytest.raises(mlflow.exceptions.MlflowException):
        bare_run(tmp_path, replace(settings_for(tmp_path), tracking_uri="nosuchscheme://nowhere"))
