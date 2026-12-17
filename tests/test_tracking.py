"""MLflow tracking: the settings file, the mirror of both smoke stages (same numbers as the dashboard, same weights as
without MLflow), resuming into the same MLflow run, and what happens when a stage or the store fails."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from conftest import ROOT, smoke_overrides

import stwm_utils.training as shared
from stwm.config import load_config
from stwm.semantic import train_semantic
from stwm.tracking import MlflowRun, MlflowSettings, load_mlflow_settings, mirror_shared_stages

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
mlflow = pytest.importorskip("mlflow")
DECODER_STEPS = ["decoder.steps=4", "decoder.eval_every=2", "decoder.sample_every=2", "decoder.ckpt_every=2"]


def settings_for(tmp, **kw) -> MlflowSettings:
    """A store of its own for each test: a database file and an artifact folder in tmp."""
    return MlflowSettings(tracking_uri=f"sqlite:///{tmp / 'mlflow.db'}", artifact_location=str(tmp / "mlruns"),
                          experiment="test", **kw)


def runs_by_stage(settings: MlflowSettings) -> dict:
    client = mlflow.MlflowClient(settings.tracking_uri)
    exp = client.get_experiment_by_name(settings.experiment)
    return {r.data.tags["stage"]: r for r in client.search_runs([exp.experiment_id])}


def history(settings: MlflowSettings, run_id: str, key: str) -> list[tuple[int, float]]:
    client = mlflow.MlflowClient(settings.tracking_uri)
    return sorted((m.step, m.value) for m in client.get_metric_history(run_id, key))


def trainboard_scalars(run_dir) -> dict[str, list[tuple[int, float]]]:
    """Every scalar the stage logged through run.log (system/* comes from trainboard's own sampler, not mirrored)."""
    out: dict[str, list[tuple[int, float]]] = {}
    for line in (run_dir / "scalars.jsonl").read_text().splitlines():
        rec = json.loads(line)
        for k, v in rec["values"].items():
            if v is not None and not k.startswith("system/"):
                out.setdefault(k, []).append((rec["step"], v))
    return {k: sorted(v) for k, v in out.items()}


def train_both(tmp, s: MlflowSettings | None) -> tuple:
    """Both smoke stages, as conftest.smoke_ckpts trains them, mirrored to MLflow when s is given. Returns the two
    checkpoint paths and the trained weights, read at once (later tests resume these runs and overwrite the files)."""
    over = smoke_overrides(tmp)
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        with mirror_shared_stages(s):
            shared.train_decoder(load_config("configs/smoke.toml", over + DECODER_STEPS))
        dec = tmp / "ck" / "decoder.pt"
        sem = train_semantic(load_config("configs/smoke.toml", over), str(dec), mlflow=s)
    finally:
        os.chdir(cwd)
    weights = {"decoder": torch.load(dec, weights_only=False)["decoder"],
               "generator": torch.load(sem, weights_only=False)["generator"]}
    return dec, sem, weights


@pytest.fixture(scope="module")
def mirrored(tmp_path_factory):
    """(tmp folder, settings, decoder checkpoint, semantic checkpoint, weights) of the smoke stages with MLflow on."""
    tmp = tmp_path_factory.mktemp("mirrored")
    s = settings_for(tmp)
    return (tmp, s, *train_both(tmp, s))


# ---------------------------------------------------------------------------------------------- settings


def test_settings_file_holds_the_defaults(monkeypatch):
    """configs/mlflow.yaml spells out the defaults (only the tags differ), so the file documents them truthfully."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    s = load_mlflow_settings(ROOT / "configs" / "mlflow.yaml")
    assert replace(s, tags={}) == MlflowSettings()
    assert s.tags == {"model": "sstwm-v1.0"}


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


def test_mirror_shared_stages_puts_the_original_back(tmp_path):
    original = shared.begin_stage
    with mirror_shared_stages(None):
        assert shared.begin_stage is original
    with mirror_shared_stages(settings_for(tmp_path, enabled=False)):
        assert shared.begin_stage is original
    with pytest.raises(RuntimeError), mirror_shared_stages(settings_for(tmp_path)):
        assert shared.begin_stage is not original
        raise RuntimeError
    assert shared.begin_stage is original


# ---------------------------------------------------------------------------------------------- the mirror


def test_mirror_does_not_change_training(mirrored, tmp_path):
    """Same seeds, same config: the stages trained with MLflow on hold the same weights, bit for bit, as without."""
    on = mirrored[-1]
    off = train_both(tmp_path, None)[-1]
    for key in ("decoder", "generator"):
        assert on[key].keys() == off[key].keys()
        assert all(torch.equal(on[key][k], off[key][k]) for k in on[key]), key


def test_mlflow_holds_what_the_dashboard_holds(mirrored):
    tmp, s = mirrored[:2]
    runs = runs_by_stage(s)
    assert set(runs) == {"decoder", "semantic"}
    for stage, r in runs.items():
        run_dir = tmp / "runs" / r.data.tags["trainboard.run_id"]
        meta = json.loads((run_dir / "run.json").read_text())
        assert r.info.status == "FINISHED" and r.info.run_name == meta["id"]
        # every metric, at every step, with the same value
        scalars = trainboard_scalars(run_dir)
        assert set(scalars) == set(r.data.metrics)
        for key, points in scalars.items():
            assert history(s, r.info.run_id, key) == points, key
        # the config as params, the gates as tags, the pictures, the notes in the description
        assert r.data.params["run.seed"] == "0" and r.data.params["data.crop"] == "64"
        assert "environment.torch" in r.data.params
        for g in meta["gates"]:
            slug = g["name"].lower().replace(" ", "_")
            assert r.data.tags[f"gate.{slug}"] == g["status"]
        for m in meta["models"]:
            assert any(k.endswith(".params") and v == str(m["params"]) for k, v in r.data.params.items())
        assert "What this stage does" in r.data.tags["mlflow.note.content"]
        client = mlflow.MlflowClient(s.tracking_uri)
        art = {a.path for a in client.list_artifacts(r.info.run_id)}
        assert {"events.log", "images", "checkpoints"} <= art
        assert [a.path for a in client.list_artifacts(r.info.run_id, "checkpoints")] == [f"checkpoints/{stage}.pt"]
        pngs = [a for a in client.list_artifacts(r.info.run_id, "images") if a.path.endswith(".png")]
        assert len(pngs) == len((run_dir / "media.jsonl").read_text().splitlines())
    assert runs["semantic"].data.params["semantic.steps"] == "12"


def test_resume_continues_the_same_mlflow_run(mirrored):
    tmp, s, dec = mirrored[:3]
    before = runs_by_stage(s)["semantic"]
    last = next((tmp / "ck" / "semantic").glob("*/last.pt"))
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        train_semantic(load_config("configs/smoke.toml", smoke_overrides(tmp) + ["semantic.steps=14"]), str(dec),
                       resume=str(last), mlflow=s)
    finally:
        os.chdir(cwd)
    after = runs_by_stage(s)["semantic"]
    assert after.info.run_id == before.info.run_id and after.info.status == "FINISHED"
    assert history(s, after.info.run_id, "semantic/loss_g")[-1][0] == 13
    # params cannot change in MLflow: the first value stays, the change is in the event log
    assert after.data.params["semantic.steps"] == "12"
    events = mlflow.MlflowClient(s.tracking_uri).download_artifacts(after.info.run_id, "events.log", str(tmp))
    assert "semantic.steps is now '14'" in Path(events).read_text()


# ---------------------------------------------------------------------------------------------- failures


def bare_run(tmp, settings: MlflowSettings) -> MlflowRun:
    from trainboard import Run

    return MlflowRun(Run(tmp / "runs", name="bare", config={"a": {"b": 1}}, system_every_s=None), settings,
                     "bare", "A bare stage.", tmp / "ck")


@pytest.mark.parametrize("error, status", [(RuntimeError, "FAILED"), (KeyboardInterrupt, "KILLED")])
def test_a_failed_stage_fails_its_mlflow_run(tmp_path, error, status):
    s = settings_for(tmp_path)
    run = bare_run(tmp_path, s)
    with pytest.raises(error), run:
        run.log({"loss": 1.0}, step=0)
        raise error("boom")
    r = runs_by_stage(s)["bare"]
    assert r.info.status == status and r.data.params["a.b"] == "1"
    assert json.loads((tmp_path / "runs" / run.id / "run.json").read_text())["status"] in ("failed", "stopped")


def test_a_broken_store_does_not_stop_training(tmp_path, monkeypatch):
    s = settings_for(tmp_path)
    run = bare_run(tmp_path, s)

    def down(*args, **kwargs):
        raise ConnectionError("store is down")

    with run:
        run.log({"loss": 1.0}, step=0)
        monkeypatch.setattr(mlflow, "log_metrics", down)
        run.log({"loss": 0.5}, step=1)       # fails: reported, mirroring stops
        run.log({"loss": 0.25}, step=2)      # trainboard alone
    r = runs_by_stage(s)["bare"]
    assert r.info.status == "FAILED" and history(s, r.info.run_id, "loss") == [(0, 1.0)]
    run_dir = tmp_path / "runs" / run.id
    assert "store is down" in (run_dir / "events.jsonl").read_text()
    assert [json.loads(x)["step"] for x in (run_dir / "scalars.jsonl").read_text().splitlines()] == [0, 1, 2]


def test_a_bad_store_fails_before_training(tmp_path):
    with pytest.raises(mlflow.exceptions.MlflowException):
        bare_run(tmp_path, replace(settings_for(tmp_path), tracking_uri="nosuchscheme://nowhere"))
    meta = json.loads(next((tmp_path / "runs").glob("*/run.json")).read_text())
    assert meta["status"] == "failed"
