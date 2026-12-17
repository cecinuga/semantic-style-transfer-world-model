"""The training stages of stwm_utils on synthetic data in a few seconds: decoder, dynamics and the JEPA fallback."""

import os
from pathlib import Path

import pytest

from stwm_utils.config import load_config
from stwm_utils.tracking import TAG_RUN_ID, MlflowSettings
from stwm_utils.training import train_decoder, train_dynamics, train_jepa

SMOKE = Path(__file__).with_name("smoke_base.toml")  # the base Config only: no semantic sections


def smoke_cfg(tmp_path, **extra):
    over = [f"run.ckpt_dir={tmp_path / 'ck'}", f"data.cache_dir={tmp_path / 'cache'}",
            "decoder.steps=6", "decoder.eval_every=3", "decoder.sample_every=3", "decoder.ckpt_every=3",
            "dynamics.steps=4", "jepa.steps=4", "jepa.eval_every=2", "dynamics.eval_every=2"]
    over += [f"{k}={v}" for k, v in extra.items()]
    return load_config(SMOKE, over)


def test_decoder_stage_logs_a_finished_run(tmp_path):
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    mlflow = pytest.importorskip("mlflow")
    s = MlflowSettings(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}", artifact_location=str(tmp_path / "mlruns"),
                       experiment="test", system_metrics=False)
    best = train_decoder(smoke_cfg(tmp_path), mlflow=s)
    assert best.exists() and (tmp_path / "ck" / "decoder.pt").exists()
    client = mlflow.MlflowClient(s.tracking_uri)
    (r,) = client.search_runs([client.get_experiment_by_name("test").experiment_id])
    assert r.info.status == "FINISHED" and (tmp_path / "ck" / "decoder" / r.data.tags[TAG_RUN_ID] / "last.pt").exists()
    gates = [v for k, v in r.data.tags.items() if k.startswith("gate.") and k.count(".") == 1]
    assert len(gates) == 2 and set(gates) <= {"pass", "fail"}
    assert int(r.data.params["model.d_decoder.trainable"]) > 0 and r.data.params["model.e_encoder.trainable"] == "0"


def test_dynamics_and_jepa_stages_run(tmp_path):
    cfg = smoke_cfg(tmp_path)
    assert train_dynamics(cfg).exists()
    out = train_jepa(cfg)
    assert out.exists()
    # the trained JEPA encoder plugs into the decoder stage
    cfg = smoke_cfg(tmp_path, **{"encoder.kind": "jepa", "encoder.checkpoint": str(out), "decoder.widths": "[256, 64, 32, 16]"})
    assert train_decoder(cfg).exists()
