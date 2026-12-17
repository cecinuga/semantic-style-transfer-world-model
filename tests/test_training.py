"""The training stages of stwm_utils on synthetic data in a few seconds: decoder, dynamics and the JEPA fallback."""

import json
from pathlib import Path

from stwm_utils.config import load_config
from stwm_utils.training import train_decoder, train_dynamics, train_jepa

SMOKE = Path(__file__).with_name("smoke_base.toml")  # the base Config only: no semantic sections


def smoke_cfg(tmp_path, **extra):
    over = [f"run.logdir={tmp_path / 'runs'}", f"run.ckpt_dir={tmp_path / 'ck'}", f"data.cache_dir={tmp_path / 'cache'}",
            "decoder.steps=6", "decoder.eval_every=3", "decoder.sample_every=3", "decoder.ckpt_every=3",
            "dynamics.steps=4", "jepa.steps=4", "jepa.eval_every=2", "dynamics.eval_every=2"]
    over += [f"{k}={v}" for k, v in extra.items()]
    return load_config(SMOKE, over)


def test_decoder_stage_logs_a_finished_run(tmp_path):
    best = train_decoder(smoke_cfg(tmp_path))
    assert best.exists() and (tmp_path / "ck" / "decoder.pt").exists()
    meta = json.loads((next((tmp_path / "runs").iterdir()) / "run.json").read_text())
    assert meta["status"] == "done" and {g["status"] for g in meta["gates"]} <= {"pass", "fail"}
    assert any(m["name"] == "D decoder" and m["trainable_params"] > 0 for m in meta["models"])


def test_dynamics_and_jepa_stages_run(tmp_path):
    cfg = smoke_cfg(tmp_path)
    assert train_dynamics(cfg).exists()
    out = train_jepa(cfg)
    assert out.exists()
    # the trained JEPA encoder plugs into the decoder stage
    cfg = smoke_cfg(tmp_path, **{"encoder.kind": "jepa", "encoder.checkpoint": str(out), "decoder.widths": "[256, 64, 32, 16]"})
    assert train_decoder(cfg).exists()
