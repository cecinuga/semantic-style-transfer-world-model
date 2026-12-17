import json
import struct
import threading
import urllib.request
import zlib
from http.server import ThreadingHTTPServer

import pytest

from trainboard import Run, list_runs, read_run
from trainboard.logger import encode_png, read_jsonl
from trainboard.server import RunIndex, find_logdirs, make_handler


def test_run_writes_the_documented_files(tmp_path):
    with Run(tmp_path, name="t", experiment="e", config={"lr": 1e-3, "nested": {"a": [1, 2]}},
             system_every_s=None) as run:
        run.define_metric("loss", description="d", goal="min", headline=True)
        run.add_stage("train", total_steps=3)
        run.start_stage("train")
        for s in range(3):
            run.log({"loss": 1.0 / (s + 1), "bad": float("nan")}, step=s)
        run.set_gate("g", "pass", value=1.5, threshold="> 1")
        run.add_model("m", 10, trainable=False, source="open weights")
    meta = read_run(run.dir)
    assert meta["status"] == "done" and meta["stages"][0]["status"] == "done"
    assert meta["config"]["nested"]["a"] == [1, 2]
    assert meta["latest"]["loss"]["value"] == pytest.approx(1 / 3)
    assert meta["gates"][0]["status"] == "pass" and meta["models"][0]["trainable_params"] == 0
    recs, off = read_jsonl(run.dir / "scalars.jsonl")
    assert [r["step"] for r in recs] == [0, 1, 2] and recs[0]["values"]["bad"] is None  # NaN -> null
    events, _ = read_jsonl(run.dir / "events.jsonl")
    assert any("Non-finite" in e["msg"] for e in events)
    assert list_runs(tmp_path)[0]["id"] == run.id


def test_failed_run_records_the_traceback(tmp_path):
    with pytest.raises(ValueError):
        with Run(tmp_path, name="boom", system_every_s=None):
            raise ValueError("kaput")
    meta = list_runs(tmp_path)[0]
    assert meta["status"] == "failed"
    events, _ = read_jsonl(tmp_path / meta["id"] / "events.jsonl")
    assert any("kaput" in e["msg"] and e["level"] == "error" for e in events)


def test_read_jsonl_leaves_partial_lines_for_later(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"a": 2}\n{"a": 3')
    recs, off = read_jsonl(p)
    assert [r["a"] for r in recs] == [1, 2]
    with open(p, "a") as f:
        f.write("}\n")
    recs, off2 = read_jsonl(p, off)
    assert [r["a"] for r in recs] == [3] and off2 == p.stat().st_size


def test_resume_appends_to_the_same_run(tmp_path):
    with Run(tmp_path, name="r", system_every_s=None) as run:
        run.define_metric("loss", goal="min")
        run.log({"loss": 1.0}, step=0)
    with Run(tmp_path, name="r", run_id=run.id, resume=True, system_every_s=None) as again:
        again.log({"loss": 0.5}, step=1)
    assert again.dir == run.dir
    meta = read_run(run.dir)
    assert "loss" in meta["metrics"]
    recs, _ = read_jsonl(run.dir / "scalars.jsonl")
    assert [r["step"] for r in recs] == [0, 1]


def test_png_encoder_writes_a_valid_png():
    np = pytest.importorskip("numpy")
    img = (np.arange(6 * 5 * 3) % 256).astype(np.uint8).reshape(6, 5, 3)
    data = encode_png(img)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    assert (w, h) == (5, 6)
    idat_len = struct.unpack(">I", data[33:37])[0]
    raw = zlib.decompress(data[41:41 + idat_len])
    assert len(raw) == 6 * (1 + 5 * 3)


def test_server_api(tmp_path):
    with Run(tmp_path, name="api", system_every_s=None) as run:
        run.log({"loss": 2.0}, step=0)
        np = pytest.importorskip("numpy")
        run.log_image("sample", np.zeros((4, 4, 3), np.uint8), step=0)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(RunIndex([tmp_path]), tmp_path / "no-ui"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        get = lambda p: json.loads(urllib.request.urlopen(base + p).read())  # noqa: E731
        runs = get("/api/runs")
        assert runs[0]["id"] == run.id and runs[0]["status"] == "done"
        page = get(f"/api/runs/{run.id}/scalars?offset=0")
        assert page["records"][0]["values"]["loss"] == 2.0
        assert get(f"/api/runs/{run.id}/scalars?offset={page['offset']}")["records"] == []
        media = get(f"/api/runs/{run.id}/media")["records"][0]
        png = urllib.request.urlopen(f"{base}/runs/{run.id}/{media['path']}").read()
        assert png[:4] == b"\x89PNG"
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{base}/runs/{run.id}/media/..%2frun.json")
        assert b"not built" in urllib.request.urlopen(base + "/").read()
    finally:
        httpd.shutdown()


def test_find_logdirs_finds_every_project_runs_folder_and_skips_the_rest(tmp_path):
    for d in ("proj-x/runs", "proj-y/runs", "group/proj-z/runs", "runs",  # wanted, the root's own included
              ".venv/lib/runs", "node_modules/x/runs", "datasets/runs",  # skipped folders
              "proj-x/runs/20260101-000000-a/runs",  # inside a log dir: a run's content, not a project
              "a/b/c/runs"):  # deeper than DISCOVER_DEPTH
        (tmp_path / d).mkdir(parents=True)
    found = [p.relative_to(tmp_path).as_posix() for p in find_logdirs(tmp_path)]
    assert found == ["group/proj-z/runs", "proj-x/runs", "proj-y/runs", "runs"]
    assert find_logdirs(tmp_path / "missing") == []


def test_run_index_under_a_root_sees_new_projects_and_labels_their_source(tmp_path):
    with Run(tmp_path / "proj-a" / "runs", name="a", system_every_s=None):
        pass
    index = RunIndex([], [tmp_path])
    assert [(r["name"], r["source"]) for r in index.runs()] == [("a", "proj-a")]
    # A project that starts logging after the server started appears at the next rescan.
    with Run(tmp_path / "proj-b" / "runs", name="b", system_every_s=None) as run_b:
        pass
    found = index.find(run_b.id)
    assert found is not None and found["source"] == "proj-b"
    assert sorted(r["source"] for r in index.runs()) == ["proj-a", "proj-b"]
    # The same folder given as a log dir and found under the root is read once.
    assert len(RunIndex([(tmp_path / "proj-a" / "runs")], [tmp_path]).runs()) == 2


def test_server_api_reports_the_source_of_each_run(tmp_path):
    with Run(tmp_path / "proj" / "runs", name="api", system_every_s=None) as run:
        pass
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(RunIndex([], [tmp_path]), tmp_path / "no-ui"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        get = lambda p: json.loads(urllib.request.urlopen(base + p).read())  # noqa: E731
        assert get("/api/runs")[0]["source"] == "proj"
        assert get(f"/api/runs/{run.id}")["source"] == "proj"
        assert get("/api/health")["logdirs"] == [str(tmp_path / "proj" / "runs")]
    finally:
        httpd.shutdown()
