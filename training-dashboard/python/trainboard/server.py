"""The serving side: a small HTTP server (standard library only) for the dashboard.

It serves the built React app and a read-only JSON API over the run folders:

    GET /api/runs                              every run, summarised, newest first
    GET /api/runs/<id>                         that run's run.json
    GET /api/runs/<id>/<scalars|events|media>?offset=N
                                               complete JSON lines from byte N on,
                                               plus the offset to ask for next time
    GET /runs/<id>/media/<file>.png            an image a run logged

The browser polls every couple of seconds and only receives what is new, so a
run with a million logged points costs nothing to keep open.
It binds to 127.0.0.1 by default: the dashboard is for your own machine.

Besides fixed log dirs it can watch roots (`trainboard serve --root ..`): every
folder called `runs` under a root is a log dir, found again at each rescan, so
a project folder that starts logging appears without restarting the server.
"""

from __future__ import annotations

import json
import mimetypes
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .logger import list_runs, read_jsonl, read_run

STALE_AFTER_S = 120  # a "running" run that has not written anything for this long is shown as stalled
STREAMS = {"scalars", "events", "media"}
LOGDIR_NAME = "runs"  # the folder name every experiment here logs to (the configs' default run.logdir)
# Folders that never hold log dirs and can be large or deep: not walked when discovering under a root.
# Hidden folders (.git, .venv) are skipped too.
SKIP_DIRS = {"node_modules", "datasets", "checkpoints", "cache", "__pycache__"}
DISCOVER_DEPTH = 3  # <root>/<project>/runs is depth 2; one more level leaves room for a nested project


def default_web_dir() -> Path:
    env = os.environ.get("TRAINBOARD_WEB")
    if env:
        return Path(env)
    # training-dashboard/python/trainboard/server.py -> training-dashboard/web/dist
    return Path(__file__).resolve().parents[2] / "web" / "dist"


def find_logdirs(root: Path, max_depth: int = DISCOVER_DEPTH) -> list[Path]:
    """Every folder named LOGDIR_NAME under `root` (root itself included), at most `max_depth` levels down.

    Hidden folders and SKIP_DIRS are not entered, nor is a log dir once found (its run folders
    are not projects). Returns sorted paths; an absent root gives [].
    """
    root = Path(root)
    found = []
    for here, subdirs, _files in os.walk(root):
        here_p = Path(here)
        depth = len(here_p.relative_to(root).parts)
        if here_p.name == LOGDIR_NAME:
            found.append(here_p)
            subdirs.clear()
            continue
        if depth >= max_depth:
            subdirs.clear()
            continue
        subdirs[:] = [d for d in subdirs if not d.startswith(".") and d not in SKIP_DIRS]
    return sorted(found)


class RunIndex:
    """Maps run ids to folders across fixed log dirs and the log dirs under roots; rescans at most every 2 s.

    Each run's metadata gets `source`: the name of the folder holding its log dir (the project
    or version folder it was logged from), which the UI uses to tell projects apart.
    """

    def __init__(self, logdirs: list[Path], roots: list[Path] | None = None):
        self.logdirs = list(logdirs)
        self.roots = list(roots or [])
        self._lock = threading.Lock()
        self._at = 0.0
        self._runs: list[dict] = []

    def watched(self) -> list[Path]:
        """The fixed log dirs, then those found under the roots right now; each folder once."""
        dirs = list(self.logdirs)
        for root in self.roots:
            dirs += find_logdirs(root)
        return list(dict.fromkeys(dirs))  # a folder given by --logdir and found by --root is read once

    def runs(self) -> list[dict]:
        with self._lock:
            if time.time() - self._at > 2.0:
                runs = []
                for d in self.watched():
                    for meta in list_runs(d):
                        meta["_logdir"] = str(d)
                        meta["source"] = d.parent.name
                        runs.append(meta)
                runs.sort(key=lambda m: m.get("created", 0), reverse=True)
                self._runs, self._at = runs, time.time()
            return self._runs

    def find(self, run_id: str) -> dict | None:
        """The indexed metadata of a run (with `_dir` and `source`), or None."""
        for m in self.runs():
            if m.get("id") == run_id:
                return m
        self._at = 0.0  # maybe it was just created: rescan once
        for m in self.runs():
            if m.get("id") == run_id:
                return m
        return None

    def dir_of(self, run_id: str) -> Path | None:
        found = self.find(run_id)
        return Path(found["_dir"]) if found else None


def _effective_status(meta: dict) -> str:
    """The run's status, except that a "running" run silent for STALE_AFTER_S seconds is "stalled"."""
    status = meta.get("status", "running")
    if status == "running" and time.time() - float(meta.get("updated") or 0) > STALE_AFTER_S:
        return "stalled"
    return status


def summarize(meta: dict) -> dict:
    """What the run list shows: identity, progress, headline values and gate counts by status."""
    keep = ("id", "name", "experiment", "description", "tags", "created", "updated", "ended",
            "stage", "progress", "stages", "source")
    out = {k: meta.get(k) for k in keep}
    out["status"] = _effective_status(meta)
    out["logdir"] = meta.get("_logdir")
    metrics = meta.get("metrics", {})
    latest = meta.get("latest", {})
    out["headline"] = {k: latest[k] for k, d in metrics.items() if d.get("headline") and k in latest}
    gates = meta.get("gates", [])
    out["gates"] = {s: sum(1 for g in gates if g.get("status") == s) for s in ("pass", "fail", "warn", "pending")}
    return out


def make_handler(index: RunIndex, web_dir: Path):
    """A request handler class serving the API for `index` and the built UI from `web_dir`."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "trainboard/0.1"

        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        # -- responses ---------------------------------------------------

        def _send(self, status: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, data, status: int = 200) -> None:
            self._send(status, json.dumps(data, allow_nan=False).encode(), "application/json")

        def _error(self, status: int, msg: str) -> None:
            self._json({"error": msg}, status)

        def _file(self, path: Path, cache: str = "no-store") -> None:
            try:
                body = path.read_bytes()
            except OSError:
                self._error(404, "not found")
                return
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype += "; charset=utf-8"
            self._send(200, body, ctype, cache)

        # -- routing -----------------------------------------------------

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            url = urlparse(self.path)
            parts = [unquote(p) for p in url.path.split("/") if p]
            try:
                if parts[:1] == ["api"]:
                    self._api(parts[1:], parse_qs(url.query))
                elif parts[:1] == ["runs"] and len(parts) >= 4 and parts[2] == "media":
                    self._media(parts[1], parts[3:])
                else:
                    self._static(parts)
            except BrokenPipeError:
                pass

        def _api(self, parts: list[str], query: dict) -> None:
            if parts == ["runs"]:
                self._json([summarize(m) for m in index.runs()])
                return
            if len(parts) >= 2 and parts[0] == "runs":
                found = index.find(parts[1])
                if found is None:
                    self._error(404, f"no run {parts[1]!r}")
                    return
                run_dir = Path(found["_dir"])
                if len(parts) == 2:
                    meta = read_run(run_dir)
                    if meta is None:
                        self._error(404, "run.json unreadable")
                        return
                    meta["status"] = _effective_status(meta)
                    meta["source"] = found["source"]
                    self._json(meta)
                    return
                if len(parts) == 3 and parts[2] in STREAMS:
                    try:
                        offset = max(0, int(query.get("offset", ["0"])[0]))
                    except ValueError:
                        offset = 0
                    records, nxt = read_jsonl(run_dir / f"{parts[2]}.jsonl", offset)
                    self._json({"records": records, "offset": nxt})
                    return
            if parts == ["health"]:
                self._json({"ok": True, "logdirs": [str(d) for d in index.watched()],
                            "roots": [str(r) for r in index.roots]})
                return
            self._error(404, "unknown endpoint")

        def _media(self, run_id: str, rest: list[str]) -> None:
            run_dir = index.dir_of(run_id)
            if run_dir is None:
                self._error(404, "no such run")
                return
            base = (run_dir / "media").resolve()
            target = (base / "/".join(rest)).resolve()
            if base not in target.parents:
                self._error(403, "outside the run folder")
                return
            self._file(target, cache="max-age=3600")  # media files never change once written

        def _static(self, parts: list[str]) -> None:
            if not (web_dir / "index.html").exists():
                msg = (f"<!doctype html><meta charset=utf-8><title>trainboard</title>"
                       f"<body style='font-family:system-ui;max-width:40rem;margin:4rem auto;line-height:1.5'>"
                       f"<h1>The dashboard UI is not built yet</h1>"
                       f"<p>The API is running. To build the UI once:</p>"
                       f"<pre>cd training-dashboard/web\nnpm install\nnpm run build</pre>"
                       f"<p>Looked for it in <code>{web_dir}</code> (set TRAINBOARD_WEB to override).</p>")
                self._send(200, msg.encode(), "text/html; charset=utf-8")
                return
            base = web_dir.resolve()
            target = (base / "/".join(parts)).resolve() if parts else base / "index.html"
            if base != target and base not in target.parents:
                self._error(403, "forbidden")
                return
            if target.is_file():
                cache = "max-age=31536000, immutable" if "assets" in target.parts else "no-store"
                self._file(target, cache)
            else:
                self._file(base / "index.html")  # client-side routes

    return Handler


def serve(logdirs: list[str | os.PathLike], host: str = "127.0.0.1", port: int = 6006,
          web_dir: str | os.PathLike | None = None, roots: list[str | os.PathLike] | None = None) -> None:
    """Serve the dashboard until Ctrl+C (binds to this machine only by default).

    logdirs are created if missing; every `runs` folder under each of `roots` (which must
    exist) is watched too, including ones created while the server runs.
    """
    dirs = [Path(d).resolve() for d in logdirs]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    root_dirs = [Path(r).resolve() for r in roots or []]
    for r in root_dirs:
        if not r.is_dir():
            raise SystemExit(f"trainboard: --root {r} is not a folder; give the folder that holds your projects")
    index = RunIndex(dirs, root_dirs)
    web = Path(web_dir) if web_dir else default_web_dir()
    httpd = ThreadingHTTPServer((host, port), make_handler(index, web))
    httpd.daemon_threads = True
    shown = "localhost" if host in ("127.0.0.1", "::1") else host
    for r in root_dirs:
        print(f"trainboard: watching every {LOGDIR_NAME}/ folder under {r}")
    print(f"trainboard: watching {', '.join(map(str, index.watched())) or 'nothing yet'}")
    print(f"trainboard: open http://{shown}:{port}  (Ctrl+C to stop)")
    if not (web / "index.html").exists():
        print(f"trainboard: UI not built ({web} missing). Run `npm install && npm run build` in training-dashboard/web.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
