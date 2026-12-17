# trainboard: a local dashboard for training runs

A small, reusable training monitor for the experiments in this repository. Your training
script writes plain files with a tiny Python logger; a local server reads them; a React UI
shows them live on `http://localhost:6006`.

![trainboard showing a finished decoder run: stages, headline tiles, and loss charts](docs/screenshot.png)

* **Charts** of every metric, grouped, with a one-line explanation under each ("what it
  measures, lower or higher is better"), smoothing, raw values, linear/log axes, a
  crosshair tooltip, a table view, and target lines for thresholds.
* **Run header**: status, stages (with what each one does), progress, elapsed time, time
  left, speed, and headline numbers with their trend.
* **Gates**: the pass/fail checks an experiment defines, with value and threshold.
* **Samples**: images logged during training, with a step slider to watch them evolve.
* **Hyperparameters**: the full config as a searchable table; compare runs side by side,
  with differing rows highlighted.
* **Model**: every module with its size, whether this run trains it, and where its weights
  come from.
* **Log**: events, warnings and errors (a crash shows its traceback here).
* **Compare runs**: tick "compare" in the sidebar to overlay runs; colours follow the run.
* Light and dark themes, keyboard-navigable charts, CPU / memory / speed charts for free.

Nothing leaves your machine: the server binds to 127.0.0.1 and reads local files only.

## Use it from an experiment

Add it as a path dependency (uv):

```toml
[project]
dependencies = ["trainboard"]

[tool.uv.sources]
trainboard = { path = "training-dashboard/python", editable = true }   # relative to your pyproject.toml
```

Log:

```python
from trainboard import Run

with Run("runs", name="decoder", experiment="my-experiment", config=cfg_dict) as run:
    run.define_metric("loss", title="Training loss", description="L1 + SSIM", goal="min", scale="log", headline=True)
    run.define_metric("val/psnr", unit="dB", goal="max", chart="PSNR")      # same chart key = same chart
    run.add_model("encoder", encoder, trainable=False, source="open weights")  # counts parameters
    run.note("What this run does", "Plain-language explanation shown on the Overview tab.")
    run.start_stage("train", total_steps=10_000)
    for step in range(10_000):
        ...
        run.log({"loss": loss.item()}, step=step)
        if step % 500 == 0:
            run.log_image("reconstruction", image_hw3_uint8, step=step, caption="left: input, right: output")
            run.set_gate("PSNR above 28 dB", "pass" if psnr > 28 else "fail", value=psnr, threshold="> 28 dB")
```

The context manager marks the run `done`, `stopped` (Ctrl+C) or `failed` (with the traceback
in the log). `Run(..., run_id=old_id, resume=True)` appends to an earlier run, so a resumed
training keeps one continuous set of curves.

Watch:

```bash
uv run trainboard serve --logdir runs            # repeat --logdir to watch several folders
uv run trainboard serve --root ..                # every runs/ folder under .., new ones included
uv run trainboard demo --logdir runs             # a simulated run, to try the UI
```

`--root` (repeatable) finds every folder named `runs` under the folder you give, up to three
levels down, skipping hidden folders, `node_modules`, `datasets`, `checkpoints` and `cache`. It
looks again at each rescan (about 2 ms on this repository), so a project that starts logging shows
up without restarting the server. `--root ..` from a project folder shows the runs of every project
next to it. When runs come from more than one folder, the sidebar groups them by that folder (copies
of one project can share an experiment name) instead of by experiment.

## Build the UI (once)

The UI is a React + TypeScript app built with Vite. It needs Node.js 20.19+ or 22.12+:

```bash
cd training-dashboard/web
npm install
npm run build            # -> web/dist, which `trainboard serve` serves
```

While working on the UI itself: run `trainboard serve` and, in `web/`, `npm run dev`
(Vite on port 5173, proxying the API to port 6006, with hot reload).

## The file format (version 1)

One folder per run, append-only, so any language can write it and the server can tail it:

```
<logdir>/<run id>/
  run.json        name, experiment, status, stage, config, metric definitions, stages,
                  models, gates, notes, latest values, progress (rewritten atomically)
  scalars.jsonl   {"t": unix time, "step": int, "stage": str, "values": {"name": number | null}}
  events.jsonl    {"t", "level": "info" | "warn" | "error", "msg", "stage"}
  media.jsonl     {"t", "step", "stage", "tag", "path": "media/<file>.png", "caption"}
  media/          PNG files
```

Non-finite values are stored as `null` (and logged as an error event). The logger and server
use only the Python standard library; `psutil` is optional (`trainboard[system]`) and only
improves the CPU and memory charts outside Linux.

## API (read-only)

| Endpoint | Returns |
|---|---|
| `GET /api/runs` | every run, summarised, newest first; `source` is the folder holding its log dir |
| `GET /api/runs/<id>` | that run's `run.json` |
| `GET /api/runs/<id>/<scalars\|events\|media>?offset=N` | complete JSON lines after byte N, and the next offset |
| `GET /runs/<id>/media/<file>` | a logged image |

The browser polls every two seconds and only downloads new lines, so long runs stay cheap.

## Layout

```
python/trainboard/   logger.py (the Run), server.py (HTTP + API), cli.py (serve, demo)
python/tests/        file format, resume, PNG encoder, API
web/src/             App.tsx, store.ts (polling), charts.ts, components/ (LineChart, panels, header, sidebar)
```
