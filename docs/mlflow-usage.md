# Semantic STWM v1.1: tracking training with MLflow

How to follow, compare and keep the training runs of `scripts/train.py` with
[MLflow](https://mlflow.org/docs/latest/ml/tracking/), whose web UI is this repository's training
dashboard: what MLflow is, what a training run logs, where to find it in the UI, how to set it up on
one machine or as a server, and what it costs. Run every command from the repository root.
The rest of the commands are in the [usage guide](usage.md).

**Contents:** [Quick start](#quick-start) · [How MLflow thinks](#how-mlflow-thinks) ·
[What a training run logs](#what-a-training-run-logs) · [Watching a run](#watching-a-run) · [Settings: `configs/mlflow.yaml`](#settings-configsmlflowyaml) ·
[Three setups](#three-setups) · [Daily use](#daily-use) · [What it costs](#what-it-costs) ·
[When something fails](#when-something-fails) · [Design notes](#design-notes)

## Quick start

```bash
uv sync --extra dev                                              # MLflow comes with the other dependencies
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000     # the dashboard: http://127.0.0.1:5000

uv run scripts/train.py decoder --config configs/smoke.toml      # in another terminal: each stage is one run
uv run scripts/train.py semantic --config configs/smoke.toml --decoder checkpoints/smoke/decoder.pt
```

With the default settings the runs go to `mlflow.db` (a SQLite file) and their files to `mlruns/`,
both in the repository root and both git-ignored. The UI can stay open while a stage trains; it reads
the same file. To train without tracking, add `--no-mlflow`: the stage then prints its events on the
console and records nothing.

## How MLflow thinks

MLflow Tracking is a database of experiments with a fixed shape. Five words carry all of it:

| Word | What it is | In this repository |
|---|---|---|
| **experiment** | a named group of runs you want to compare | `semantic-style-transfer-world-model` |
| **run** | one execution of training code, with a status (RUNNING, FINISHED, FAILED, KILLED) | one stage of `train.py` (decoder or semantic) |
| **param** | an input, written once: logging the same key with another value is an error | every config key, `section.key` |
| **metric** | a number that changes over time: a series of (step, value, timestamp) | every loss and validation number, at its training step |
| **tag** | a mutable label you can search on | the stage, the gate results, the git commit |
| **artifact** | any file attached to a run | the preview pictures, the checkpoints, `events.log` |

The split between params and metrics is the core idea. A param answers "what did I run?", a metric
answers "what happened?". Because params never change, two runs can be compared key by key: the UI's
*Compare* view shows which params differ and how the metrics moved, which is how you find what a
change in the config did.

MLflow keeps two stores, because the two kinds of data behave differently:

* the **backend store** holds params, metrics and tags: small rows you search and plot, in a
  database (SQLite here, PostgreSQL or MySQL on a shared server);
* the **artifact store** holds files: large blobs you only download, in a folder or a bucket (S3,
  GCS, Azure).

The training process writes to both. Either directly (a database file and a folder on the same
machine: no server, nothing to run), or through a **tracking server**: a small web application
(`mlflow server`) that owns both stores and that every machine talks to over HTTP. The UI is the
same server's web page; `mlflow ui` is a server started for your eyes only.

## What a training run logs

`train.py` does not call MLflow in the training loop. Both stages describe themselves through one
object, a `TrainingRun` ([`stwm_utils/tracking.py`](../stwm_utils/tracking.py)), with calls such as
`run.log`, `run.set_gate` and `run.log_image`; the run writes each one to MLflow.

| The stage does | MLflow gets |
|---|---|
| opens the run with its config | params `section.key` (about 180), plus `environment.torch`, `environment.threads`, `environment.device`, `environment.python` |
| `log(values, step)` | metrics with the same names and steps: `semantic/loss_g`, `critic/real`, `val/rec_ratio`, `decoder/loss`, ... The UI groups their charts by the part before `/` |
| `set_gate(...)` | tags `gate.<name>` = `pass`, `fail` or `pending`, with `gate.<name>.value` and `gate.<name>.threshold` |
| `add_model(...)` | params `model.<name>.params` and `model.<name>.trainable` |
| `note`, `add_stage`, `add_model`, `set_gate`, `define_metric` | the run's description, on its Overview page: what the stage does, its parts with their status, the models, the gates, what each picture shows and a table of every metric with its goal and meaning |
| `log_image(...)` | an image under the same name, with a step slider (Artifacts, `images/`) |
| starts one of its parts (data, statistics, training) | tag `stage`; while it trains, tag `progress`: the step, the speed and the time left, updated every 30 s |
| `event(...)` | a line on the console as it happens, and `events.log`, uploaded when the stage ends |
| ends (`with run:` exits) | status FINISHED, KILLED (Ctrl+C) or FAILED; then the checkpoints (`checkpoints/`, see `checkpoints` below) |

MLflow adds what it records by itself: the machine's CPU, memory and disk every 10 seconds (the
*System metrics* tab; `system_metrics` below), and the tags `mlflow.source.git.commit` and
`mlflow.source.git.branch` (the commit the run was trained from), `mlflow.source.name` and
`mlflow.user`.

Each run has an id made of the time it started and its name, such as `20261217-210512-semantic`. It
is the run's name in MLflow, the name of its checkpoint folder (`checkpoints/semantic/<id>/`), and the
tag `stwm.run_id`.

**Resuming.** `train.py ... --resume checkpoints/semantic/RUN/last.pt` continues the same MLflow run:
the new metrics extend the same charts. A config key changed on resume (for example `--set
semantic.steps=60000`) keeps its first value in MLflow, because params cannot change; the change is
written to `events.log`.

## Watching a run

MLflow 3's UI opens in its *GenAI* view, made for language-model apps: click **Model training** at
the top left once (the UI remembers it). Then open the experiment `semantic-style-transfer-world-model`.
Each row of its table is a stage (a run):

* **The runs table.** Add the columns that tell runs apart at a glance: the tag `progress` (where a
  running stage is and how long it has left), the `gate.*` tags, and metrics such as `val/fit`
  or `val/moved_gain`. The table's *Auto-refresh* keeps them current.
* **Overview** (click a run): the description explains the stage: its parts, its gates with their
  current status and value, the models with their sizes, what each picture shows, and what every
  metric means and which way is better. Read it once; the charts make sense after it.
* **Model metrics**: one chart per metric, grouped by prefix (`semantic/`, `critic/`, `val/`, ...).
  Turn on *Auto-refresh* to watch the curves grow while the stage trains.
* **System metrics**: CPU, memory and disk of the machine over the run, to see whether the training
  fits in RAM or waits on the disk.
* **Artifacts**: `images/` holds the preview pictures (the image viewer has a step slider),
  `events.log` the stage's log, `checkpoints/` the weights once the stage ends.

## Settings: `configs/mlflow.yaml`

Every key is optional. `--mlflow PATH` reads another file, so one file per destination works well
(`configs/mlflow-desktop.yaml`, `configs/mlflow-cloud.yaml`).

| Key | Default | What it does |
|---|---|---|
| `enabled` | `true` | `false` = no tracking: the stage prints its events and records nothing (the same as `--no-mlflow`) |
| `tracking_uri` | `sqlite:///mlflow.db` | where runs go: `sqlite:///PATH` (a database file, no server; three slashes = relative path, four = absolute), `http://HOST:PORT` (a tracking server), `postgresql://...` |
| `experiment` | `semantic-style-transfer-world-model` | the experiment the runs go to; created if missing |
| `artifact_location` | empty | where a **new** experiment keeps its files: a folder, `s3://bucket/path`, ...; empty = `./mlruns` with a database file, the server's store with a server. Fixed when the experiment is created |
| `run_name` | empty | empty = the run id, e.g. `20261217-210512-semantic` |
| `tags` | `{model: sstwm-v1.1}` | tags added to every run, e.g. `{machine: desktop, data: art-v2}` |
| `images` | `true` | the preview pictures: one every `sample_every` steps, about 1 MB each at 128 px (estimate), so about 50 MB for a 50,000-step semantic run |
| `checkpoints` | `inference` | at the end of a stage: `none`; `inference` = `checkpoints/<stage>.pt` (what `stylize.py` needs, about 10 MB for the semantic stage); `all` = also `last.pt` (everything to resume, about 35 MB) |
| `async_logging` | `false` | `true` = metrics are queued and sent by a background thread: worth it with a remote server, not with a database file (see [What it costs](#what-it-costs)) |
| `system_metrics` | `true` | CPU, memory and disk every 10 s, in the run's *System metrics* tab (MLflow reads them with psutil, installed with the other dependencies) |
| `telemetry` | `false` | MLflow 3 sends anonymous usage data to its developers unless this is `false` |

Two environment variables win over the file, so a shell or a `.env` can redirect a run without
editing it: `MLFLOW_TRACKING_URI` and `MLFLOW_EXPERIMENT_NAME`.

## Three setups

**1. One machine, no server (the default).** Training writes `mlflow.db` and `mlruns/` in the
repository root. Look at them whenever you like, also while training runs:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

To back up the history, copy `mlflow.db` and `mlruns/` together. The database records each run's
files by their absolute path, so restore both to the same folder.

**2. A tracking server on your desktop, runs from anywhere.** Start the server once on the machine
that keeps the history (a systemd user service works well for an always-on PC):

```bash
mkdir -p ~/mlflow
uv run mlflow server --backend-store-uri sqlite:///$HOME/mlflow/mlflow.db \
    --artifacts-destination $HOME/mlflow/artifacts --host 0.0.0.0 --port 5000 \
    --allowed-hosts "desktop:5000,localhost:5000,127.0.0.1:5000,192.168.*"
```

then point training at it, on that machine or another one on the same network:

```yaml
# configs/mlflow-desktop.yaml
tracking_uri: http://desktop:5000
async_logging: true
```

```bash
uv run scripts/train.py semantic --mlflow configs/mlflow-desktop.yaml
MLFLOW_TRACKING_URI=http://desktop:5000 uv run scripts/train.py semantic    # the same, without a file
```

Pictures and checkpoints travel through the server (`--artifacts-destination`), so the training
machine needs no access to the server's disk. `--allowed-hosts` lists the addresses the browser and the
clients may call the server by, port included; the server answers any other `Host` header with
403 (MLflow's protection against DNS rebinding). Without the option it accepts `localhost` and
private IP addresses; the list replaces that default, so keep `localhost:5000` in it. The server has **no login** by default: keep it on a home network, or start it with
`--app-name basic-auth` and set `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` on the
clients.

**3. A training machine without a server in reach** (a cloud machine): train with the default file
store there, then copy `mlflow.db` and `mlruns/` home, or run setup 2 with the server reachable
through an SSH tunnel (`ssh -L 5000:localhost:5000 you@desktop`, then `tracking_uri:
http://localhost:5000`).

## Daily use

**Compare runs.** In the experiment's table, tick two or more runs and press *Compare*: params that
differ are highlighted, and the charts overlay every metric. Add columns for the numbers you care
about (`val/realism`, `val/fit`, `val/moved_gain`, the `gate.*` tags) to see a whole series of runs at once.

**Search.** The search box takes a filter. Names with dots or slashes go in backticks:

```text
tags.stage = 'semantic'
params.`semantic.batch` = '16' and params.`semantic.samples` = '2'
tags.`gate.keeps_the_shape` = 'pass'
metrics.`val/moved_gain` > 0
```

**From Python**, for a notebook or a script that picks a run and stylises with its checkpoint:

```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(experiment_names=["semantic-style-transfer-world-model"],
                          filter_string="tags.stage = 'semantic' and metrics.`val/moved_gain` > 0",
                          order_by=["metrics.`val/rec_ratio` ASC"])
best = runs.iloc[0]
ckpt = mlflow.artifacts.download_artifacts(run_id=best.run_id, artifact_path="checkpoints/semantic.pt",
                                           dst_path="checkpoints/from-mlflow")
```

then `uv run scripts/stylize.py --ckpt checkpoints/from-mlflow/semantic.pt --video ... --style ...`.

**Clean up.** Deleting a run in the UI moves it to the trash; `uv run mlflow gc --backend-store-uri
sqlite:///mlflow.db` removes trashed runs and their files for good.

## What it costs

Measured on a 4-core cloud CPU with MLflow 3.18.2 and a database file:

| What | Cost |
|---|---|
| importing MLflow, once per stage | about 1.8 s, and about 190 MB more peak RAM for the training process (810 to about 1,000 MB on the smoke run) |
| creating `mlflow.db`, the first time only | about 2 s |
| one `run.log` call (14 metrics) | about 7 ms written straight away; 0.4 ms queued with `async_logging` |
| a whole semantic run at the default `log_every = 10` | about 7 ms every 10 steps of about 0.57 s, so near 0.1% of the training time |

The training itself is the same: the checkpoints of a smoke run with MLflow on hold weights
identical, bit for bit, to those of the same run without it (`tests/test_tracking.py`). On the
smoke run, which logs at every step and whose steps are 60 ms, queued logging was slower than direct
logging (the background thread competes with PyTorch for the 4 cores), so `async_logging` stays off
for a database file. With a server, each direct write waits for a network round trip, and queuing is
the better choice. On a machine short of memory, `--no-mlflow` gives back the 190 MB.

The system metrics are one more background thread that reads the machine's counters every 10 s and
writes them in one call; their cost was not measured separately. `system_metrics: false` turns them
off.

## When something fails

* **The store is not reachable when a stage starts** (server down, wrong URI): the stage stops at
  once with MLflow's error, before any training. An HTTP server is retried with growing waits first,
  which can take a few minutes; `MLFLOW_HTTP_REQUEST_MAX_RETRIES=0` makes it fail at once.
* **The store stops answering during training:** training goes on untracked, still writing its
  checkpoints. The error is printed, and the MLflow run is closed as FAILED if the store still takes
  that last call. The metrics before the failure stay in MLflow; resuming from the last checkpoint
  with the store back continues the same run.
* **A run stays RUNNING forever:** the process was killed without a chance to close it (`kill -9`,
  out of memory). Mark it in Python: `mlflow.MlflowClient().set_terminated(RUN_ID, "KILLED")`.
* **"Changing param values is not allowed"** never comes from `train.py` (changed keys are skipped
  and reported), but it will from your own scripts that log to a run twice.

## Design notes

* **MLflow is the dashboard.** The stages used to log to a small dashboard of this project's own
  and copy everything to MLflow. MLflow's UI already shows what that dashboard did (charts, the
  config, pictures with a step slider, runs side by side), and what it lacked is carried by the run
  itself: the metric meanings, the gates and the parts of a stage go in the description, the
  progress in a tag, the machine's load in the system metrics.
* **One interface for the stages.** The stages call `run.log`, `run.set_gate`, `run.log_image`, ...
  and never MLflow directly, so the training code did not change when the tracker did, and nothing
  it computes could (the tests check the weights bit for bit, with tracking on and off).
* **One place opens every run.** Both stages open their run through
  `stwm_utils.training.begin_stage`.
* **MLflow is imported only when a run is tracked**, after its telemetry switch is set: the
  telemetry client starts when the package is imported.
