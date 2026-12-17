# Semantic STWM v1.0: tracking training with MLflow

How to follow, compare and keep the training runs of `scripts/train.py` with
[MLflow](https://mlflow.org/docs/latest/ml/tracking/): what MLflow is, what this repository logs to it,
how to set it up on one machine or as a server, and what it costs. Run every command from this folder.
The rest of the commands are in the [usage guide](usage.md).

**Contents:** [Quick start](#quick-start) · [How MLflow thinks](#how-mlflow-thinks) ·
[What a training run logs](#what-a-training-run-logs) · [Settings: `configs/mlflow.yaml`](#settings-configsmlflowyaml) ·
[Three setups](#three-setups) · [Daily use](#daily-use) · [What it costs](#what-it-costs) ·
[When something fails](#when-something-fails) · [Design notes](#design-notes)

## Quick start

```bash
uv sync --extra dev                                              # MLflow comes with the other dependencies
uv run scripts/train.py decoder --config configs/smoke.toml      # each stage is now also an MLflow run
uv run scripts/train.py semantic --config configs/smoke.toml --decoder checkpoints/smoke/decoder.pt

uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000     # then open http://127.0.0.1:5000
```

Nothing else changes: the trainboard dashboard (`trainboard serve --logdir runs`) keeps working as
before, and MLflow receives a copy of everything it shows. With the default settings the runs go to
`mlflow.db` (a SQLite file) and their files to `mlruns/`, both in this folder and both git-ignored.
To train without MLflow, add `--no-mlflow`.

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

`train.py` does not call MLflow in the training loop. Both stages already describe themselves to
trainboard through one object (`run.log`, `run.set_gate`, `run.log_image`, ...). With MLflow on,
that object is an `MlflowRun` ([`stwm/tracking.py`](../stwm/tracking.py)): it passes each call to
trainboard unchanged and writes the MLflow counterpart.

| The stage does | trainboard shows | MLflow gets |
|---|---|---|
| opens the run with its config | the Config tab | params `section.key` (about 180), plus `environment.torch`, `environment.threads`, `environment.device`, `environment.python` |
| `log(values, step)` | the charts | metrics with the same names and steps: `semantic/loss_g`, `critic/real`, `val/rec_ratio`, `decoder/loss`, ... MLflow groups the charts by the part before `/` |
| `set_gate(...)` | the gates at the top | tags `gate.<name>` = `pass`, `fail` or `pending`, with `gate.<name>.value` and `gate.<name>.threshold` |
| `add_model(...)` | the Models table | params `model.<name>.params` and `model.<name>.trainable` |
| `note(...)`, `define_metric(...)` | the overview and the metric help | the run's description (Overview page): the stage, its notes, a table of every metric with its goal and meaning |
| `log_image(...)` | the pictures | an image under the same name, with a step slider (Artifacts, `images/`) |
| `event(...)` | the event log | `events.log`, uploaded when the stage ends |
| starts a stage | the stage list | tag `stage` |
| ends (`with run:` exits) | status done, stopped or failed | status FINISHED, KILLED or FAILED; then the checkpoints (`checkpoints/`, see `checkpoints` below) |

MLflow adds tags of its own: `mlflow.source.git.commit` and `mlflow.source.git.branch` (the commit
the run was trained from), `mlflow.source.name` and `mlflow.user`. Each run is named after its
trainboard run (`20261217-210512-semantic`), and the tag `trainboard.run_id` links the two, so a
picture in one dashboard is easy to find in the other.

**Resuming.** `train.py ... --resume checkpoints/semantic/RUN/last.pt` continues the same trainboard
run and the same MLflow run: the new metrics extend the same charts. A config key changed on resume
(for example `--set semantic.steps=60000`) keeps its first value in MLflow, because params cannot
change; the change is written to `events.log` and to trainboard's log.

## Settings: `configs/mlflow.yaml`

Every key is optional. `--mlflow PATH` reads another file, so one file per destination works well
(`configs/mlflow-desktop.yaml`, `configs/mlflow-cloud.yaml`).

| Key | Default | What it does |
|---|---|---|
| `enabled` | `true` | `false` = trainboard alone, as before (the same as `--no-mlflow`) |
| `tracking_uri` | `sqlite:///mlflow.db` | where runs go: `sqlite:///PATH` (a database file, no server; three slashes = relative path, four = absolute), `http://HOST:PORT` (a tracking server), `postgresql://...` |
| `experiment` | `semantic-style-transfer-world-model` | the experiment the runs go to; created if missing |
| `artifact_location` | empty | where a **new** experiment keeps its files: a folder, `s3://bucket/path`, ...; empty = `./mlruns` with a database file, the server's store with a server. Fixed when the experiment is created |
| `run_name` | empty | empty = the trainboard run id |
| `tags` | `{model: sstwm-v1.0}` | tags added to every run, e.g. `{machine: desktop, data: art-v2}` |
| `images` | `true` | the preview pictures: one every `sample_every` steps, about 1 MB each at 128 px (estimate), so about 50 MB for a 50,000-step semantic run |
| `checkpoints` | `inference` | at the end of a stage: `none`; `inference` = `checkpoints/<stage>.pt` (what `stylize.py` needs, about 10 MB for the semantic stage); `all` = also `last.pt` (everything to resume, about 35 MB) |
| `async_logging` | `false` | `true` = metrics are queued and sent by a background thread: worth it with a remote server, not with a database file (see [What it costs](#what-it-costs)) |
| `system_metrics` | `false` | MLflow's own CPU, RAM and disk charts; needs `uv pip install psutil`. trainboard already samples them |
| `telemetry` | `false` | MLflow 3 sends anonymous usage data to its developers unless this is `false` |

Two environment variables win over the file, so a shell or a `.env` can redirect a run without
editing it: `MLFLOW_TRACKING_URI` and `MLFLOW_EXPERIMENT_NAME`.

## Three setups

**1. One machine, no server (the default).** Training writes `mlflow.db` and `mlruns/` in this
folder. Look at them whenever you like, also while training runs:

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
about (`val/rec_ratio`, `val/moved`, the `gate.*` tags) to see a whole series of runs at once.

**Search.** The search box takes a filter. Names with dots or slashes go in backticks:

```text
tags.stage = 'semantic'
params.`semantic.batch` = '16' and params.`critic.sees` = 'detail'
tags.`gate.keeps_the_shape` = 'pass'
metrics.`val/moved` > 0.2
```

**From Python**, for a notebook or a script that picks a run and stylises with its checkpoint:

```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(experiment_names=["semantic-style-transfer-world-model"],
                          filter_string="tags.stage = 'semantic' and metrics.`val/moved` > 0.2",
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

## When something fails

* **The store is not reachable when a stage starts** (server down, wrong URI): the stage stops at
  once with MLflow's error, before any training. An HTTP server is retried with growing waits first,
  which can take a few minutes; `MLFLOW_HTTP_REQUEST_MAX_RETRIES=0` makes it fail at once.
* **The store stops answering during training:** training goes on with trainboard alone. The error
  is printed and written to trainboard's event log, and the MLflow run is closed as FAILED if the
  store still takes that last call. The metrics before the failure stay in MLflow.
* **A run stays RUNNING forever:** the process was killed without a chance to close it (`kill -9`,
  out of memory). Mark it in Python: `mlflow.MlflowClient().set_terminated(RUN_ID, "KILLED")`.
* **"Changing param values is not allowed"** never comes from `train.py` (changed keys are skipped
  and reported), but it will from your own scripts that log to a run twice.

## Design notes

* **A mirror, not a replacement.** trainboard explains a run while it trains (metric meanings, gates,
  stages still to come); MLflow keeps the history of every run on every machine, searchable, with its
  files. One interface, two sinks: the training code did not change, so nothing it computes can.
* **The decoder stage lives in `../utils`**, which this repository does not hold. It opens its run
  through `stwm_utils.training.begin_stage`, so `train.py decoder` swaps that one function for the
  MLflow-aware one for the length of the stage (`mirror_shared_stages`), and puts it back after.
* **MLflow is imported only when a run is mirrored**, after its telemetry switch is set: the
  telemetry client starts when the package is imported.
