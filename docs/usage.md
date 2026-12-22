# Semantic STWM v1.2: usage guide

How to install, get the data, train and stylise. The [README](../README.md) says what this experiment
tried and why it falls short of its goal; [version-1.2.md](version-1.2.md) explains how the model works. Training runs are tracked in MLflow, whose UI is the training
dashboard: its own guide is [mlflow-usage.md](mlflow-usage.md). Run every command from the
repository root: everything the model needs (code, dataset downloaders) is in this repository.

**Contents:** [Quick start](#quick-start) · [Setup](#setup) · [Data](#data) ·
[Training](#training-trainpy) · [Stylising](#stylising-stylizepy) · [Tests](#tests) ·
[Larger video](#larger-video) · [Layout](#layout)

## Quick start

```bash
cd stf
uv sync --extra dev                          # PyTorch (CPU wheels), timm, OpenCV, scikit-learn, SciPy, MLflow
cp .env.example .env                         # optional: a Hugging Face token (Setup, below)
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db         # the dashboard, http://127.0.0.1:5000 (own terminal)

uv run scripts/train.py decoder --config configs/smoke.toml      # 10 s on procedural data: the plumbing works
uv run scripts/train.py semantic --config configs/smoke.toml --decoder checkpoints/smoke/decoder.pt

uv run scripts/get_davis.py --count 80                           # DAVIS clips -> datasets/train/video
uv run scripts/get_paintings.py                                  # 600 Art Institute paintings -> datasets/train/styles/aic
uv run scripts/get_paintings.py --categories all                 # art in 15 categories -> datasets/train/styles/<category>

uv run scripts/train.py decoder                                  # D, once (skip it if you have a decoder.pt)
uv run scripts/train.py semantic                                 # G, about 4 hours on a 4-core CPU
uv run scripts/stylize.py --video datasets/train/video/davis-bear.avi --style forest.jpg
```

The smoke config uses random encoder weights: it proves that both stages, MLflow tracking and the
checkpoints work, and learns nothing. Every script prints its options with `--help`; the sections
below are the same options, with notes.

## Setup

```bash
uv sync --extra dev        # PyTorch (CPU wheels), timm, OpenCV, scikit-learn, SciPy, MLflow, psutil, pytest
cp .env.example .env       # optional, see below
```

`stwm` and `stwm_utils` are imported straight from the repository; nothing is installed from it. With an
NVIDIA GPU, delete the two `pytorch-cpu` lines under `[tool.uv.sources]` in `pyproject.toml` first,
then pass `--device cuda` to `stylize.py` and `--set run.device=cuda` to `train.py`.

The frozen encoder's weights (about 110 MB) are downloaded from the Hugging Face hub the first time
they are needed. Two optional settings, read from `.env`:

| Variable | What it does |
|---|---|
| `HF_TOKEN` | Hugging Face access token, used only when the weights are not cached yet |
| `HF_HUB_CACHE` | where downloaded weights are kept (default `~/.cache/huggingface/hub`) |

**Dashboard.** The MLflow UI shows every training run, also while it trains:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000    # then open http://127.0.0.1:5000
```

The UI opens in its *GenAI* view: click **Model training** at the top left once (it is remembered).
[mlflow-usage.md](mlflow-usage.md) explains where each thing is (the description that explains a
stage, the charts with auto-refresh, the gates, the pictures, CPU and memory), and how to send runs
from several machines to one MLflow server.

## Data

All data lives in `datasets/` at the repository root, which git ignores. The two downloaders in
`scripts/` write there by default, from whatever folder they run in:

| Folder | What it holds | Filled by |
|---|---|---|
| `datasets/train/video` | DAVIS 2017 clips (`davis-NAME.avi`): the content | `scripts/get_davis.py` |
| `datasets/train/styles/CATEGORY` | open-access art, one folder per category: the worlds | `scripts/get_paintings.py --categories` |
| `datasets/train/styles/aic` | 600 Art Institute of Chicago paintings, one more category | `scripts/get_paintings.py` |
| `datasets/test/video`, `datasets/test/styles` | held-out clips and styles that training never reads | the same scripts, with `--out` and `--exclude` |
| `datasets/zip/davis` | the whole DAVIS zip, only if the server refuses range requests | `scripts/get_davis.py` |

```bash
uv run scripts/get_davis.py --count 80                                     # the 12 calm clips first, then A to Z
uv run scripts/get_davis.py --count 6 --out datasets/test/video --exclude datasets/train/video
uv run scripts/get_davis.py --list                                         # the 90 trainval clip names
uv run scripts/get_paintings.py                                            # 600 Art Institute paintings
uv run scripts/get_paintings.py --count 12 --out datasets/test/styles --exclude datasets/train/styles
uv run scripts/get_paintings.py --list-categories                          # what each category searches
uv run scripts/get_paintings.py --categories all                           # 300 per category
uv run scripts/get_paintings.py --categories medieval cyberpunk --per-category 500
uv run scripts/get_paintings.py --categories all --sources aic cma         # museums only, no Openverse
```

`get_davis.py` reads only the frames it needs from the official zips (HTTP range requests) and
writes each clip as an MJPG `.avi` at 24 fps; clips already in `--out` count toward `--count`, so a
larger number only adds the difference. DAVIS is for research use. The options of
`get_paintings.py --categories`:

| Option | Default | What it does |
|---|---|---|
| `--categories NAME ...` | none (the Art Institute set) | categories to fill, or `all`; one folder each under `datasets/train/styles/` |
| `--per-category N` | 300 | images each category folder should hold; already downloaded images count |
| `--list-categories` | off | print every category, its sources and its years, then exit |
| `--categories-file TOML` | `art_categories.toml` next to the script | the category definitions; edit it to add your own |
| `--sources S ...` | `aic cma openverse` | Art Institute of Chicago (CC0), Cleveland Museum of Art (CC0), Openverse |
| `--licenses CODE ...` | `cc0 pdm` | Openverse licences to accept; beyond CC0 and the public domain mark, reuse needs the attribution in SOURCES.csv |
| `--openverse-kinds KIND ...` | `illustration digitized_artwork` | Openverse categories to accept, or `any` |
| `--max-side PX` | 1024 | shrink larger images |
| `--min-side PX` | 256 | refuse smaller images (icons, thumbnails) |
| `--openverse-delay S` | 3.2 | seconds between Openverse searches (anonymous clients get 20 a minute) |
| `--image-delay S` | 0.3 | seconds between image downloads |
| `--out DIR` | `datasets/train/styles` | where the category folders go |
| `--exclude DIR ...` | `datasets/test/styles` | never download an image already there; `--exclude` alone = none |
| `--delay S` | 1.0 | seconds between museum searches |

Without `--categories` it fetches the Art Institute set: `--count` paintings (default 600) of type
"Painting" with CC0 images, `--width` pixels wide (default 843, the size the museum caches), into
`datasets/train/styles/aic`. Each category folder holds `<source>-<id>.jpg` files and a
`SOURCES.csv` with source, id, title, artist, date, licence, file, image URL, landing page and
attribution. Images are never repeated across categories. Openverse allows anonymous clients about
200 searches a day: when it says "too many requests", that run goes on with the museums, and a later
run fills in the rest (images already there count).

Any folder of images works as art too: add it to `latents.art_dirs` (one subfolder per category) or
to `data.painting_dirs` (one category per folder).

## Training: `train.py`

```bash
uv run scripts/train.py decoder                                   # D, once; the semantic stage keeps it frozen
uv run scripts/train.py semantic                                  # G
uv run scripts/train.py semantic --decoder path/to/another/decoder.pt
uv run scripts/train.py semantic --set semantic.steps=5000 --set semantic.batch=8
uv run scripts/train.py semantic --resume checkpoints/semantic/RUN/last.pt
uv run scripts/train.py semantic --mlflow configs/mlflow-desktop.yaml   # runs to another MLflow store or server
uv run scripts/train.py semantic --no-mlflow                               # untracked: events on the console
```

| Option | Default | What it does |
|---|---|---|
| `stage` | | `decoder` (D) or `semantic` (G, on top of a decoder checkpoint) |
| `--config PATH` | `configs/semantic.toml` | the config; every key and its default is in `stwm/config.py` and `stwm_utils/config.py` |
| `--set KEY=VALUE` | | override one config value (repeatable) |
| `--decoder PATH` | `checkpoints/decoder.pt` | `semantic`: the decoder checkpoint that gives the encoder, the latent statistics and D |
| `--resume PATH` | | continue a stage from its `last.pt`, in the same MLflow run |
| `--mlflow PATH` | `configs/mlflow.yaml` | MLflow settings: where runs go, the experiment, what to log ([mlflow-usage.md](mlflow-usage.md) has every key) |
| `--no-mlflow` | off | train untracked: the stage prints its events on the console and records nothing |

The decoder stage trains D to turn the frozen encoder's latents back into frames, and writes
`checkpoints/decoder.pt` (encoder spec, latent statistics, D), the file the semantic stage starts
from. It is trained once: the semantic stage never changes D.

The semantic stage first encodes every image and kept video frame once (cached under
`cache/latents/<fingerprint>/`, reused by later runs with the same encoder and statistics), then
trains. It writes `checkpoints/semantic/RUN/last.pt` (everything, to resume) every
`ckpt_every` steps and `checkpoints/semantic.pt` (what inference needs: encoder spec, statistics,
D, the averaged G, the cutoff range it was trained on) at every evaluation. A resumed run is the run
it resumes: step t draws its batch, entities and textures from seeds of (run.seed, t) alone, and
`last.pt` holds the optimiser and the moving average, so 3 + 3 resumed steps give the same weights as 6
straight ones (tested). After the last step the same numbers are measured once on the test folders
(`data.test_video_dirs`, `data.test_painting_dirs`) and logged as `test/...`; with an empty test folder
this is skipped. A `last.pt` of version 1.0 or 1.1 cannot be resumed (another objective and another G);
their `semantic.pt` still runs in `stylize.py`, now after the full transport instead of the channel shift.

Each stage is one MLflow run: the config as params, every metric at its step, the gates as tags,
a description that explains the stage and its metrics, the pictures, the machine's CPU and memory,
and at the end the stage's checkpoint. By default runs go to `mlflow.db` and `mlruns/` in the repository root; [mlflow-usage.md](mlflow-usage.md)
explains the settings, a shared tracking server, and what it costs (about 0.1% of the training time
and 190 MB of RAM).

The config sections and their keys:

| Key | Default | What it does |
|---|---|---|
| `run.flush_denormal` | false (`true` in `configs/semantic.toml`) | treat subnormal floats as 0 on the CPU: same losses, 2.5 times faster late in a semantic run |
| `data.crop` | 128 | training crop in pixels (a multiple of 8) |
| `data.val_videos` | 2 | whole videos held out for the validation numbers |
| `data.test_video_dirs`, `data.test_painting_dirs` | `datasets/test/video`, `datasets/test/styles` | the test set, measured once at the end of a semantic run |
| `latents.scales` | `[128, 176]` | short sides every image and frame is encoded at; each at least `data.crop` |
| `latents.art_dirs` | `["datasets/train/styles"]` | art folders, one subfolder per category |
| `latents.frame_step` | 2 | keep every n-th video frame |
| `latents.max_frames` | 300 | kept frames per video |
| `latents.flows` | true | DIS flow between kept frames, for the flicker number |
| `latents.cache_dir` | `cache/latents` | the latent cache |
| `latents.val_share` | 0.05 | share of each art category held out |
| `entities.k_max` | 3 | random entities per crop, 1 to k_max |
| `entities.smooth`, `entities.temperature` | 3.0, 0.15 | smoothness (cells) and edge sharpness of the random entities |
| `entities.cutoff_min`, `entities.cutoff_max` | 0.5, 8.0 | cells; each entity draws its cutoff log-uniformly between them. Saved in the checkpoint: inference keeps its cutoffs to this range unless `stylize.cutoff_min` / `cutoff_max` are set, and warns when those reach outside it |
| `entities.slack_max`, `entities.p_slack` | 2, 0.3 | largest slack band in training, and the share of crops that get one |
| `generator.widths`, `generator.blocks` | `[128]`, `[6]` | channels and FiLM blocks per level; `[128, 192]`, `[2, 4]` adds a half-resolution level |
| `generator.expand`, `generator.kernel`, `generator.film_hidden`, `generator.layer_scale` | 4, 7, 128, 0.1 | block shape |
| `semantic.steps`, `semantic.batch` | 50000, 16 | training length and crops per step |
| `semantic.samples` | 4 | samples scored per crop (different textures, one pass of G); at least 2 |
| `semantic.lr_g`, `semantic.warmup`, `semantic.lr_floor` | 1e-3, 500, 0.05 | the peak learning rate, reached after this many steps, then a cosine decay to this share of it |
| `semantic.beta1`, `semantic.beta2` | 0.9, 0.99 | Adam (fused) |
| `semantic.grad_clip` | 10 | gradient norm clip |
| `semantic.ema` | 0.999 | moving average of G, used for evaluation and inference; warmed up: its decay is (1 + step) / (10 + step) until it reaches this |
| `semantic.content_video_ratio` | 0.5 | share of content crops taken from video frames (the rest from art) |
| `semantic.target_art_ratio` | 0.8 | share of the held-out target worlds taken from art (the rest from video) |
| `semantic.log_every`, `eval_every`, `sample_every`, `ckpt_every` | 10, 500, 1000, 1000 | steps |
| `semantic.val_items`, `semantic.val_worlds` | 64, 8 | held-out crops, and the held-out worlds each is moved into |
| `semantic.gate_fit`, `semantic.fit_sigma` | 0.6, 1.0 | gate: energy score over the score of writing nothing, at a cutoff of `fit_sigma` cells, below this (0.71 = an honest sampler that ignores the shape) |
| `semantic.gate_calibration` | 0.8 | gate: distance between samples over distance to the truth, between this and its inverse |
| `semantic.gate_realism` | 0.05 | gate: energy distance from G's detail to real detail, over that of writing nothing, below this |
| `semantic.gate_moved` | 0.5 | gate: where the output sits between the channel shift alone (0) and real detail of the target world (1), above this |
| `semantic.gate_drift`, `semantic.gate_flicker` | 1.2, 1.3 | gates: drift below this times natural drift; flicker below this. The seventh gate, the target world recognised more often than after the channel shift, has no threshold (MLflow tags `gate.*`) |

A config with a key of version 1.1 that no longer exists (`critic.*`, `generator.noise`,
`semantic.w_*`, `semantic.lr_c`, `semantic.r1_*`, `semantic.aug_*`, `semantic.balance`,
`semantic.mismatch_*`, `semantic.gate_world_effect`) is refused with an error, not ignored.

## Stylising: `stylize.py`

```bash
uv run scripts/stylize.py --video clip.avi --style forest.jpg
uv run scripts/stylize.py --image street.jpg --style medieval.jpg --cutoff-fraction 0.05 0.1 0.25
uv run scripts/stylize.py --video clip.avi --style a.jpg b.jpg c.jpg            # one world from three images
uv run scripts/stylize.py --video clip.avi --style forest.jpg --slack 2 --background-fraction 0.3
uv run scripts/stylize.py --video clip.avi --style forest.jpg --frame-size 480 --colour 0.5
uv run scripts/stylize.py --image street.jpg --style forest.jpg --seed 1         # another plausible detail
```

It writes, in `--out`, one result per cutoff fraction (`INPUT__STYLE__cF.avi`, or `.png` for an
image), a contact sheet (`INPUT__STYLE__sheet.png`: the reference, then for four frames the input,
its entities and each result) and `INPUT__STYLE__scores.json` (entities, background, cutoffs, timing,
settings, and for video the flicker score: the output's contrast-normalised warp error between
neighbouring frames over the input's, so 1.0 is as steady as the input). Every default comes from the `[stylize]` section of
`--config`.

| Option | Default | What it does |
|---|---|---|
| `--video PATH` / `--image PATH` | | the input (one of the two) |
| `--style PATH ...` | | one or more references; together they pick the world (average mean, spread and channel correlation of their crops, and the texture made from them: each is encoded at every training scale and cut into crops of the training size, as in training) |
| `--ckpt PATH` | `checkpoints/semantic.pt` | written by `train.py semantic` |
| `--out DIR` | `outputs` | where the results go |
| `--config PATH` | `configs/semantic.toml` | its `[stylize]` section gives the defaults below |
| `--set KEY=VALUE` | | override a config value |
| `--cutoff-fraction F ...` | 0.1 | each entity keeps its structure coarser than F x its thickness; several values = one result each. 0.05 keeps parts, 0.25 only the outline |
| `--background-fraction F` | -1 | the same for the background; below 0 = `--cutoff-fraction` |
| `--cutoff-min CELLS`, `--cutoff-max CELLS` | 0, 0 | bounds of every cutoff (a cell is 8 pixels); 0 = the range G was trained on (0.5 to 8 by default). Outside it, a warning: G never saw such inputs |
| `--slack CELLS` | 0 | cells an outline may move; 0 = exact outlines |
| `--strength S` | 1.0 | 0 = the input after the transport (plain Gaussian style transfer), 1 = the full result |
| `--no-shift` | shift | skip the closed-form transport of the clip's statistics to the world's |
| `--colour B` | 0 | Lab colour finish toward the first reference (0 off, 1 full) |
| `--seed N` | 0 | the world texture, drawn once per clip and carried along the motion; another seed gives another plausible detail |
| `--entities K` | 0 | entities per window; 0 = automatic |
| `--max-entities K` | 12 | upper bound of the automatic cut |
| `--min-cells N` | 12 | smaller entities join their parent in the tree |
| `--window T`, `--overlap T` | 16, 4 | frames per space-time tree, and frames neighbouring trees share |
| `--walk-steps N` | 24 | soft entity edges; 0 = hard |
| `--temporal W` | 0.8 | memberships averaged along the flow |
| `--frame-size PX` | 0 | short side processed; 0 = the largest training scale |
| `--max-frames N` | 240 | at most the first N frames |
| `--workers N` | 1 | processes building the windows' entity trees at once; 0 = one per CPU core. The result is the same for any number; each worker holds one window's tree, about 0.8 GB at 480p (16 frames), and at 480p 2 workers make the entities about 1.8x faster, 4 about 2.2x |
| `--device D` | `cpu` | torch device |
| `--log-level L` | `INFO` | logging detail |

The same as `[stylize]` keys in a config: `cutoff_fraction`, `background_fraction`, `cutoff_min`,
`cutoff_max`, `slack`, `strength`, `shift`, `colour`, `seed`, `entities`, `max_entities`,
`min_cells`, `border` (1: the padding ring left out of the trees), `window`, `overlap`, `walk_steps`,
`temporal`, `frame_size`, `max_frames`, `workers`.

## Tests

```bash
uv run pytest                                 # about a minute: synthetic data, random weights, no download
uv run pytest tests/test_world.py -x          # one file while fixing
uv run pytest tests/test_tracking.py          # MLflow tracking only, on a throw-away store
```

Nothing outside the repository is needed; the downloaders are tested against a local fake server.

## Larger video

Raise `data.crop`, `latents.scales` and `stylize.frame_size` together, and give G a second level so
its receptive field grows with the crop:

```bash
uv run scripts/train.py semantic --set data.crop=256 --set "latents.scales=[256,352]" \
    --set "generator.widths=[128,192]" --set "generator.blocks=[2,4]"
uv run scripts/stylize.py --video clip.avi --style forest.jpg --frame-size 352
```

The latent cache is keyed by encoder and statistics, not by scale, so new scales are added to the
same cache.

## Layout

| Path | What it holds |
|---|---|
| `stwm/world.py` | the zero-weight parts: world code, shift and transport, world texture, per-entity low-pass, outlines, projection, random training entities |
| `stwm/generator.py` | G |
| `stwm/scores.py` | the energy score G learns from, and the energy distance the gates use |
| `stwm/latents.py` | the latent cache and the crop sampler |
| `stwm/semantic.py` | the training stage, its metrics and gates |
| `stwm/pipeline.py` | inference |
| `stwm/config.py` | the config sections of the semantic part |
| `stwm_utils/` | the parts the semantic step builds on: `encoders.py` (the frozen encoder), `decoder.py` and `training.py` (D and its stage), `tree.py` and `memberships.py` (the entity tree and soft memberships), `flow.py`, `data.py`, `metrics.py`, `colour.py`, `transfer.py` (Gaussian transport, the decoder stage's preview), `config.py` (the general config sections), `tracking.py` (MLflow: the settings, and the run every stage writes to) |
| `configs/` | `semantic.toml` (the defaults), `smoke.toml` (the plumbing check), `mlflow.yaml` (MLflow tracking) |
| `docs/` | this guide, [mlflow-usage.md](mlflow-usage.md), [open-problems.md](open-problems.md), [past-versions.md](past-versions.md) |
| `scripts/` | `train.py`, `stylize.py`, and the downloaders `get_davis.py`, `get_paintings.py` (with `art_categories.toml`) |
| `tests/` | the test suite |
| `datasets/`, `checkpoints/`, `cache/`, `outputs/`, `mlflow.db`, `mlruns/` | data, weights, the latent cache, results and the MLflow store; none of them in git |
