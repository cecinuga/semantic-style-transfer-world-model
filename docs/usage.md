# Semantic STWM v1.0: usage guide

How to install, get the data, train and stylise. For what the model is, how it works and why, read
the [README](../README.md) first. Training runs are also tracked in MLflow: its own guide is
[mlflow-usage.md](mlflow-usage.md). Run every command from this folder
(`semantic-style-transfer-world-model.v1.0/`).

**Contents:** [Quick start](#quick-start) · [Setup](#setup) · [Data](#data) ·
[Training](#training-trainpy) · [Stylising](#stylising-stylizepy) · [Tests](#tests) ·
[Larger video](#larger-video) · [Layout](#layout)

## Quick start

```bash
cd semantic-style-transfer-world-model.v1.0
uv sync --extra dev                          # PyTorch (CPU wheels), timm, OpenCV, scikit-learn, SciPy, the dashboard
cp .env.example .env                         # optional: a Hugging Face token (Setup, below)

uv run scripts/train.py decoder --config configs/smoke.toml      # 10 s on procedural data: the plumbing works
uv run scripts/train.py semantic --config configs/smoke.toml --decoder checkpoints/smoke/decoder.pt

uv run ../utils/scripts/get_paintings.py --categories all        # art in 15 categories -> ../datasets/art
uv run ../utils/scripts/get_davis.py                             # DAVIS clips, if v0.1 did not fetch them already
mkdir -p checkpoints && cp ../style-transfer-world-model.v0.1/checkpoints/decoder.pt checkpoints/   # or train one

uv run scripts/train.py semantic                                 # G, about 12 hours on a 4-core CPU
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db         # every run in MLflow: http://127.0.0.1:5000
uv run scripts/stylize.py --video ../datasets/davis/test/videos/davis-paragliding.avi --style forest.jpg
```

The smoke config uses random encoder weights: it proves that both stages, the dashboard and the
checkpoints work, and learns nothing. Every script prints its options with `--help`; the sections
below are the same options, with notes.

## Setup

```bash
uv sync --extra dev        # PyTorch (CPU wheels), timm, OpenCV, scikit-learn, SciPy, the dashboard, MLflow, pytest
cp .env.example .env       # optional, see below
```

The shared code in [`../utils`](../../utils) (`stwm_utils`) and the dashboard in
[`../training-dashboard`](../../training-dashboard) are installed as editable packages. With an
NVIDIA GPU, delete the two `pytorch-cpu` lines under `[tool.uv.sources]` in `pyproject.toml` first,
then pass `--device cuda` to `stylize.py` and `--set run.device=cuda` to `train.py`.

The frozen encoder's weights (about 110 MB) are downloaded from the Hugging Face hub the first time
they are needed. Two optional settings, read from `.env`:

| Variable | What it does |
|---|---|
| `HF_TOKEN` | Hugging Face access token, used only when the weights are not cached yet |
| `HF_HUB_CACHE` | where downloaded weights are kept (default `~/.cache/huggingface/hub`) |

**Dashboard.** Build the UI once (see the dashboard's README), then run
`uv run trainboard serve --logdir runs` from this folder and open http://localhost:6006. To watch every version at once, use `uv run trainboard serve --root ..` instead: it shows the runs of
the whole repository, grouped by version, and picks up a new version's `runs/` without a restart.

## Data

Content comes from `../datasets/davis/train/videos`; worlds come from `../datasets/art` and from the
600 Art Institute paintings in `../datasets/davis/train/paintings` (one more category). Fill the art
folders with the shared downloader:

```bash
uv run ../utils/scripts/get_paintings.py --list-categories                          # what each category searches
uv run ../utils/scripts/get_paintings.py --categories all                           # 300 per category
uv run ../utils/scripts/get_paintings.py --categories medieval cyberpunk --per-category 500
uv run ../utils/scripts/get_paintings.py --categories all --sources aic cma         # museums only, no Openverse
```

| Option | Default | What it does |
|---|---|---|
| `--categories NAME ...` | none (the original Art Institute mode) | categories to fill, or `all`; one folder each under `../datasets/art/` |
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
| `--out DIR` | `../datasets/art` | where the category folders go |
| `--exclude DIR ...` | the DAVIS training and test paintings and the benchmark styles | never download an image already there; `--exclude` alone = none |
| `--delay S` | 1.0 | seconds between museum searches |

Without `--categories` the script behaves as before (`--count`, `--out`, `--exclude`, `--width`,
`--delay`; see v0.1's usage guide). Each category folder holds `<source>-<id>.jpg` files and a
`SOURCES.csv` with source, id, title, artist, date, licence, file, image URL, landing page and
attribution. Images are never repeated across categories. Openverse allows anonymous clients about
200 searches a day: when it says "too many requests", that run goes on with the museums, and a later
run fills in the rest (images already there count).

Any folder of images works as art too: add it to `latents.art_dirs` (one subfolder per category) or
to `data.painting_dirs` (one category per folder).

## Training: `train.py`

```bash
uv run scripts/train.py decoder                                   # D, v0.1's stage (skip it with v0.1's checkpoint)
uv run scripts/train.py semantic                                  # G and its critics
uv run scripts/train.py semantic --decoder ../style-transfer-world-model.v0.1/checkpoints/decoder.pt
uv run scripts/train.py semantic --set semantic.steps=5000 --set semantic.batch=8
uv run scripts/train.py semantic --resume checkpoints/semantic/RUN/last.pt
uv run scripts/train.py semantic --mlflow configs/mlflow-desktop.yaml   # runs to another MLflow store or server
uv run scripts/train.py semantic --no-mlflow                               # the dashboard alone
```

| Option | Default | What it does |
|---|---|---|
| `stage` | | `decoder` (D) or `semantic` (G, on top of a decoder checkpoint) |
| `--config PATH` | `configs/semantic.toml` | the config; every key and its default is in `stwm/config.py` and `../utils/stwm_utils/config.py` |
| `--set KEY=VALUE` | | override one config value (repeatable) |
| `--decoder PATH` | `checkpoints/decoder.pt` | `semantic`: the decoder checkpoint that gives the encoder, the latent statistics and D |
| `--resume PATH` | | continue a stage from its `last.pt`, in the same dashboard run and the same MLflow run |
| `--mlflow PATH` | `configs/mlflow.yaml` | MLflow settings: where runs go, the experiment, what to log ([mlflow-usage.md](mlflow-usage.md) has every key) |
| `--no-mlflow` | off | train without MLflow, with the trainboard dashboard alone |

The semantic stage first encodes every image and kept video frame once (cached under
`cache/latents/<fingerprint>/`, reused by later runs with the same encoder and statistics), then
trains. It writes `checkpoints/semantic/RUN/last.pt` (everything, to resume) every
`ckpt_every` steps and `checkpoints/semantic.pt` (what inference needs: encoder spec, statistics,
D, the averaged G) at every evaluation.

Each stage is also one MLflow run that receives everything the dashboard shows: the config as
params, every metric at its step, the gates as tags, the pictures, and at the end the stage's
checkpoint. By default runs go to `mlflow.db` and `mlruns/` in this folder; [mlflow-usage.md](mlflow-usage.md)
explains the settings, a shared tracking server, and what it costs (about 0.1% of the training time
and 190 MB of RAM).

The config sections and their keys:

| Key | Default | What it does |
|---|---|---|
| `run.flush_denormal` | false (`true` in `configs/semantic.toml`) | treat subnormal floats as 0 on the CPU: same losses, 2.5 times faster late in a semantic run |
| `data.crop` | 128 | training crop in pixels (a multiple of 8) |
| `data.val_videos` | 2 | whole videos held out for the dashboard's numbers |
| `latents.scales` | `[128, 176]` | short sides every image and frame is encoded at; each at least `data.crop` |
| `latents.art_dirs` | `["../datasets/art"]` | art folders, one subfolder per category |
| `latents.frame_step` | 2 | keep every n-th video frame |
| `latents.max_frames` | 300 | kept frames per video |
| `latents.flows` | true | DIS flow between kept frames, for the temporal term |
| `latents.cache_dir` | `cache/latents` | the latent cache |
| `latents.val_share` | 0.05 | share of each art category held out |
| `entities.k_max` | 3 | random entities per crop, 1 to k_max |
| `entities.smooth`, `entities.temperature` | 3.0, 0.15 | smoothness (cells) and edge sharpness of the random entities |
| `entities.cutoff_min`, `entities.cutoff_max` | 0.5, 6.0 | cells; each entity draws its cutoff log-uniformly between them |
| `entities.slack_max`, `entities.p_slack` | 2, 0.3 | largest slack band in training, and the share of crops that get one |
| `generator.widths`, `generator.blocks` | `[128]`, `[6]` | channels and FiLM blocks per level; `[128, 192]`, `[2, 4]` adds a half-resolution level |
| `generator.expand`, `generator.kernel`, `generator.film_hidden`, `generator.layer_scale` | 4, 7, 128, 0.1 | block shape |
| `critic.widths`, `critic.blocks`, `critic.expand` | `[128, 192]`, `[2, 2]`, 2 | the world critic |
| `critic.patch`, `critic.patch_width`, `critic.patch_blocks`, `critic.patch_hidden` | 8, 128, 3, 256 | the patch critic (patch side in cells) |
| `critic.patches`, `critic.refs` | 4, 4 | patches judged and reference patches per item |
| `critic.sees` | `latent` | what both critics judge, real and generated alike: `latent` (the whole latent) or `detail` (the band G writes, z - L z with the item's entities; the coarse layout is hidden from them) |
| `semantic.steps`, `semantic.batch` | 50000, 16 | training length and crops per step |
| `semantic.lr_g`, `semantic.lr_c`, `semantic.beta1`, `semantic.beta2` | 2e-4, 2e-4, 0, 0.99 | Adam for G and the critics |
| `semantic.grad_clip` | 10 | gradient norm clip |
| `semantic.w_rec`, `w_world`, `w_patch`, `w_code`, `w_temporal` | 10, 1, 1, 1, 1 | loss weights (README, How it learns) |
| `semantic.mismatch` | 0.5 | weight of "real latent, wrong world" for the world critic |
| `semantic.r1_gamma`, `semantic.r1_every` | 1, 16 | lazy R1 penalty |
| `semantic.ema` | 0.999 | moving average of G, used for evaluation and inference |
| `semantic.aug_p`, `aug_target`, `aug_speed`, `aug_every` | 0.2, 0.6, 0.01, 4 | adaptive augmentation of what the critics see |
| `semantic.aug_shift`, `semantic.aug_cutout` | 2, 4 | cells |
| `semantic.content_video_ratio`, `semantic.target_art_ratio` | 0.5, 0.8 | where content and worlds come from |
| `semantic.log_every`, `eval_every`, `sample_every`, `ckpt_every` | 10, 500, 1000, 1000 | steps |
| `semantic.val_items` | 8 | held-out crops for numbers and pictures (3 held-out worlds) |
| `semantic.gate_rec`, `gate_world_effect`, `gate_moved`, `gate_drift` | 0.7, 0.05, 0.2, 0.15 | the dashboard's pass gates |

## Stylising: `stylize.py`

```bash
uv run scripts/stylize.py --video clip.avi --style forest.jpg
uv run scripts/stylize.py --image street.jpg --style medieval.jpg --cutoff-fraction 0.05 0.1 0.25
uv run scripts/stylize.py --video clip.avi --style a.jpg b.jpg c.jpg            # one world from three images
uv run scripts/stylize.py --video clip.avi --style forest.jpg --slack 2 --background-fraction 0.3
uv run scripts/stylize.py --video clip.avi --style forest.jpg --frame-size 480 --colour 0.5
```

It writes, in `--out`, one result per cutoff fraction (`INPUT__STYLE__cF.avi`, or `.png` for an
image), a contact sheet (`INPUT__STYLE__sheet.png`: the reference, then for four frames the input,
its entities and each result) and `INPUT__STYLE__scores.json` (entities, background, cutoffs, timing,
settings, and v0.1's flicker score for video). Every default comes from the `[stylize]` section of
`--config`.

| Option | Default | What it does |
|---|---|---|
| `--video PATH` / `--image PATH` | | the input (one of the two) |
| `--style PATH ...` | | one or more references; together they pick the world |
| `--ckpt PATH` | `checkpoints/semantic.pt` | written by `train.py semantic` |
| `--out DIR` | `outputs` | where the results go |
| `--config PATH` | `configs/semantic.toml` | its `[stylize]` section gives the defaults below |
| `--set KEY=VALUE` | | override a config value |
| `--cutoff-fraction F ...` | 0.1 | each entity keeps its structure coarser than F x its thickness; several values = one result each. 0.05 keeps parts, 0.25 only the outline |
| `--background-fraction F` | -1 | the same for the background; below 0 = `--cutoff-fraction` |
| `--cutoff-min CELLS`, `--cutoff-max CELLS` | 0.5, 8 | bounds of every cutoff (a cell is 8 pixels) |
| `--slack CELLS` | 0 | cells an outline may move; 0 = exact outlines |
| `--strength S` | 1.0 | 0 = the input after the shift, 1 = the generator's full result |
| `--no-shift` | shift | skip the closed-form channel shift to the world |
| `--colour B` | 0 | Lab colour finish toward the first reference (0 off, 1 full) |
| `--style-size PX` | 256 | short side the references are encoded at |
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
`cutoff_max`, `slack`, `strength`, `shift`, `colour`, `style_size`, `entities`, `max_entities`,
`min_cells`, `border` (1: the padding ring left out of the trees), `window`, `overlap`, `walk_steps`,
`temporal`, `frame_size`, `max_frames`, `workers`.

## Tests

```bash
uv run pytest                                 # about a minute: synthetic data, random weights, no download
uv run pytest tests/test_world.py -x          # one file while fixing
```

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
| `stwm/world.py` | the zero-weight parts: world code, shift, per-entity low-pass, outlines, projection, random training entities |
| `stwm/generator.py` | G |
| `stwm/critics.py` | the world critic and the patch critic |
| `stwm/augment.py` | adaptive augmentation for the critics |
| `stwm/latents.py` | the latent cache and the crop sampler |
| `stwm/semantic.py` | the training stage, its dashboard metrics and gates |
| `stwm/tracking.py` | MLflow: the settings, and the mirror of each stage's dashboard run |
| `stwm/pipeline.py` | inference |
| `stwm/config.py` | the config sections |
| `configs/` | `semantic.toml` (the defaults), `smoke.toml` (the plumbing check), `mlflow.yaml` (MLflow tracking) |
| `docs/` | this guide, [mlflow-usage.md](mlflow-usage.md), [open-problems.md](open-problems.md) |
| `scripts/` | `train.py`, `stylize.py` |
| `tests/` | the test suite |
