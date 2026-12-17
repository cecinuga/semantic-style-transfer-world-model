# utils: what every STWM version shares

STWM (Style Transfer World Model) lives in this repository as one folder per version,
`style-transfer-world-model.v0.1`, `style-transfer-world-model.v0.2`,
`semantic-style-transfer-world-model.v1.0` and so on. Each version changes
one idea, usually how the style is moved in latent space, and keeps everything else. That everything
else lives here, once, as the Python package `stwm_utils`: a fix or a speed-up made here reaches
every version at the same time, and a decoder trained with one version works in the next.

Each version installs this folder as a local, editable dependency, next to the training dashboard
(`../training-dashboard`), so nothing has to be copied or published.

## What is inside

| Area | Modules | What they hold |
| --- | --- | --- |
| Models | `nn`, `encoders`, `decoder`, `dynamics`, `sigreg` | the frozen ConvNeXt-V2 FCMAE encoder and its alternatives, the latent standardisation, the causal decoder D (the only trained part), the optional next-latent predictor, the SIGReg regulariser of the JEPA fallback |
| Transfer | `transfer`, `colour` | closed-form optimal transport between Gaussians (with the noise-gain cap), streaming mean and covariance, the MKL colour finish in Lab |
| Data | `data`, `flow`, `hub` | reading, caching and sampling clips and paintings; DIS optical flow, warps and visibility; weights from the Hugging Face cache |
| Entities | `tree`, `memberships` | Ward merge trees over the latent grid and their cuts, entities linked across windows of frames, soft memberships (random walk, carried along the flow, guided filter) |
| Training | `config`, `training` | the shared config sections and loader; the decoder, dynamics and JEPA training stages with their dashboard pages |
| Scoring | `metrics`, `judges`, `baselines`, `evaluation`, `bench` | PSNR, SSIM, flicker, edges and colour scores; the benchmark's judges and baseline methods; the gate check and the Sintel benchmark harness that every version's scripts call |
| Scripts | `scripting`, `testing` | logging, the style-strength options and contact sheets for the command-line scripts; synthetic inputs with known answers for the tests |

The folder `scripts/` holds the dataset downloaders (DAVIS, the Art Institute of Chicago's paintings,
open-access art in categories from medieval to cyberpunk drawn from two museums and Openverse, MPI
Sintel, and BSDS500 with its human segmentations, for measuring how well a grouping matches what
people group). By default they write into the repository's [`datasets/`](../datasets/README.md) folder,
wherever they are run from, and every version reads its data from there: a dataset is downloaded once
and shared by all of them.

## What stays in a version

A version keeps only what makes it that version: its pipeline (how a clip is encoded, moved and
decoded), its own config sections, and thin command-line scripts that add its options to the shared
ones. Version 0.1's multi-band split and version 0.2's mixture transport are examples.

## Generalised on the way in

Some code had to change shape before it could be shared:

* **Optical flow** was written twice, once for the flicker score and once for the benchmark's
  warping error. It is now one module, which version 0.2 also uses to link entities across frames.
* **The transport** gained an optional cap on how much it can amplify small frame-to-frame changes
  (the noise gain). Without the cap the result is bit for bit the old one.
* **The entity tree and soft memberships** were written for version 0.2 and moved here when semantic
  STWM v1.0 started splitting frames into entities too. Version 0.2 imports them from here; its code and
  its outputs did not change.
* **The config loader** takes the config class to fill, so a version can add sections of its own.
* **The `.env` loader** takes the path of the version's own `.env` file instead of guessing it.
* **The evaluation and benchmark scripts** became functions that take the version's model and its
  options; a version's script is now a few lines.

Moving version 0.1 onto this package changed none of its outputs: the same clips stylised before and
after the move are byte-identical, and so is a short training run.

## Tests

The package has its own tests, in `tests/`, run with pytest from this folder. They use random
weights and synthetic clips only, so they download nothing and finish in seconds.
