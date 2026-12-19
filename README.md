# Semantic STWM v1.1: turning each object into its analogue in another world

**Give a clip and a reference image that picks a world (a forest, a medieval town, a cyberpunk city).
Every object of the clip keeps its place, its size and its outline, and a small convolutional
generator redraws what is inside it as something that belongs to that world: a street lamp in a
forest becomes a tree, a car in a medieval world becomes a carriage. No labels, no pairs, no
attention, no diffusion: one forward pass per frame on a CPU.**

The closed-form way to move a clip toward a painting is an affine map of its latent features
(Gaussian optimal transport), one for the whole clip or one per entity. An affine map can change
colour, contrast and texture energy, but not what a thing *is*: the output's covariance at any offset
is the input's, transformed the same way everywhere, so a lamp stays a lamp painted in the forest's
colours. Semantic STWM keeps a frozen encoder and a trained decoder and puts a learned step between
them, one that can invent content. Version 1.0 was trained once on real data and failed (see
[the first training run](#the-first-training-run)). **Version 1.1 corrects its objective**: the
generator samples the detail it invents instead of averaging it, one critic judges only that detail,
the critic's push on the generator is tied to the size of the generator's own target, and every gate
is one a perfect generator can pass. After 1,500 steps on real data, side by side with 1.0, it is the
first version whose detail lines up with the image's own (it passes the fit gate that 1.0 failed by
far). That is not a full training: the numbers below are its size, its cost and its first steps, not
its final quality.

This page explains what the model does, why each part is built the way it is, what it costs, and what
was tested. The commands live in the [usage guide](docs/usage.md); the problems still open, with their
evidence, are in [docs/open-problems.md](docs/open-problems.md).

**Contents:** [The problem](#the-problem) · [Original ideas](#original-ideas) ·
[How it works](#how-it-works) · [How it learns](#how-it-learns) ·
[The model in numbers](#the-model-in-numbers) · [Data](#data) · [Resolution](#resolution) ·
[The first training run](#the-first-training-run) · [Version 1.1](#version-11-what-the-first-run-taught) ·
[What is not done yet](#what-is-not-done-yet) · [What is in this repository](#what-is-in-this-repository) ·
[References](#references) · [How it was tested](#how-it-was-tested)

## The problem

"Turn the lamp into a tree" is two questions at once. *Where* the object is and how big it is must
survive; *what* it is must come from the reference's world, which never shows a lamp. The second
part is a prior over objects given a world, p(object | world), and nothing closed-form provides it:
it has to be learned from images in which objects and worlds occur together, without labels.

Three constraints shape the answer:

* The reference only picks a world. It does not have to contain the analogue object; the model has
  to imagine it.
* No attention, no transformers, no diffusion denoising. Convolutions and closed-form steps only.
* A desktop CPU and a few GB of RAM, for training and for inference.

The way through is to **destroy, then regenerate**: remove from each object the detail that says
what it is, keep the coarse structure that says where it is and how it is shaped, and let a
generator conditioned on the world fill the removed detail back in. How much is removed is the knob
between "same object, new style" and "new object, same silhouette".

## Original ideas

These are this project's own, and untested until the model is trained and measured:

* **Destroy-then-regenerate per entity, in latent space.** A low-pass inside each entity's soft mask
  (normalised convolution) removes the object's identity but keeps its outline exactly; the
  generator writes only the bands above the cutoff.
* **The cutoff scales with each object.** One cutoff per entity, a fraction of its thickness:
  about 1/20 of the width keeps parts (car → carriage), about 1/4 keeps only the outline
  (lamp → tree). The background is an entity of its own with its own fraction.
* **Move the mean first.** The high-pass I − L has zero response at frequency 0, so the generator
  cannot change an entity's mean at all; a closed-form channel shift (AdaIN, the diagonal case of
  Gaussian optimal transport) moves the means to the world before the low-pass.
* **Shape exactness as a projection.** The output is s + g − fixed · L g: on cells marked fixed
  the generator's coarse bands are projected away, in a slack band around outlines they are not, so
  the outline may move by a set number of cells. Both are inference settings.
* **An orderless world code.** The reference enters only as the mean and log standard deviation of
  each latent channel (384 numbers), through FiLM: it can say what kind of world, never where things
  are, so the layout can only come from the clip.
* **One critic, two views.** The critic judges only the detail G writes, with the kept bands as a
  condition shared by real and fake, so it cannot win on layout. Shown the kept bands, it asks whether
  the detail fits this shape (its hardest negative is true detail from elsewhere in the same image);
  with them hidden, it asks whether the detail belongs to the target world, which G can only learn from
  the world code.
* **Gates a perfect generator can pass.** Detail finer than a coarse cutoff is not decided by the kept
  bands, so even a perfect sampler of it rebuilds the true detail with about √2 times the error of
  writing nothing. Each gate is checked against an oracle and against G at initialisation in the tests.
* **The noise decides once per clip.** G takes a noise input, drawn once per clip from a seed and
  carried along the optical flow, so a still part of the scene keeps the detail it was given.

## How it works

At inference, for a clip and one or more reference images:

1. **Encode.** The frozen encoder (ConvNeXt-V2 Tiny, FCMAE weights, stages 0-1) turns every frame
   into 192 channels at 1/8 resolution, standardised with the decoder checkpoint's statistics. The
   references are encoded the same way at every training scale and coded the way training codes
   them: 16 × 16-cell crops at half stride, averaged into one world code w.
2. **Entities.** A Ward merge tree over windows of 16 frames (cells joined to their neighbours and,
   along the optical flow, to the next frame), cut at its most persistent level, ids linked from
   window to window, then softened by a random walk and averaged along the flow (`stwm_utils.tree`
   and `stwm_utils.memberships`). The windows' trees do not depend on each other, so
   `workers` processes can build them at once; the linking stays in order, so the labels are the
   same for any number of workers. The **background** is the entity that holds most of the frame's
   border over the clip.
3. **Cutoffs.** Each entity's thickness is twice its largest distance to another entity or to the
   frame edge, the median over the frames where it appears. Its cutoff is `cutoff_fraction` times
   that (the background uses `background_fraction`), clamped to the range G was trained on (0.5-8
   cells, saved in the checkpoint; asking for more raises a warning). One number per entity per clip,
   so the cutoff cannot flicker.
4. **Shift.** Each channel of the clip is moved from the clip's mean and spread to the world's (one
   set of statistics per clip).
5. **Keep the coarse bands.** Per entity, a normalised convolution: L z = Σ_k m_k (g_k ∗ (m_k z)) /
   (g_k ∗ m_k), with m_k the entity's soft mask and g_k a Gaussian of its cutoff. Each entity is
   averaged only with itself, so the outline does not melt into the background. The Gaussian is
   separable, so it is applied as two small matrix products (along the rows, then the columns) on
   the masked latents and the mask together, one entity at a time: the memory does not grow with
   the number of entities.
6. **Generate.** G reads the kept bands, three guide maps (log cutoff, outlines, fixed cells), the
   world code and 8 channels of noise, and writes g. The noise is drawn once per clip from `seed` and
   carried from frame to frame along the backward optical flow. The projection keeps G's coarse
   bands out of the fixed cells; `slack` frees a band of cells around each outline; `strength` blends
   from the shifted input (0) to the full result (1).
7. **Decode.** The causal decoder D, frame by frame; an optional Lab colour finish toward the first
   reference.

Every hard decision (the tree cuts, the background, the cutoffs, the noise) is taken once per window
or once per clip; what changes from frame to frame (memberships) is soft. Downsampling in G and in
the critic is blurred first.

**The generator G** is a stack of ConvNeXt blocks (7 × 7 depthwise convolution, LayerNorm, pointwise
MLP) whose normalised features are scaled and shifted by the world code (FiLM). Its input is the
kept bands, the guide maps and the noise. Its head is initialised to zero, so at step 0 it writes
nothing and the output is exactly the kept bands. It can
have several resolution levels joined by blurred stride-2 steps and bilinear upsampling with skips;
the default has one level of 6 blocks at width 128, whose receptive field (37 cells, 296 pixels)
covers a whole 128-pixel training crop.

## How it learns

Training never sees a label or a pair. Each item takes a content crop z of one image or video frame,
its own world code (from a crop of the same image taken away from z, so the code never sees the
cells G must rebuild), random soft entities with random cutoffs (smooth noise through a softmax, so
G learns the projection for any shape), two noise draws, and a target world (another image and its
code). G writes two samples in the content's own world and one in the target world. The terms:

| Term | What it asks | Why |
|---|---|---|
| Anchor (weight 5) | with its own world code, the closer of G's two samples must restore the detail the low-pass removed | the only term with a target. Only the closer sample is pulled (IMLE), so where the kept bands do not decide the detail G may spread its samples instead of averaging them into a blur |
| Fit (1 × a) | the critic, shown the kept bands, must take G's first sample for the image's real detail | real and fake share the kept bands, so the critic judges the detail, not the layout |
| World (1 × a) | the critic, with the kept bands hidden, must take G's detail for the content moved to the target world for real detail of that world | with the bands hidden the world can only come from the code, so G must read it |
| Code recovery (1) | the output's channel spreads must match the target world code's | the mean half holds by construction; this checks the other half |
| Temporal (1) | between two neighbouring frames, what changes in the output, motion aside, is what changed in the input | video steadiness, along DIS optical flow measured once at latent resolution, with the noise carried along the same flow |

**The balance a.** The two critic terms share one weight a, set at every step so that their gradient
at G's last layer is half the anchor's (the adaptive weight of VQGAN, Esser et al., 2021). With fixed
weights the critic's gradient on G was about 20 times the anchor's after 1,500 steps, and G learned
what the critic liked instead of what the image held: its detail's alignment with the true detail
was 0.07, against 0.42 with no critic at all. Tied to the anchor, the critic still shapes the
detail's distribution and its world, but cannot outvote the target. It costs one more backward pass
through the critic, about 9% of a step.

**The critic** C(s, d, w) is one projection critic: its input is the kept bands s (zeros when they
are hidden), a detail d and the guide maps, and the world code enters as an inner product with its
features. Shown the kept bands, its real example is the content's true detail and its negatives are
G's first sample and true detail from another place in the same image (at least 2 cells away): the
right world and texture in the wrong place, which it can only reject by checking the fit. With the
bands hidden, its real example is the detail of a crop of the target image under the content's
entities, its negatives G's detail for the content and the content's own true detail with the target
code, counted only when the two codes are farther apart than the batch median (two paintings often
have near-equal codes). It is trained with the non-saturating loss and a lazy R1 penalty (every 16
steps, on the detail of both real examples), and sees augmented inputs (shifts and cutouts only, with
an adaptive probability, as ADA): colour jitter would change the world, and flips are not safe
because the encoder's channels are not mirror-symmetric. G's weights are also averaged (decay 0.999,
warmed up as (1 + t)/(10 + t) so that a short run is judged on recent weights); the average is what
inference uses. Every step draws its random numbers from (seed, step), so a resumed
run repeats the uninterrupted one exactly.

Because the encoder is frozen, every image and every kept video frame is encoded once, at two
scales (128 and 176 pixels on the short side), and cached as float16 latents with their flows; the
training loop never runs the encoder. Crops are taken straight from the cache.

**In MLflow**, whose web UI is the training dashboard, the stage is one run. It logs every loss, the
critic's logits on each kind of real, generated and negative example, the augmentation probability,
and six held-out gates, evaluated on the averaged G with fixed noise on 64 held-out crops moved into
three held-out worlds. Each is set so that G at initialisation, which writes nothing, fails the
quality gates and passes the constraint gates, and an oracle that puts back the true detail passes
realism, fit and drift (it fails "moved gain" by design: it is the shift in disguise):

* **Realism**: the sliced Wasserstein distance from G's detail to the true detail, over the same
  distance with no detail, below 0.5. It judges the distribution of the detail, not where it lands.
* **Fit**: the closer sample's rebuild error over the error of writing nothing, with every cutoff
  at 1 cell, below 0.9. At a fine cutoff the kept bands decide most of the detail; at coarse ones no
  generator can rebuild it (the √2 bound below).
* **World effect**: how much G's detail changes between worlds, above 0.05.
* **Moved gain**: how much closer the output is to the target world than the shift alone brings it,
  above 0.
* **Drift ratio**: how far G's detail moves the kept bands, over how far the content's own true
  detail moves them, below 1.2 (a low-pass is not a projection, so real detail moves them too).
* **Flicker**: on held-out video, the output's change between frames over the input's, motion
  aside, below 1.3.

A picture every 1,000 steps shows held-out crops, their random entities, two samples in their own
world, and the content moved into three held-out worlds. The run also holds the config as params,
the gates as tags, the git commit, the machine's CPU and memory, the final checkpoint, and a
description that explains the stage, its gates and what each metric means. MLflow keeps every run of
every machine in one searchable store, so runs with different settings can be compared side by side
and a checkpoint can be fetched by its numbers. Tracking leaves training bit-identical and costs
about 0.1% of a step's time and 190 MB of RAM; the [MLflow guide](docs/mlflow-usage.md) has the
details.

## The model in numbers

| Component | Role | Parameters | Weights | Learns from data? |
|---|---|---:|---:|---|
| **E**, encoder | frames and references → 192 channels at 1/8 | 1,241,088 | 4.7 MB | no: frozen open weights |
| **D**, decoder | latents → frames, causal | 1,267,459 | 4.8 MB | yes, its own stage, trained once before G |
| World code, shift, low-pass, projection | the closed-form steps | 0 | | no |
| Entities, cutoffs, memberships | Ward trees, optical flow, random walk | 0 | | no |
| **G**, generator | writes the bands above each cutoff, from noise | 1,129,536 | 4.5 MB | **yes**, this stage |
| C, critic | training only | 609,537 | 2.4 MB | yes, discarded after training |
| **At inference** | E + D + G | **3.64 M** | **14 MB** | 2.40 M trained |

A deeper G for larger crops (levels of widths 128 and 192 with 2 and 4 blocks) has 2,112,128
parameters and a receptive field of 65 cells.

**Cost, measured** on a 4-core cloud CPU (Intel Xeon at 2.3 GHz), with the real encoder and a
decoder trained on real data:

* Training, PyTorch 2.16, MLflow on, 22 DAVIS videos and 200 paintings: 0.88 s per step of 16 crops
  at 128 pixels (18.1 crops per second, median of steps 1,000 to 1,499), 2.9 GB peak RAM. Version
  1.0 ran the same configuration side by side at 0.66 s per step and 2.5 GB: version 1.1 runs G four
  times per item instead of three (two samples, the swap, the next frame), its critic judges six
  inputs per item instead of three, and the balance needs one more backward pass through the
  critic, while the patch critic is gone. The default 50,000 steps would take about 12 hours on this
  machine; measure the time per step on yours over the first 100 steps.
  Building the latent cache for 10 videos (60 kept frames each) and 37 paintings at both scales took
  27 s.
* Inference (measured with version 1.0, PyTorch 2.15; version 1.1 adds 1,024 weights to G's stem
  and one warp of the noise per frame) at 480p (first 32 frames of DAVIS paragliding): 1.36 s per
  frame (encoding 0.27, entities 0.68, generator and decoder 0.41), 2.7 GB peak RAM. With 4 workers for the entity trees: 1.06 s
  per frame (entities 0.38), and each worker holds one window's tree, about 0.8 GB more. At the
  default size (176 pixels, the largest training scale): 0.14 s per frame, 1.2 GB.
* Working memory at 480p, 8 frames at a time: G +0.38 GB; the per-entity low-pass +0.28 GB, the
  same for 5 entities or 12.

## Data

Content comes from video (DAVIS 2017 clips) and from art; worlds come mostly from art
(80% of target worlds by default). The art: `scripts/get_paintings.py --categories`
fills `datasets/train/styles/<category>/` with open-access images in 15 categories (medieval, renaissance,
baroque, romanticism, ukiyo-e, impressionism, post-impressionism, art nouveau, modernism,
surrealism, retro, sixties, eighties, retro-futurism, cyberpunk), 300 each by default. Older art
comes from the Art Institute of Chicago and the Cleveland Museum of Art (CC0); museums hold almost
nothing public domain made after about 1930, so the modern categories come from Openverse,
restricted by default to CC0 and the public domain mark. Every image is kept once across all
categories, the test styles (`datasets/test/styles`) are excluded, and each folder's SOURCES.csv records source,
licence, landing page and attribution. Categories are sampled equally often in training, so a small
one is not drowned by a large one. The 600 Art Institute paintings the downloader fetches without
categories (`datasets/train/styles/aic`) are one more category.

## Resolution

Resolution lives in three settings: the training crop (`data.crop`, 128 pixels), the scales the
cache is built at (`latents.scales`, 128 and 176), and the size inference runs at
(`stylize.frame_size`, by default the largest training scale). Everything else is fully
convolutional and works at any size. To train for larger video, raise the three together and give G
another level (for example widths 128 and 192 with 2 and 4 blocks), so its receptive field grows
with the frame; the cutoffs already follow each object's size in cells.

## The first training run

The default configuration (80 DAVIS videos, 948 paintings in 2 categories, seed 0) ran 23,740 of
its 50,000 steps on a 4-core laptop CPU (Intel i5-1035G1) before it was stopped. It failed:

* **The critics won.** From step 250 on, the augmentation probability sat at its cap of 0.8, the
  world critic's logit on generated latents fell from -3.7 (step 2,000) to -9.4 (step 22,000) and
  G's gradient norm rose from 24 to 110, so the generator loss rose from 14 to 26 while the rebuild
  and code terms fell. On held-out data the rebuild ratio was 1.24 (worse than writing nothing),
  the drift 0.56, and the output sat farther from the target world than the shift alone (0.34 of
  the distance closed against 0.37). In the pictures, content turned into texture.
* **Our reading:** the coarse bands of a generated latent are the content's, fixed by design, and a
  critic that sees them can tell generated from real by layout alone; G's only answer is to write
  detail loud enough to drown the layout. Untested beyond the probes below.
* **The training slowed from 12 to 5 crops per second** as subnormal floats built up. Flushing them
  to zero (`run.flush_denormal`) restored 12.6 crops per second, resumed from the step-23,000
  checkpoint, with every logged loss of 80 steps bit-identical; it is on in `configs/semantic.toml`.

Probes from scratch, seed 0, against the same run's first steps (one seed each: indications, not
findings):

| | baseline | R1 γ = 10 | critics see detail only |
|---|---|---|---|
| augmentation probability, steps 400-499 | 0.80 (cap) | 0.80 (cap) | 0.67 |
| critic logit on generated, steps 400-499 | -6.8 | -6.3 | -3.0 |
| G's gradient norm, steps 400-499 | 66 | 78 | 22 |
| critic logit on generated, steps 1,250-1,499 | -5.0 | not run | -2.3 |
| G's gradient norm, steps 1,250-1,499 | 54 | not run | 16 |
| held-out at step 1,500: rebuild ratio, drift, distance closed | 1.03, 0.18, -0.26 | not run | 1.02, 0.14, -0.22 |

A stronger R1 penalty changed nothing (it smooths the world critic only). Showing the critics only
the detail band kept them from running away (ADA's r came back to its 0.6 target by step 1,500),
but the held-out rebuild ratio still rose above 1, and by step 1,500 the pictures were as blurry
and striped as the baseline's. It is one seed over 1,500 steps. Version 1.1 builds on it: its critic
sees only the detail, with the kept bands as a condition.

## Version 1.1: what the first run taught

The first run's code followed its design; the faults were in the objective. Each change of version
1.1 answers one measured fault:

* **The critic won on layout.** A small classifier that sees only the coarse bands told a real crop
  of the target world from the content moved into it 73% of the time on held-out crops (chance 50%).
  The coarse bands are the content's by design, so a critic that sees them wins without judging the
  detail. Now the critic sees only the detail, with the kept bands as a condition that real and
  generated examples share.
* **No generator could pass the rebuild gate.** For a generated detail of loudness ℓ (its size over
  the true detail's) and alignment ρ (their cosine), the squared rebuild ratio is 1 + ℓ² − 2ρℓ. A
  perfect sampler of detail the kept bands do not decide is uncorrelated with the true detail
  (ρ ≈ 0, ℓ ≈ 1) and scores about √2: writing another crop's true detail measured 1.46. The gate asked
  for 0.7 at every cutoff. Now the rebuild is judged only at a 1-cell cutoff, where the kept bands
  decide most of the detail, and realism is judged on distributions.
* **L1 averages what it cannot predict.** A generator without noise writes one answer per input,
  and under an L1 loss that answer is the conditional median: a blur where the detail is uncertain,
  which the critic then fights. The first run ended writing at 84% of real loudness with alignment
  0.12: plausible texture in the wrong place. Now G takes noise and only the closer of two samples is
  pulled toward the truth (IMLE), so it can sample instead of average.
* **Inside one world the code is redundant.** With an image's own world, its kept bands already
  carry the world's statistics, so G could ignore the code. The critic's second view hides the kept
  bands, so the world can only come from the code.
* **The critic outvoted the anchor.** With the critic looking only at the detail, training was
  balanced but G still wrote texture that did not line up with the image (alignment 0.07 after 1,500
  steps). The same 1,500 steps with no critic at all reached 0.42 and passed the fit gate: G could
  learn the detail, the critic's gradient (about 20 times the anchor's) kept it from doing so. Now
  the critic terms are re-weighted at every step so that their gradient at G's last layer is half
  the anchor's.
* **The rest:** the reference was coded whole at 256 pixels while training coded 128-pixel crops;
  inference asked for cutoffs up to 8 cells that training never drew (now trained to 8, and inference
  keeps to the trained range unless told otherwise);
  two gates were broken (the "moved" gate passed on the shift alone at step 0, the drift gate sat
  below what real detail gives); 8 held-out crops were too few to rank runs (now 64); a resumed run
  was not the run it resumed (now exact).

**1,500 steps of each, side by side** on the same 4-core cloud CPU, data (22 DAVIS videos, 200
paintings in 2 categories), decoder and seed, all measured on one held-out set (64 crops, 3 worlds,
cutoffs 0.5-6) with version 1.1's numbers, on G's own weights. The runs: version 1.0; version 1.1
with fixed critic weights; the same with no critic (anchor, code recovery and temporal terms only);
and version 1.1 as it is now, with the critic tied to the anchor.

| | gate | v1.0 | fixed weights | no critic | v1.1 |
|---|---|---|---|---|---|
| Realism | below 0.5 | 0.28 | 0.28 | 0.47 | 0.40 |
| Fit (1-cell cutoff) | below 0.9 | 1.32 | 1.23 | 0.84 | 0.85 |
| Alignment ρ, loudness ℓ (cutoffs 0.5-6) | | 0.02, 0.81 | 0.07, 0.74 | 0.42, 0.56 | 0.42, 0.61 |
| Spread between two samples | | 0 | 0.81 | 0.08 | 0.19 |
| World effect | above 0.05 | 0.30 | 0.61 | 0.45 | 0.40 |
| Moved gain | above 0 | −0.15 | −0.19 | −0.22 | −0.09 |
| Drift ratio | below 1.2 | 0.75 | 0.72 | 1.18 | 1.21 |
| Flicker | below 1.3 | 0.71 | 0.57 | 0.57 | 0.66 |
| G's gradient norm, steps 1,250-1,499 | | 36 | 21 | 1.1 | 1.1 |
| Augmentation probability, same steps | | 0.80 (its cap) | 0.00 | | 0.80 (its cap) |

Per cutoff, the tied version's alignment is 0.76 at half a cell, 0.54 at 1 cell, 0.39 at 2, 0.28 at
4 and 0.23 at 6, the same as with no critic, against 0.05 to 0.07 everywhere for fixed weights: the
finer the cutoff, the more the kept bands decide the detail, as the √2 bound says. Realism, moved
gain and spread are a little better with the tied critic than with none, which is the critic's job;
with one seed and 64 crops, differences of a few hundredths are within noise. Realism alone is not
enough: version 1.0 passes it with detail that points nowhere (alignment 0.02).

What is still wrong after 1,500 steps: the output is not yet closer to the target world than the
shift alone takes it (moved gain −0.09, rising from −0.76 at step 0), and G's detail moves the kept
bands slightly more than real detail would (drift ratio 1.21, over the 1.2 line and rising). The
critic now wins its own game (augmentation at its cap, its logit on G's detail near −14); its say
over G is bounded, but whether a critic that sure still teaches realism late in a run is open. Its
best-of-two samples differ less than they could (spread 0.19). With the warm-up, G's moving average
gives the same numbers as G within 0.03; without it, at 1,500 steps the average still held 22% of
the initial weights. In the pictures the content's shapes survive in every world; the detail is
still soft. One seed, 3% of a full run: indications, not findings.

## What is not done yet

* **A successful training run.** Version 1.1 has run 1,500 steps (above), not a full run: whether G
  learns analogues, rather than texture, is still the open research question; the gates above are
  how it will be judged, and after 1,500 steps moved gain and drift are the two it does not pass. Every
  problem the first run left open, with its evidence and the experiment that would settle it, is in
  [docs/open-problems.md](docs/open-problems.md).
* **The art set.** The downloader is tested against a fake server only: the museum and Openverse
  APIs were not reachable from the test environment. Openverse allows anonymous clients about 200
  searches a day, so filling the modern categories may take more than one run.
* **Baselines.** Closed-form Gaussian transport in latent space (one affine map per clip, and one
  per entity) on the same clips and worlds, and the shift alone (`strength 0`), are the baselines the trained G has to beat, with two seeds or more.
* **Speed.** The entity tree is still the slowest step at 480p, about half the time with one
  worker: scikit-learn's Ward runs a Python loop over every merge (about 97,000 for a 16-frame
  window at 480p), and over 40% of that time goes into comparing NumPy numbers in its heap. A rewrite in plain
  Python with Python numbers in the heap was measured no faster (8.2 s against 9.2 s for one window),
  so only compiled code would remove it.

## What is in this repository

Everything the model needs to train and run is here; nothing is read from outside the folder.
[`stwm/`](stwm) is the semantic part: the world code, the low-pass and the projection, the
generator, the critic, the latent cache, the semantic stage and the inference pipeline.
[`stwm_utils/`](stwm_utils) holds the parts the semantic step builds on: the encoder, the decoder
and its training stage, data reading, optical flow, metrics, the entity tree and the soft
memberships, and the MLflow tracking every stage writes to. [`scripts/`](scripts) trains, stylises
and downloads the two datasets (DAVIS clips and the art). Data, checkpoints, caches and the MLflow
store stay in `datasets/`, `checkpoints/`, `cache/`, `mlflow.db` and `mlruns/`, none of them in git.

## References

* Huang and Belongie, 2017. Arbitrary style transfer in real-time with adaptive instance
  normalization (AdaIN).
* Knutsson and Westin, 1993. Normalized and differential convolution.
* Perez et al., 2018. FiLM: visual reasoning with a general conditioning layer.
* Miyato and Koyama, 2018. cGANs with projection discriminator.
* Huang et al., 2018. Multimodal unsupervised image-to-image translation (MUNIT).
* Park et al., 2020. Swapping autoencoder for deep image manipulation (version 1.0's patch critic).
* Reed et al., 2016. Generative adversarial text to image synthesis (mismatched pairs).
* Zhang et al., 2018. StackGAN++ (conditional and unconditional critic terms).
* Li and Malik, 2018. Implicit maximum likelihood estimation; Li, Zhang and Malik, 2019. Diverse
  image synthesis from semantic layouts via conditional IMLE (the best-of-samples anchor).
* Esser, Rombach and Ommer, 2021. Taming transformers for high-resolution image synthesis (the
  adaptive weight that ties the critic's push to the anchor's).
* Chang et al., 2024. How I warped your noise: a temporally-correlated noise prior for diffusion
  models (noise carried along the flow).
* Mescheder et al., 2018. Which training methods for GANs do actually converge? (R1.)
* Karras et al., 2020. Analyzing and improving the image quality of StyleGAN (lazy regularisation);
  Training generative adversarial networks with limited data (ADA).
* Zhao et al., 2020. Differentiable augmentation for data-efficient GAN training.
* Liu et al., 2022, and Woo et al., 2023. ConvNeXt; ConvNeXt V2 (FCMAE).
* Zhang, 2019. Making convolutional networks shift-invariant again (blurred downsampling).
* Ward, 1963. Hierarchical grouping to optimize an objective function.
* Kroeger et al., 2016. Fast optical flow using dense inverse search (DIS).

## Licences

The encoder's weights (ConvNeXt-V2 FCMAE, from timm) are CC BY-NC 4.0, so a model built on them is
for non-commercial use. DAVIS is for research use. Art Institute of Chicago and Cleveland Museum of
Art images are CC0. Openverse images carry their own licence, CC0 or the public domain mark by
default; any wider licence chosen with `--licenses` needs the attribution recorded in SOURCES.csv.

## How it was tested

* **Unit tests with known answers** (93 tests, synthetic data, random weights, about a minute): the world
  code is each channel's mean and log spread; the shift lands exactly on the target code; the
  low-pass keeps constants, does not leak across entities and removes detail finer than the cutoff;
  the projection returns the kept bands when G writes nothing, cannot change an entity's mean, and
  writes everything in the slack band; outlines of two halves are where they should be and move
  little when masks move little; the generator writes nothing at initialisation, ignores the code
  until FiLM learns, and its measured impulse response matches its stated receptive field; the
  latent cache is not recomputed, and its flow at latent resolution matches a known 8-pixel pan;
  gradients reach only the module being trained; G overfits one batch (rebuild error below 15% of the
  blur's); held-out numbers at initialisation are exactly realism 1, fit 1, world effect 0, drift 0;
  an entity's thickness and the background are found on known label maps; strength 0 without the
  shift decodes the input exactly; results are deterministic; worker processes give the same entity
  labels as one process, in order and with no more jobs handed out than workers.
* **Version 1.1's objective** (among those tests): two samples with different noise differ, and
  without noise G is the old deterministic one; on a toy with two equally likely answers the best
  of two samples learns both, where one sample would learn their average; the critic's gradient
  reaches only the critic in its step and only G in G's, in both views; the critic terms' adaptive
  weight gives their gradient exactly the set share of the anchor's, whatever their scale; every gate is failed or
  passed by G at initialisation as designed, an oracle that puts back the true detail passes
  realism, fit and drift and fails moved gain (it is the shift in disguise), and an oracle that writes another crop's true detail scores fit and rebuild
  between 1.3 and 1.5 (the √2 bound) with realism below 0.15; 3 + 3 resumed training steps give the
  same weights and augmentation state as 6 straight ones; the code crop lies away from the content
  crop; the world code of a reference is its crop code; inference keeps cutoffs to the trained
  range by default and warns when told to leave it, carries the noise along a pan, changes with the seed, and still runs a
  version 1.0 checkpoint, while training refuses to resume one.
* **MLflow tracking** (18 of those tests, on a throw-away SQLite store): MLflow holds every value the
  stages log, at the same steps; the gates, the config, the model sizes, the description, the
  pictures and the checkpoint arrive; on known inputs, a layer of 16 weights is logged as 16, a NaN
  is reported and not logged, and two logs 20 steps and 10 s apart give "2.00 steps/s, about 40 s
  left"; the system metrics arrive; both stages trained with MLflow on give weights bit-identical to the same
  run without it; a resumed stage continues the same MLflow run; a stage that fails or is stopped
  closes its run as FAILED or KILLED; a store that stops answering mid-run does not stop training; a
  store that cannot be reached stops the stage before it trains. Also checked by hand against a real
  `mlflow server` (pictures and checkpoints uploaded through it).
* **The smoke run** (procedural data, random encoder, both stages and a resume, about 10 s) and the
  scripts end to end on a synthetic clip.
* **Real weights, plumbing only**: the semantic stage for 40 steps with the real encoder and a trained
  decoder on 10 DAVIS training clips and 37 paintings, then stylisation of a held-out DAVIS clip at
  176 and 480 pixels. These gave the costs above; they say nothing about quality.
* **The speed-ups** (training 0.87 to 0.57 s per step; inference at 480p 1.49 to 1.36 s per frame,
  1.06 with 4 tree workers; same machine, medians of 3 to 5 runs) were checked against the code
  before them: every logged loss of the smoke run within 3e-5 relative, latents and losses of a
  fixed-seed training step within float32 rounding (2.4e-6 absolute), the same entity labels and memberships,
  and output frames equal except 0.002% of values that differ by one level (float32 rounding in the
  low-pass and in G's channels-last layout).
* **The first run's fixes** (critics' view, logging ADA's r, flushing subnormals) were
  checked against the code before them: with the defaults, all 98 logged values of the first 61
  steps of the real configuration are bit-identical to the original run's.
* **The general code** (`stwm_utils` and the downloaders) has 47 tests of its own, the downloaders
  against a fake server among them. When MLflow replaced the project's own dashboard, a golden
  master of both smoke stages and a stylisation, with MLflow on, gave the same metrics, gates,
  pictures and checkpoint files in MLflow, and the same weights of D and G, stylised frames and
  scores.

**To reproduce:** set up the repository, fill `datasets/train/styles` and `datasets/train/video`,
train the decoder (or reuse a decoder checkpoint), run the smoke config, then the semantic stage and stylisation, all as in
the [usage guide](docs/usage.md).
