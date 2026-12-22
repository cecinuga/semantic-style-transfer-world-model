# Semantic STWM v1.2: turning each object into its analogue in another world

**Give a clip and a reference image that picks a world (a forest, a medieval town, a cyberpunk city).
Every object of the clip keeps its place, its size and its outline, and what is inside it is redrawn
with the grain, the colours and the correlations of that world. The long-term goal is an analogue: a
street lamp in a forest becomes a tree. No labels, no pairs, no critic, no attention, no diffusion:
one loss, one small convolutional network, one forward pass per frame on a CPU.**

The closed-form way to move a clip toward a painting is an affine map of its latent features
(Gaussian optimal transport), one for the whole clip or one per entity. An affine map can change
colour, contrast and texture energy, but not what a thing *is*: the output's covariance at any offset
is the input's, transformed the same way everywhere, so a lamp stays a lamp painted in the forest's
colours. Semantic STWM keeps a frozen encoder and a trained decoder and puts a learned step between
them, one that can write new detail.

Versions 1.0 and 1.1 were trained at length on real data and failed at the transfer (their story, with
numbers, is in [past versions](docs/past-versions.md)). **Version 1.2 is a new objective and a new
output for the generator**: what a world looks like is not learned, it is taken from the reference by
a closed-form transport and a texture made of its own small pieces; the network learns only what a
shape implies; and the critic, the noise input and five weighted loss terms are replaced by one proper
scoring rule. After 5,000 steps, about half an hour on a 4-core CPU, it passes all seven gates on
held-out crops and on test images; version 1.1 fails five of the seven after 50,000. It does not turn
lamps into trees, and [what is missing for that](#what-is-not-done-yet) is spelled out below.

This page explains what the model does, why each part is built the way it is, what it costs, and what
was tested. The commands live in the [usage guide](docs/usage.md); the problems still open, with their
evidence, are in [docs/open-problems.md](docs/open-problems.md).

**Contents:** [The problem](#the-problem) · [Original ideas](#original-ideas) · [How it
works](#how-it-works) · [How it learns](#how-it-learns) · [The model in
numbers](#the-model-in-numbers) · [Data](#data) · [Resolution](#resolution) · [Version
1.2](#version-12-what-the-full-run-taught) · [What was tried and dropped](#what-was-tried-and-dropped)
· [What is not done yet](#what-is-not-done-yet) · [What is in this
repository](#what-is-in-this-repository) · [References](#references) · [How it was
tested](#how-it-was-tested)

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

These are this project's own combinations. The parts they are made of are known (the references say
which), and prior art for a combination may exist that we have not found:

* **The world sampled, the shape learned.** What a world looks like (its colours, how channels go
  together, its grain) can be read off the reference, so it is: a random texture made of 2 × 2-cell
  pieces of the reference, copied from random places to random places. The network predicts only what
  the shape decides, and how much of the texture to leave where the shape decides nothing. With zero
  trained weights this start already matched real detail of the target world better than version 1.1's
  trained generator.
* **One proper score instead of a critic, an anchor and a balance between them.** The generator's
  samples are scored against the image's own detail with an energy score, whose optimum is the true
  distribution: neither a blur nor a collapse pays, there is no game to lose, and the loss value is
  itself a progress bar.
* **Train inside worlds, transfer only at inference.** No loss ever looks at a transfer. It works
  because nothing that names the world is learned, so the learned part is the same task in every
  world. The gates measure whether that bet holds, on held-out worlds.
* **Destroy-then-regenerate per entity, in latent space.** A low-pass inside each entity's soft mask
  (normalised convolution) removes the object's identity but keeps its outline exactly; only the bands
  above the cutoff are written.
* **The cutoff scales with each object.** One cutoff per entity, a fraction of its thickness:
  about 1/20 of the width keeps parts (car → carriage), about 1/4 keeps only the outline
  (lamp → tree). The background is an entity of its own with its own fraction.
* **Shape exactness as a projection.** The output is s + g − fixed · L g: on cells marked fixed
  the generator's coarse bands are projected away, in a slack band around outlines they are not, so
  the outline may move by a set number of cells. Both are inference settings.
* **Gates with a scale of their own.** Each gate is stated between two reference lines measured on the
  same held-out crops, one that needs no training and one made of real detail, and the lines are
  logged beside it. A gate that a zero-weight formula passes says so.
* **The texture is decided once per clip.** It is drawn once from a seed and carried along the optical
  flow, so an object wears the same texture on every frame.

## How it works

At inference, for a clip and one or more reference images:

1. **Encode.** The frozen encoder (ConvNeXt-V2 Tiny, FCMAE weights, stages 0-1) turns every frame
   into 192 channels at 1/8 resolution, standardised with the decoder checkpoint's statistics. The
   references are encoded the same way at every training scale and read the way training reads them, in
   16 × 16-cell crops at half stride: their average mean and spread per channel is the world code w,
   their average channel correlation goes into step 4, and the crops themselves into step 6.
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
4. **Transport.** The clip is moved from its own statistics to the world's by Gaussian optimal
   transport: the affine map that takes one mean and covariance to another while moving every cell as
   little as possible, one matrix for the whole clip. The high-pass that follows has zero response at
   frequency 0, so nothing after this step could change an entity's mean: it has to happen first. The
   correlation measured on one crop is noisy (256 cells for 192 channels), so it is shrunk 20% toward
   the identity.
5. **Keep the coarse bands.** Per entity, a normalised convolution: L z = Σ_k m_k (g_k ∗ (m_k z)) /
   (g_k ∗ m_k), with m_k the entity's soft mask and g_k a Gaussian of its cutoff. Each entity is
   averaged only with itself, so the outline does not melt into the background. The Gaussian is
   separable, so it is applied as two small matrix products (along the rows, then the columns) on
   the masked latents and the mask together, one entity at a time: the memory does not grow with
   the number of entities.
6. **Fill.** Two things fill the bands above the cutoff. The first is a **world texture** t: the map is
   cut into tiles of 2 × 2 cells (16 pixels) and every tile is a copy of a random 2 × 2 piece of the
   reference's crops. Each cell is a real cell of that world, with its channels together as they were,
   and neighbours inside a piece are real neighbours; where the pieces stood, the layout, is gone. The
   second is the generator G, which reads the kept bands, three guide maps (log cutoff, outlines, fixed
   cells) and the world code, and writes two maps: the detail m this shape implies, and the share a of
   the texture to leave. The new detail is **m + a · (t − L t)**. The projection keeps its coarse
   bands out of the fixed cells; `slack` frees a band of cells around each outline; `strength` blends
   from the transported input (0) to the full result (1). The texture is drawn once per clip from
   `seed` and carried from frame to frame along the backward optical flow.
7. **Decode.** The causal decoder D, frame by frame; an optional Lab colour finish toward the first
   reference.

Every hard decision (the tree cuts, the background, the cutoffs, the texture) is taken once per window
or once per clip; what changes from frame to frame (memberships) is soft. Downsampling in G is blurred
first.

**The generator G** is a stack of ConvNeXt blocks (7 × 7 depthwise convolution, LayerNorm, pointwise
MLP) whose normalised features are scaled and shifted by the world code (FiLM). Its two outputs start
at m = 0 and a = 1, so at step 0 the output is the kept bands plus a full-strength texture of the
world: the best answer known without training, which G then improves. Two readings help. Where the
shape decides the detail completely, the best G can do is a = 0; where it decides nothing, m = 0 and
a = 1. And nothing random enters G: one pass gives m and a, and any number of samples differ only in t,
which is what makes the loss below cheap. G can have several resolution levels joined by blurred
stride-2 steps and bilinear upsampling with skips; the default has one level of 6 blocks at width 128,
whose receptive field (37 cells, 296 pixels) covers a whole 128-pixel training crop.

## How it learns

Training never sees a label, a pair or a transfer. One item is a content crop z of an image or video
frame, another crop of the same image as far from it as the image allows (it gives the world code and
the textures), and random soft entities with random cutoffs (smooth noise through a softmax, so G
learns the projection for any shape). The crop is low-passed, G predicts, and four textures give four
samples x₁ … x₄ of the image from one pass of G. There is one loss, the **energy score** of the
samples against the real latent z̃:

> ES = mean of |xⱼ − z̃|  −  ½ · mean of |xᵢ − xⱼ| over the pairs i ≠ j

The first half asks every sample to be close to the truth. The second half pays the samples for being
far from each other, and by exactly the amount that uncertainty costs in the first.

**Why this works, on one number.** Say the truth is a coin: +1 or −1, and the shape does not tell
which. A G that always answers 0 scores 1. A G that tosses its own coin pays 0 when right and 2 when
wrong, so 1 on average, but its samples also differ from each other by 1 on average, and it gets half
of that back: it scores ½. The honest gambler wins. That is the general theorem: the expected score of
a guess Q exceeds that of the truth P by exactly E|X − Y| − ½ E|X − X′| − ½ E|Y − Y′| ≥ 0, which is 0
only when Q = P (a *strictly proper* score). Compare the terms it replaces:

| | What its best G does | What we measured |
|---|---|---|
| L1 to one answer | the conditional median: quiet and blurred | version 1.1 ended at 64% of real loudness |
| the closer of two samples (IMLE) | spreads a little: the sample not picked gets no gradient | the spread fell to 0.04 over 50,000 steps |
| a critic | the true distribution, if the critic never wins | it won by step 250, in both versions |
| energy score | the true distribution | spread over error stays at 1.00, by itself |

The distance |a − b| is taken between patches of 1 × 1 and 3 × 3 cells over all channels, so the score
judges how channels go together and how neighbouring cells do. It is blind to anything larger than a
patch, and that is its price: a critic could in principle see more.

**What it means for a transfer.** Within a world, the best G is the true distribution of the detail
given the shape. The transfer asks the same G for kept bands of one image and the statistics of another
world. It was never trained for that, so it is measured at every evaluation: 64 held-out crops moved
into 8 held-out worlds.

Adam runs with a 500-step warm-up to a rate of 10⁻³ and a cosine decay to 5% of it. G's weights are
averaged (decay 0.999, warmed up as (1 + t)/(10 + t) so that a short run is judged on recent weights);
the average is what inference uses. Every step draws its random numbers from (seed, step), so a
resumed run repeats the uninterrupted one exactly. Because the encoder is frozen, every image and
every kept video frame is encoded once, at two scales (128 and 176 pixels on the short side), and
cached as float16 latents; the training loop never runs the encoder.

**In MLflow**, whose web UI is the training dashboard, the stage is one run, with the loss, the held-out
numbers, the reference lines they are read against, and seven gates:

* **Fits the shape**: the energy score at a 1-cell cutoff over the score of writing nothing, below
  0.6. An honest sampler that ignores the shape gets 1/√2 ≈ 0.71 (two independent draws are √2 times
  as far apart as one draw is from the mean: √2 − √2/2), so less than that has to come from reading
  the shape.
* **Samples, not averages** (calibration): the distance between two samples over the distance from a
  sample to the truth, between 0.8 and 1.25. A deterministic G gets 0, an honest sampler 1.
* **Realistic detail**: the energy distance between patches of G's detail and of real detail, over
  that of writing nothing, below 0.05.
* **Target world recognised**: G's detail for a target world is compared with real detail of all 8
  worlds; it must be nearest to its own more often than the detail of the plain channel shift is
  (chance is 1 in 8).
* **Reaches the target world**: where the output's cells sit between the channel shift alone (0) and
  real detail of the target crop on the same kept bands (1), above 0.5.
* **Keeps the shape**: how far G's detail moves the kept bands over how far the content's own detail
  does, below 1.2 (a low-pass is not a projection, so real detail moves them too).
* **Steady on video**: on held-out video, the output's change between frames over the input's, motion
  aside, below 1.3.

The transport alone, with the content's own detail, also passes the two world gates: they check that G
keeps the world while it writes new detail, not that the new detail means something. No gate measures
analogues. At the end of a run the same numbers are measured once on the test folders, which training
never reads. A picture every 1,000 steps shows held-out crops, their random entities, two samples in
their own world, and the content moved into three held-out worlds. The run also holds the config, the
git commit, the machine's CPU and memory, the final checkpoint and a description of every metric.
Tracking leaves training bit-identical and costs about 0.1% of a step's time and 190 MB of RAM; the
[MLflow guide](docs/mlflow-usage.md) has the details.

## The model in numbers

| Component | Role | Parameters | Weights | Learns from data? |
|---|---|---:|---:|---|
| **E**, encoder | frames and references → 192 channels at 1/8 | 1,241,088 | 4.7 MB | no: frozen open weights |
| **D**, decoder | latents → frames, causal | 1,267,459 | 4.8 MB | yes, its own stage, trained once before G |
| World code, transport, texture, low-pass, projection | the steps without weights | 0 | | no |
| Entities, cutoffs, memberships | Ward trees, optical flow, random walk | 0 | | no |
| **G**, generator | writes the detail the shape implies and the share of texture | 1,153,280 | 4.6 MB | **yes**, this stage |
| **At inference** | E + D + G | **3.66 M** | **14 MB** | 2.42 M trained |

Nothing else is trained: version 1.1's critic (609,537 parameters, training only) is gone. A deeper G
for larger crops (levels of widths 128 and 192 with 2 and 4 blocks) has 2,135,872 parameters and a
receptive field of 65 cells.

**Cost, measured** on a 4-core cloud CPU (Intel Xeon at 2.1 GHz), with the real encoder and a
decoder trained on real data:

* Training, PyTorch 2.16, 44 DAVIS videos and 224 paintings: 0.26 s per step of 16 crops at 128 pixels
  (60 crops per second, median over 150 steps), 2.9 GB peak RAM. Version 1.1 ran side by side at 0.97
  s per step: it ran G four times per item and its critic judged six inputs, where version 1.2 runs G
  once. The default 50,000 steps take about 4 hours on this machine; measure the time per step on
  yours over the first 100 steps. Building the latent cache for 10 videos (60 kept frames each) and 37
  paintings at both scales took 27 s.
* Inference at 480p (first 32 frames of DAVIS paragliding): 2.1 s per frame (encoding 0.3, entities
  1.2, generator and decoder 0.6), 2.2 GB peak RAM. With 4 workers for the entity trees 1.5 s per
  frame (entities 0.5), and each worker holds one window's tree, about 0.8 GB more. At the default
  size (176 pixels, the largest training scale): 0.18 s per frame, 1.1 GB.
* Working memory at 480p, 8 frames at a time (version 1.0): G +0.38 GB; the per-entity low-pass
  +0.28 GB, the same for 5 entities or 12.

## Data

Content comes from video (DAVIS 2017 clips) and from art; worlds come mostly from art (80% of target
worlds by default). The art: `scripts/get_paintings.py --categories` fills
`datasets/train/styles/<category>/` with open-access images in 15 categories (medieval, renaissance,
baroque, romanticism, ukiyo-e, impressionism, post-impressionism, art nouveau, modernism, surrealism,
retro, sixties, eighties, retro-futurism, cyberpunk), 300 each by default. Older art comes from the
Art Institute of Chicago and the Cleveland Museum of Art (CC0); museums hold almost nothing public
domain made after about 1930, so the modern categories come from Openverse, restricted by default to
CC0 and the public domain mark. Every image is kept once across all categories, the test styles
(`datasets/test/styles`) are excluded, and each folder's SOURCES.csv records source, licence, landing
page and attribution. Categories are sampled equally often in training, so a small one is not drowned
by a large one. The 600 Art Institute paintings the downloader fetches without categories
(`datasets/train/styles/aic`) are one more category.

## Resolution

Resolution lives in three settings: the training crop (`data.crop`, 128 pixels), the scales the
cache is built at (`latents.scales`, 128 and 176), and the size inference runs at
(`stylize.frame_size`, by default the largest training scale). Everything else is fully
convolutional and works at any size. To train for larger video, raise the three together and give G
another level (for example widths 128 and 192 with 2 and 4 blocks), so its receptive field grows
with the frame; the cutoffs already follow each object's size in cells.

## Version 1.2: what the full run taught

Version 1.1 ran its full 50,000 steps (80 DAVIS videos, 474 paintings in 2 categories, a laptop CPU, 31
hours). It trained without a hitch and learned to rebuild detail inside a world, and its transfer
ended **farther** from the target world than the closed-form channel shift it starts from. The table and
the reading are in [past versions](docs/past-versions.md#the-full-run-of-version-11). Before changing
anything, we rebuilt that run's held-out set, checked that every one of its final gates came out the
same to the third decimal, and measured what was missing.

**What was missing needs no training.** The trained G's detail for a target world was compared with
real detail of that world by energy distance, as a share of the distance of writing nothing. Version
1.1's G: 0.030. The channel shift with the content's own detail: 0.006. A random texture with the
world's covariance, no training at all: 0.003. White noise with only the right loudness per channel:
0.028. So what a world adds, at the depth of this encoder, is mostly how channels go together and how
neighbouring cells do. Version 1.1 gave G the mean and spread of each channel and hoped it would learn
the rest from a critic; a texture hands it over. The same texture also beat the trained G inside a
world, on the energy score (0.722 against 0.741, lower is better), because an honest blur loses to an
honest sample.

**Then the texture itself.** Random noise with the right covariance has the wrong cells: every value
is Gaussian, where real detail is lumpier (the loudest tenth of its cells holds a quarter of its
energy). Copying small pieces of the reference keeps the real cells and gives up the covariance beyond
a piece. Which matters more was measured, without training, as how often the texture is recognised as
its own world among 8: noise with the covariance 0.50; pieces of 1, 2, 3, 4 and 8 cells 0.61, 0.66,
0.61, 0.52 and 0.42; real detail of another crop 0.86. Pieces of 2 cells won, and kept their lead with
G trained on them.

**So the work was split in two.** What the world decides is taken from the reference (transport and
texture), what the shape decides is learned (m and a). Each point of the diagnosis then has an answer:

| What the full run showed | What 1.2 does |
|---|---|
| G ignored its noise (spread 0.04) | the randomness is outside G, and the energy score pays for spread by exactly what it costs |
| the critic won by step 250 and taught nothing | no critic: a fixed distance cannot win |
| nothing but the critic taught the transfer | the world is taken from the reference, so there is less to teach |
| realism rewarded loudness | energy distance between patches: too loud is as wrong as too quiet |
| the kept bands moved more than real detail moves them | the kept bands G reads now have the target world's covariance, as in training |
| only 3 held-out worlds, no test set, a constant learning rate | 8 worlds, the test folders measured once at the end, warm-up and cosine decay |

**Results.** Both versions on one held-out set: 64 crops moved into 8 worlds, the crops version 1.1's
full run held out. "No training" is version 1.2 at step 0. Version 1.2 saw about half the data (44
videos and 224 paintings against 80 and 474), on a 4-core cloud CPU. Test images are 4 clips and 12
paintings from the test folders. Numbers in bold fail their gate.

| | gate | no training | v1.1, 50,000 steps | v1.2, 1,500 steps, seed 1 | v1.2, 5,000 steps, seed 0 | v1.1, test images | v1.2, 5,000 steps, test images |
|---|---|---|---|---|---|---|---|
| Fits the shape | below 0.6 | **0.72** | 0.58 | 0.46 | 0.42 | 0.57 | 0.41 |
| Samples, not averages | 0.8 to 1.25 | 0.99 | **0.07** | 0.99 | 1.00 | **0.05** | 0.99 |
| Realistic detail | below 0.05 | 0.000 | **0.129** | −0.008 | −0.009 | **0.136** | −0.009 |
| Target world recognised | above the shift's, 0.29 (0.34 on test) | 0.66 | **0.23** | 0.61 | 0.60 | **0.23** | 0.84 |
| Reaches the target world | above 0.5 | **0.34** | **−0.65** | 0.93 | 0.95 | **−0.70** | 0.88 |
| Keeps the shape | below 1.2 | 0.58 | **1.30** | 1.15 | 1.11 | **1.29** | 1.09 |
| Steady on video | below 1.3 | 0.57 | 0.76 | 0.73 | 0.71 | 0.80 | 0.71 |
| Energy score, training cutoffs | | 0.718 | 0.754 | 0.566 | 0.543 | 0.754 | 0.539 |
| Correlation ρ with the real detail | | 0.00 | 0.55 | 0.42 | 0.47 | 0.57 | 0.48 |

How to read it:

* **Inside a world**, G reads the shape: at a 1-cell cutoff it scores 0.42 where the texture alone
  scores 0.72 and version 1.1 0.58. It is honest about the rest: its samples are as far from each
  other as from the truth (1.00), without any term or weight that asks for it.
* **Into another world**, its detail is taken for the target's 60% of the time among 8 worlds, against
  29% for the channel shift, 23% for version 1.1, 56% for the transport with the content's own detail
  and 86% for real detail of that world. On test images: 84% against 34, 23, 87 and 96%. The untrained
  texture is recognised a little more often than G on the held-out set (66%), being made of real
  cells, but it ignores the shape and goes only a third of the way.
* **Version 1.1 is not saved by the new steps around it**: given the same transport, its share of the
  way to the target world is still negative (−0.54) and its samples still agree with each other. Its
  correlation with the real detail is higher at the training cutoffs (0.55 against 0.47), after ten
  times the steps on twice the data.
* **What the numbers do not show.** Decoded and side by side, the plain transport often looks cleaner
  than G's output, because it keeps the content's own detail and only recolours it. G's part is new
  detail in the world's strokes, and at large cutoffs that is texture without form.

## What was tried and dropped

Each of these was a reasonable idea and lost to something simpler. One seed and 500 to 1,500 steps
each unless said otherwise, most of them before the texture of pieces replaced the noise one: enough
to choose between options, not to state laws.

* **A loss on the transfer itself**: the energy distance between G's detail for another world and real
  detail of that world, with no critic (the report's own first suggestion). With the texture in place,
  it brought the transfer no closer (0.420 of the distance closed against 0.421 without it),
  recognised worlds less often (0.40 against 0.43) and cost some of the fit (0.597 against 0.545), at
  twice the time per step. It did lower the drift (0.90 against 1.04).
* **A temporal loss.** Dropped in the same comparison: flicker 0.68 with it, 0.71 without, against a
  gate of 1.3. A texture that is drawn once and carried along the flow is steady by construction.
* **Feeding the texture through G** instead of adding it at the end. G could then bend it to the
  shape. It needs one pass of G per sample, 1.5 to 2.5 times the time per step, and scored worse at
  equal steps (0.673 against 0.657).
* **A world-free space for G**: whiten the kept bands, let G work there, colour the result. Full
  whitening hurt the fit (0.575 against 0.545) and moved the kept bands too much (1.24); scaling
  channels only changed nothing (0.538).
* **Noise with the world's covariance as the texture** (spot noise). It was the first texture and
  passed every gate; pieces of the reference are simpler and better on the transfer at equal steps and
  seed (step 1,499: recognised 0.61 against 0.55, share of the way to the target 0.93 against 0.77,
  drift 1.15 against 1.17, the same fit).
* **Scoring the samples at several resolutions**, to make G more careful right at the cutoff, where
  its prediction is a little too loud and moves the kept bands. At step 1,000 the drift fell from 1.22
  to 1.18 and the fit rose from 0.47 to 0.55: not worth it.
* **The closest of more samples.** On a toy where 35% of the detail is decided by the shape, the
  spread over the error (1 is right) ends at 0.30 with the closest of 2, at 0.60 with the closest of
  8, and at 1.00 with the energy score of 2 or 4.

## What is not done yet

* **Analogues.** Version 1.2 solves the task it trains on, detail that fits the shape and belongs to the
  world, and that is not yet a lamp becoming a tree. Three things stand in the way, and more steps will
  not remove them: the encoder is cut at a depth where features are strokes and edges, not objects; G's
  samples are one prediction plus a texture, so it cannot hesitate between two different trees; and a
  reference says what a world looks like, never which objects it contains. That needs a deeper latent,
  entities shaped like objects in training, and many more worlds than two categories of art.
  [Open problems](docs/open-problems.md) has the experiments.
* **A full-length run.** The longest run of version 1.2 is 5,000 steps on half the data (at 1,500
  steps two seeds agree within 0.02 on every number but the flicker, 0.70 and 0.73). The default is
  50,000 steps; the numbers were still improving slowly when the short run ended.
* **The art set.** The downloader is tested against a fake server only: the museum and Openverse
  APIs were not reachable from the test environment. Openverse allows anonymous clients about 200
  searches a day, so filling the modern categories may take more than one run.
* **Pixels.** The gates live in latent space. Decoded, four clips flickered 1.8 to 12.5 times
  more than their input, about like version 1.1's (2.2 to 10.3), and most of that is there with the
  transport alone (1.5 to 7.8). Whether people prefer the output to the plain transport has not been
  asked.
* **Speed.** The entity tree is still the slowest step at 480p, about half the time with one worker:
  scikit-learn's Ward runs a Python loop over every merge (about 97,000 for a 16-frame window at
  480p), and over 40% of that time goes into comparing NumPy numbers in its heap. A rewrite in plain
  Python with Python numbers in the heap was measured no faster (8.2 s against 9.2 s for one window),
  so only compiled code would remove it.

## What is in this repository

Everything the model needs to train and run is here; nothing is read from outside the folder.
[`stwm/`](stwm) is the semantic part: the world code, texture, transport, low-pass and projection, the
generator, the score it learns from, the latent cache, the semantic stage and the inference pipeline.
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
* Székely and Rizzo, 2013. Energy statistics: a class of statistics based on distances.
* Gneiting and Raftery, 2007. Strictly proper scoring rules, prediction, and estimation.
* Shen and Meinshausen, 2024. Engression: extrapolation through the lens of distributional
  regression (a generator trained with the energy score).
* Lang et al., 2024. AIFS-CRPS; Alet et al., 2025. Skillful joint probabilistic weather forecasting
  from marginals (weather models trained on a proper score instead of diffusion).
* Künsch, 1989. The jackknife and the bootstrap for general stationary observations (the moving-block
  bootstrap); Efros and Freeman, 2001. Image quilting for texture synthesis and transfer.
* van Wijk, 1991. Spot noise: texture synthesis for data visualization; Galerne, Gousseau and Morel,
  2011. Random phase textures: theory and synthesis (the Gaussian texture tried first).
* Ledoit and Wolf, 2004. A well-conditioned estimator for large-dimensional covariance matrices;
  Schäfer and Strimmer, 2005 (the shrinkage of the correlations).
* Peyré and Cuturi, 2019. Computational optimal transport (the Gaussian case).
* Li and Malik, 2018. Implicit maximum likelihood estimation (the best-of-samples anchor of version
  1.1).
* Chang et al., 2024. How I warped your noise: a temporally-correlated noise prior for diffusion
  models (randomness carried along the flow).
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

* **Unit tests with known answers** (209 tests in all, synthetic data, random weights, about a
  minute): the world code is each channel's mean and log spread; the shift lands exactly on the target
  code; the low-pass keeps constants, does not leak across entities and removes detail finer than the
  cutoff; the projection returns the kept bands when G writes nothing, cannot change an entity's mean,
  and writes everything in the slack band; outlines of two halves are where they should be and move
  little when masks move little; the generator ignores the code until FiLM learns, and its measured
  impulse response matches its stated receptive field; the latent cache is not recomputed, and its
  flow at latent resolution matches a known 8-pixel pan; an entity's thickness and the background are
  found on known label maps; strength 0 without the transport decodes the input exactly; results are
  deterministic; worker processes give the same entity labels as one process.
* **Version 1.2's steps without weights**: every tile of a texture is a piece of one of the crops, its
  cells have the crops' channel covariance, neighbours keep half their correlation, cells two apart
  none, and nothing tells where a piece came from; the transport takes one mean, spread and
  correlation to another, equals the plain shift when correlations are ignored, and stays finite with
  fewer cells than channels.
* **Version 1.2's score**: values worked out by hand; samples from the truth score better than quieter,
  louder or shifted ones, and 1/√2 of the score of writing nothing; on a toy where 35% of the detail is
  decided by the shape, a G trained with the score finds both the decided part and the spread, where the
  closer of two samples loses the spread; the energy distance sees a change of loudness and a broken
  neighbourhood, and not a change of arrangement; gradients are finite even where samples meet exactly.
* **The training step and the gates**: G overfits one batch; gradients reach every weight of G; G at
  initialisation gives exactly the numbers of the texture's reference lines; an oracle that puts back
  the content's detail with the plain shift passes the fit and fails the world gate; an oracle that is
  a collapsed G fails calibration; 3 + 3 resumed steps give the same weights as 6 straight ones; the
  test folders are measured once and never trained on. Checkpoints of versions 1.0 and 1.1 still
  stylise; training refuses to resume them.
* **MLflow tracking** (on a throw-away SQLite store): MLflow holds every value the stages log, at the
  same steps; the gates, the config, the model sizes, the description, the pictures and the checkpoint
  arrive; a NaN is reported and not logged; both stages trained with MLflow on give weights
  bit-identical to the same run without it; a resumed stage continues the same MLflow run; a stage
  that fails or is stopped closes its run as FAILED or KILLED; a store that stops answering mid-run
  does not stop training; a store that cannot be reached stops the stage before it trains.
* **The smoke run** (procedural data, random encoder, both stages, about 10 s) and `stylize.py` on its
  checkpoint.
* **Real data**: the runs of [version 1.2](#version-12-what-the-full-run-taught), with the real
  encoder and decoder, on the held-out set of version 1.1's full run. The longer one was cut by a
  machine restart at step 3,570 and resumed from its step-3,500 checkpoint: loss, gradient norm and
  rate of the repeated steps are bit-identical.
* **Earlier checks that still hold**: the speed-ups of the low-pass, the entity trees and the cache
  were compared with the code before them to float32 rounding, and flushing subnormal floats left
  every logged loss bit-identical ([past versions](docs/past-versions.md)).

**To reproduce:** set up the repository, fill `datasets/train/styles` and `datasets/train/video`,
train the decoder (or reuse a decoder checkpoint), run the smoke config, then the semantic stage and
stylisation, all as in the [usage guide](docs/usage.md).
