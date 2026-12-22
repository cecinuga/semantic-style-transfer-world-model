# Open problems of version 1.2

*Version 1.2 closes this line of work: problems 1, 2 and 6 are limits of its design, and the
[README](../README.md) says why more training will not remove them. The "next experiments" below would
settle single questions; they are not planned as a version 1.3.*

What still stands between semantic STWM and its goal, ordered by how much it blocks, with the evidence
behind each problem and the experiment that would settle it. The first two versions' problems, their
measurements and how each was closed are in the [previous edition of this
page](https://github.com/cecinuga/stf/blob/aca3dfc0531ad57f2e37db333700e898812dde3d/docs/open-problems.md)
and in [past versions](past-versions.md).

Unless a line says otherwise: a 4-core cloud CPU, 44 DAVIS videos and 224 paintings in 2 categories,
the held-out set of version 1.1's full run (64 crops, now 8 worlds), one seed.

| # | Problem | Blocks |
|---|---|---|
| 1 | Nothing in the setup can teach an analogue | the goal: lamp → tree |
| 2 | G cannot hesitate between two answers | varied, committed detail; analogues later |
| 3 | On the transfer, G equals the transport but does not beat it | proving G's worth beyond a rebuild |
| 4 | The kept bands move too much in short runs | the outline's coarse bands |
| 5 | Regions with a large cutoff are texture without form | picture quality |
| 6 | The score sees 3 × 3 cells | structure larger than a stroke |
| 7 | Decoded video flickers more than its input | video that looks steady |
| 8 | No full-length run, one seed at length | every number quoted |
| 9 | Where the subnormal floats come from | speed on CPUs that cannot flush them |

## 1. Nothing in the setup can teach an analogue

**Evidence.** No picture of any version shows an object replaced by another; they show colours,
strokes and grain. The reasons are in the design, not in the training:

* *The latent.* The encoder is cut at 1/8 resolution after its second stage: 192 channels that
  describe edges and strokes. At this depth 16-pixel pieces of a reference, shuffled, are recognised
  as its world about as often as G's detail: a sign that there is little object-level meaning here to
  learn.
* *The shapes.* Training entities are smooth random blobs. No item ever asks what this world puts
  where that world has a lamp.
* *The data.* p(object | world) can only be learned from worlds that contain the object
  ([evolution.md](evolution.md)). Two categories of paintings do not.

**Next experiment.** Before training anything: does a deeper stage of the same frozen encoder hold
objects? Repeat the zero-weight comparison at stage 2 (1/16, 384 channels): how often are shuffled
pieces recognised as their world, and how often is real detail? The gap between the two is what a G
there could learn (here it is 0.66 against 0.86). Then train with the entity trees of real images
instead of blobs.

## 2. G cannot hesitate between two answers

A sample is m + a · t: one prediction plus a scaled random texture. For given kept bands its samples
form one cloud around m. If a shape could be filled by a round tree or by a tall one, the energy score
can only make G write their average and add grain.

**What was tried.** Feeding the texture through G removes the limit, but needs one pass of G per
sample, and at 500 equal steps it scored worse (0.673 against 0.657) at 1.5 to 2.5 times the cost.

**Next experiment.** A small random code per entity and sample (8 numbers, drawn once per clip) added
to the world code's FiLM, on top of the texture; two passes per item instead of four. Success: a lower
score at cutoffs above 4 cells, with calibration still at 1. At the present depth we expect little
(problem 1).

## 3. On the transfer, G equals the transport but does not beat it

**Evidence.** Gaussian transport with the content's own detail, no network, is recognised as its
target world 0.56 of the time and closes 0.48 of the distance to it; G reaches 0.60 and 0.49 (test
images: 0.87 and 0.56 against 0.84 and 0.55). Real detail of the target would reach 0.86 and 0.49
(0.96 and 0.56). Decoded and looked at, the transport alone is the cleaner picture: G redraws detail
in the world's strokes, and where it has to invent a lot, it shows.

**Reading.** Both numbers ask whether the detail has the target world's statistics, and the transport
has them by construction; G writes *new* detail and keeps them. Whether new detail is better than
recoloured detail is a question about pictures, which these numbers do not ask.

**Next experiment.** Decode both on held-out clips and compare blind, a few dozen pairs; or a
pixel-space measure with a feature network that neither has seen.

## 4. The kept bands move too much in short runs

**Evidence.** On the transfer, G moved the kept bands 1.19 times as far as the content's own detail
does at step 500, 1.13 at step 3,000 and 1.11 at step 5,000 (1.09 on test images; the gate is 1.2).
Real detail of the target world moves them 1.10 times as far, so the longest run is about where it
should be. Part of the excess is there without a transfer: after 1,500 steps the ratio in the image's
own world was 1.06, on training crops as on held-out ones, so it was not overfitting. Right at the
cutoff G's prediction m was as loud as the truth (1.00) while agreeing with it to 0.89; a prediction
that sure should be 0.89 as loud, and the texture comes on top.

**What was tried.** Scoring the samples at coarser resolutions too: 1.18 against 1.22 at step 1,000,
for a worse fit (0.55 against 0.47).

**Next experiment.** Only watch it over a full-length run.

## 5. Regions with a large cutoff are texture without form

Where the kept bands are very blurred, the filled regions show lively, varied strokes that belong to
the world and form nothing. Version 1.1 showed blurred stripes in the same places. The texture's
pieces are placed blindly: neither their neighbours nor the shape has a say, only their loudness (the
gain a).

**Next experiment.** Choose the pieces instead of drawing them: for each tile, a few random
candidates, and keep the one that fits its placed neighbours and m best (image quilting; Efros and
Freeman, 2001). Still zero weights. Watch calibration, which falls if the choice is too greedy, and
the recognised share.

## 6. The score sees 3 × 3 cells

The energy score compares patches of 1 and 3 cells (24 pixels). A G whose detail is right in every 3 ×
3 patch and wrong at 6 cells loses nothing. Longer range comes only from what the kept bands decide.

**What was tried.** Scoring averages over 2 × 2 and 4 × 4 cells as well, with equal weight: the coarse
scales took over, and at step 1,000 the fit was 0.55 against 0.47.

**Next experiment.** The same with a small weight (0.1 to 0.2), judged on calibration measured at 5
cells.

## 7. Decoded video flickers more than its input

**Evidence.** The flicker gate is measured in the latents, between two frames of a crop, and passes at
0.71. In pixels, over the first 24 frames of four clips at 176 pixels, warp error relative to the
input's (1 is as steady as the input):

| | paragliding | classic-car | dog-agility | crossing |
|---|---:|---:|---:|---:|
| decoder alone, nothing moved | 2.4 | 1.3 | 1.1 | 0.8 |
| transport, no G | 7.8 | 3.5 | 2.2 | 1.5 |
| version 1.1 | 10.3 | 4.0 | 2.2 | 2.3 |
| version 1.2 | 12.5 | 4.3 | 2.3 | 1.8 |

**Reading.** Most of it is there before G writes anything: the transport is one fixed matrix per clip,
so it amplifies what changes from frame to frame together with everything else. The worst clip is
mostly smooth sky, where the input's own error is almost zero. G adds up to 60% more.

**Next experiment.** Split the transport's part: fixed memberships against moving ones, and full
matrix against channel shift. Then report the pixel number in training too, on one short held-out
clip.

## 8. No full-length run, one seed at length

The longest run is 5,000 steps, seed 0; a second seed ran 1,500. The two agree where they can be
compared (step 500 and the gates), but the spread between seeds of a long run is unknown, and so is
what 50,000 steps on all the data add.

**Next experiment.** The default configuration on the full data, two seeds, about 4 hours each on a
4-core CPU. Watch the drift ratio, the recognised share against the transport's, and calibration.

## 9. Where the subnormal floats come from

Version 1.0's first run slowed from 12 to 5 crops per second while CPU load stayed the same; flushing
subnormal floats to zero (`run.flush_denormal`) brought the speed back with bit-identical losses over
80 steps, and version 1.1's 50,000 steps ran without the slowdown. Open: which tensors hold them, and
what happens on CPUs where PyTorch cannot flush (the setting prints a warning and continues slowly).