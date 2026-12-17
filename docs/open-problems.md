# Open problems after the first training run

Semantic STWM v1.0's first real training run failed its gates. Short probe runs since then explain
part of the failure and fix part of it. This page lists every problem that remains open, ordered by
how much it blocks a working generator, with the evidence behind each one and the experiment that
would settle it. The README's section "The first training run" tells the story; this page is the
to-do list.

Everything here was measured on one machine, a 4-core laptop CPU (Intel i5-1035G1, 8 threads, all
cores), with PyTorch 2.15, the default configuration (`configs/semantic.toml`: 80 DAVIS videos, 948
paintings in 2 categories, 128-pixel crops, batch 16) and seed 0, unless a line says otherwise. **One
seed everywhere**: differences smaller than the spread between seeds would be noise, and that spread
has not been measured yet.

## Summary

| # | Problem | Blocks | Status |
|---|---|---|---|
| 1 | G writes texture unrelated to the content | the rebuild gate, content preservation | open: cause not isolated |
| 2 | The critics overpower G when they see whole latents | stable training | partly solved by `critic.sees = "detail"` (one seed, 1,500 steps); off by default |
| 3 | The drift gate cannot be passed | the dashboard's verdict | measured; the gate needs a decision |
| 4 | G closes less of the distance to the target world than the shift alone | the point of G | open, follows from 1 and 2 |
| 5 | Stripes in the decoded outputs | picture quality | open: cause unknown |
| 6 | The held-out set is too small to rank runs | every comparison | open |
| 7 | Where the subnormal floats come from | speed on CPUs that cannot flush them | worked around (`run.flush_denormal`) |
| 8 | A resumed run is not the run it resumes | exact reproduction | open |
| 9 | The generator loss is shown as a progress signal | reading the dashboard | open |
| 10 | Training time estimates are for another machine | planning runs | open |

## 1. G writes texture unrelated to the content

**Evidence.** With the image's own world code, G should put back the detail the low-pass removed.
On 64 held-out crops (seed 123), comparing what G adds, e = out - s, with the true detail,
d = zt - s:

| | rebuild ratio | alignment ρ = ⟨e, d⟩ / (‖e‖ ‖d‖) | loudness ‖e‖ / ‖d‖ |
|---|---|---|---|
| first run, step 23,500 (G's moving average) | 1.25 | 0.12 | 0.84 |
| `critic.sees = "detail"`, step 1,500 | 1.02 | 0.04 | 0.24 |
| reference: writes nothing | 1.00 | 0 | 0 |
| reference: another crop's true detail | 1.46 | 0.01 | 1.00 |

The pattern is the same at every cutoff, including the easiest (blur below 1 cell: alignment 0.15).
In squared terms, ratio² ≈ 1 + loudness² - 2 ρ loudness, so writing detail helps only when the
alignment exceeds half the loudness. The first run wrote at 84% of real strength with alignment
0.12 (0.42 was needed): it replaced each image's detail with plausible texture of the target kind,
which is what the pictures show. The formula predicts a ratio of 1.23 for those numbers; 1.25 was
measured.

**Why the critic fix does not address it.** The critics reward detail that looks real whether or not
it matches the content; only the rebuild loss rewards matching, and when G cannot predict the detail
the cheapest way to lower an L1 loss is to write less, not to match better. The detail probe's
ratio is closer to 1 only because it writes quietly; its alignment is lower.

**Open question.** Is G *unable* to predict the detail from the kept bands (its inputs, its size, or
a task that is mostly unpredictable at these cutoffs), or *prevented* by critic gradients that
outweigh the rebuild's (G's gradient norm reached 110 in the first run, clipped to 10)?

**Next experiment** (about 25 minutes). Train 1,000 steps with both critic weights at 0
(`semantic.w_world = 0`, `semantic.w_patch = 0`) and measure alignment and loudness as above, per
cutoff. Prediction to refute: if G can learn the rebuild, alignment at cutoffs below 2 cells rises
well above 0.12 and the rebuild ratio falls below 1. If alignment stays near 0, no critic setting
will save the content, and G's inputs or the rebuild task have to change.

**Also worth doing.** Log alignment and loudness on the dashboard beside the rebuild ratio: the ratio
alone cannot tell "writes nothing" from "writes the right detail, a little" or "writes the wrong
detail, quietly".

## 2. The critics overpower G when they see whole latents

**Evidence.** In the first run the adaptive augmentation probability reached its cap of 0.8 by step
250 and stayed there for 23,000 steps; the world critic's logit on generated latents fell from -3.7
(step 2,000) to -9.4 (step 22,000); G's gradient norm rose from 24 to 110. The generator loss rose
from 14 to 26 because its two critic terms did, while the rebuild and code terms fell.

**Reading** (supported by one probe, not proven). The coarse bands of a generated latent are the
content's, fixed by design, so a critic that sees them can tell generated from real by layout alone;
G cannot change the layout, so it writes detail loud enough to drown it.

**What was tried** (seed 0, compared with the first run over the same steps):

| | first run | R1 γ = 10 | critics see detail only |
|---|---|---|---|
| augmentation probability, steps 400-499 | 0.80 | 0.80 | 0.67 |
| critic logit on generated latents, steps 400-499 | -6.8 | -6.3 | -3.0 |
| G's gradient norm, steps 400-499 | 66 | 78 | 22 |
| critic logit on generated latents, steps 1,250-1,499 | -5.0 | not run | -2.3 |
| G's gradient norm, steps 1,250-1,499 | 54 | not run | 16 |

A stronger R1 penalty changed nothing (it smooths the world critic only): a negative result.
Showing the critics only the detail band, z - L z with the item's entities, kept them from running
away; ADA's signal r came back to its 0.6 target by step 1,500.

**Still open.**

* A second seed, and a run past 1,500 steps: the probability still reached its cap between steps 500
  and 1,250 before falling back.
* The world critic barely rejects real latents with the wrong world code any more (logit -0.17
  against -1.9): the detail band hides the channel means. The shift sets the means in closed form,
  so G cannot change them anyway, but how well G follows the target world under this view is not
  measured.
* In detail mode the patch critic judges detail patches against full-band reference patches; showing
  it detail references too is untested.

## 3. The drift gate cannot be passed

**Evidence.** The gate asks for drift below 0.15. An output that puts back exactly the content's own
detail, the perfect rebuild, has drift 0.38 on the held-out set (now logged as
`val/drift_identity`). The drift of any output is ‖(L - L²) g‖ relative to the kept bands: the
Gaussian low-pass is not a projection, and L - L² passes up to a quarter of the detail written near
each cutoff. Real detail is about twice the size of the kept bands, so detail of natural strength
gives 0.38. Drift grows linearly with what G writes: passing 0.15 means writing at about 40% of real
strength, which the rebuild gate (ratio below 0.7) punishes.

**Decision needed** (it changes a default):

* gate on the ratio to the perfect rebuild's drift (for example below 1.2 times `val/drift_identity`),
  the smallest change;
* or measure drift with a sharper filter, so the measurement stops seeing its own leak;
* or make the projection exact (a low-pass with L² = L), which changes the model and needs its own
  tests.

## 4. G closes less of the distance to the target world than the shift alone

The first run's output closed 34% of the sliced Wasserstein distance to the target world, against
37% for the zero-weight shift before G. G added nothing the shift had not; it moved latents slightly
away. This follows from problems 1 and 2 and should be re-measured once they are solved; the gate
(above 0.2) passes, and should probably be stated relative to the shift line instead.

## 5. Stripes in the decoded outputs

From about step 1,500 on, in both the first run and the detail probe, the decoded outputs carry
horizontal and vertical stripes, in the rebuild and in the transfers. The cause is unknown.
Candidates and the test for each:

* G writes axis-aligned patterns: look for peaks on the axes of the spatial spectrum of e = out - s.
* The frozen decoder turns out-of-distribution detail into stripes: decode the reference "another
  crop's true detail" outputs of problem 1, which hold real detail in the wrong place; stripes there
  would point at the decoder, not G.
* The low-pass, written as matrix products with zero padding, leaves edge structure: decode s alone
  at large cutoffs.

## 6. The held-out set is too small to rank runs

The dashboard's gates use 8 content crops and 3 target worlds. Differences in the third decimal
(for example rebuild ratio 1.018 against 1.030) are within what another draw of 8 crops would
change. Measuring on 64 crops took seconds. Use 64 or more for the gates, report the spread across
crops, and compare runs on two seeds or more.

## 7. Where the subnormal floats come from

The first run slowed from 12 to 5 crops per second while CPU load stayed the same. Resumed from the
step-23,000 checkpoint, flushing subnormal floats to zero (`run.flush_denormal`) gave 12.6 against
4.9 crops per second, with all 126 logged training values of 80 steps bit-identical. Open: which
tensors hold them (weights, Adam's second moments, activations), whether flushing stays harmless over
a whole run (checked for 80 steps), and what happens on CPUs where PyTorch cannot flush (the setting
prints a warning and continues slowly).

## 8. A resumed run is not the run it resumes

On resume, the data stream and the entity generator are re-seeded from the step number, so a run
resumed at step 23,000 draws different batches from those the uninterrupted run drew (observed:
different losses from step 23,000 on). A resumed run is a valid run, but not the same one, which
breaks golden-master comparisons across a resume. Saving the generators' states in `last.pt` would
make resume exact.

## 9. The generator loss is shown as a progress signal

The run's description lists the generator loss with "lower is better" (the dashboard used before
MLflow also put it among its headline charts). In an adversarial setup its value mostly tracks the critics' margin, so it rose through the first run for
reasons unrelated to quality. The headline should be the held-out gates (with problem 3's
correction) and the alignment of problem 1.

## 10. Training time estimates are for another machine

The configuration's comment (7 to 14 hours) and the README (about 8 hours, measured on a 4-core cloud
Xeon) do not hold on this laptop: 0.65 steps per second at the start, 0.29 by step 23,000, about 48
hours for 50,000 steps; about 0.75 steps per second with flushing, about 19 hours. State the machine
beside every estimate.
