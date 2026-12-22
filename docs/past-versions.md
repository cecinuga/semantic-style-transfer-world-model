# Past versions: what each training run taught

Semantic STWM has had three objectives. This page keeps the first two, with their measurements, as
they were written at the time; [version-1.2.md](version-1.2.md) describes the last one, version 1.2, and
[open-problems.md](open-problems.md) lists what is still open. Numbers of different versions are
comparable only inside one table: gates and held-out sets changed between versions.

**Contents:** [The first training run (1.0)](#the-first-training-run) · [Version
1.1](#version-11-a-critic-tied-to-an-anchor) · [The full run of version
1.1](#the-full-run-of-version-11)

## The first training run

The default configuration (80 DAVIS videos, 474 paintings in 2 categories, seed 0) ran 23,740 of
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

## Version 1.1: a critic tied to an anchor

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

## The full run of version 1.1

50,000 steps on a 4-core laptop CPU (Intel i5-1035G1), 80 DAVIS videos, 474 paintings in 2 categories,
seed 0, 31 hours. As a process it was clean: no spikes, no slowdown, a gradient norm of about 1. It
still failed at what the model is for.

| | gate | step 0 | 1,500 | 5,000 | 20,000 | 50,000 | |
|---|---|---|---|---|---|---|---|
| Realism | below 0.5 | 1.00 | 0.42 | 0.42 | 0.41 | 0.37 | pass |
| Fit (1-cell cutoff) | below 0.9 | 1.00 | 0.86 | 0.77 | 0.64 | 0.59 | pass |
| World effect | above 0.05 | 0.00 | 0.21 | 0.33 | 0.45 | 0.46 | pass |
| Moved gain | above 0 | −0.70 | −0.15 | −0.09 | −0.05 | −0.05 | **fail** |
| Drift ratio | below 1.2 | 0.00 | 1.38 | 1.63 | 1.41 | 1.29 | **fail** |
| Flicker | below 1.3 | 0.32 | 0.63 | 0.73 | 0.77 | 0.77 | pass |
| Alignment ρ | | 0.13 | 0.38 | 0.48 | 0.56 | 0.59 | |
| Spread between two samples | | 0.00 | 0.19 | 0.08 | 0.05 | 0.04 | collapsed |

* **G learned to ignore its noise.** The spread between its two samples fell from 0.28 to 0.04, and the
  noise columns of its first layer shrank to 4% of the latent columns. The closer of two samples is
  the only one pulled, but nothing pays the other for being different.
* **The critic won outright** from step 250 on: its logit was −33 on G's detail and −18 on the
  transfer, the augmentation probability never left its cap. Tied to the anchor its weight fell to
  0.0008, so it could not hurt G; it could not teach it either.
* **The transfer had no other teacher.** G put the content's kind of detail into the target world: its
  output ended farther from that world than the closed-form channel shift alone. The gate can be
  passed: real detail of the target crop on the same kept bands gains +0.09.
* **Louder is not better.** Scaling G's detail by 1.5 improved "realism" from 0.37 to 0.09 and made the
  transfer worse (−0.05 to −0.32), so the realism gate measured loudness as much as realism.

What version 1.2 changed because of it is in the
[version 1.2 article](version-1.2.md#version-12-what-the-full-run-taught).
