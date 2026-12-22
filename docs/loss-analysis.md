# Why the semantic STWM loss cannot learn analogues

An analysis of the training objective in
[cecinuga/stf](https://github.com/cecinuga/stf)
(commit `b40d200`, 18 December 2026).

This is based on reading the code and the repository's own measurements (`README.md`,
`docs/open-problems.md`). None of it has been tested by experiment here: it is a diagnosis to check, not a
result.

*Status: this analysis is of version 1.0. Version 1.2 follows the direction of its section 6 (learn inside each
world, change worlds only at inference), with a proper score where the critic was; see
[version-1.2.md](version-1.2.md). It still does not learn analogues; the [README](../README.md) says why.*

---

## TL;DR

The model has to learn **p(detail | shape, world)**: given an object's kept coarse bands (its shape) and a
world, what fine detail that world would put inside it. That distribution is **conditional** (it depends
on the shape) and **multimodal** (a lamp's silhouette could become many different trees).

The current loss has no term that is both:

| Term | Conditioned on the shape? | Can produce many plausible outputs? | What happens |
|---|---|---|---|
| Rebuild (L1) | yes | **no**: L1 averages | G writes quiet, averaged detail |
| World critic, `sees = "latent"` | yes | yes | **the game cannot be won**: the critic wins by layout, G writes loud texture |
| World critic, `sees = "detail"` | **no** | yes | stable, but the critic never checks that detail fits the shape: G writes texture |
| Patch critic, code recovery | no | n/a | world-level statistics and motifs only |
| Temporal | no | n/a | steadiness only |

Either way the result is world texture laid over the content, which is what the first training run produced.

---

## 1. The actual loss

### One training item

* `z`: content crop of image x. `w_own`: world code of another crop of x.
* `w2`: world code of a crop of a different image x2. `z2`: a crop of x2 (a real latent of the target
  world). `refs`: a few patches of x2.
* Entities: 1 to 3 random soft masks (smoothed noise through a softmax), each with a random cutoff σ.

Forward pass (`Step.run`, `stwm/semantic.py:115`), done twice:

```
rebuild:  z~  = shift(z -> w_own)   s  = L z~    out_rec = project(s,  G(s,  w_own))
swap:     z~2 = shift(z -> w2)      s2 = L z~2   out_sw  = project(s2, G(s2, w2))

shift   = AdaIN to the code's per-channel mean and std          (stwm/world.py:57)
L       = per-entity normalised-convolution low-pass            (stwm/world.py:107)
project = s + g - fixed * L g                                   (stwm/world.py:171)
```

### Generator loss (`stwm/semantic.py:418-429`)

```
L_G = 10 * L_rec + 1 * L_world + 1 * L_patch + 1 * L_code + 1 * L_temp
```

| Term | Formula | Meaning |
|---|---|---|
| `L_rec` | `mean |out_rec - z~|` | with its own world code, restore the detail the low-pass removed (L1) |
| `L_world` | `softplus(-C(aug(view(out_sw)), w2))` | fool the world critic: "a real latent of world w2" |
| `L_patch` | `softplus(-P(patches(out_sw), refs))` | fool the patch critic: "these patches belong with x2's" |
| `L_code` | `mean |logstd(out_sw) - logstd(w2)|` | the output's per-channel spread matches the target code |
| `L_temp` | masked `mean |(out_next - warp(out_sw)) - (z~_next - warp(z~2))|` | video: outputs change between frames as the inputs do, motion removed |

`view` is either the whole latent or only its detail band `z - L z`, set by `critic.sees`
(default `"latent"`, `stwm/semantic.py:104`). G's gradient is clipped at 10.

### Critic loss (`stwm/semantic.py:445-467`)

```
world critic:  softplus(-C(real, w2)) + softplus(C(fake, w2)) + 0.5 * far * softplus(C(mismatch, w2))
patch critic:  softplus(-P(real patches, refs)) + softplus(P(fake patches, refs))
R1:            0.5 * gamma * 16 * ||grad C(real)||^2, every 16 steps

real     = view(z2)          a real latent of world w2, with its own layout
fake     = view(out_sw)      the content's coarse bands + G's detail
mismatch = view(z)           the content latent with the wrong code (only pairs farther apart than the median)
```

All three go through ADA augmentation (shifts and cutouts, adaptive probability).

---

## 2. Where analogues could come from

The design does have one route to analogues: the world critic, combined with the hard constraint on the
coarse bands. The swap output must keep the content's silhouette. With an ideal critic and enough data,
the only way to pass as a real latent of world w2 would be to fill that silhouette with something that
plausibly belongs to w2, which is an analogue. The README calls the critic "the learned stand-in for
p(object | world)".

The problem is that this route is closed in both of the critic's modes.

---

## 3. Problem 1: with the whole latent, the game cannot be won

The critic compares:

* **real** `z2`: a real image of world w2, with that image's own layout;
* **fake** `out_sw`: the **content's** coarse bands (a DAVIS frame's layout, shifted to w2's colour
  statistics) plus G's detail.

G cannot change the coarse bands; that is what the projection is for. Whenever content layouts differ from
target-world layouts (video frames against paintings, for example), the critic can tell real from fake by
a part of the latent G does not control. The fake distribution can never match the real one, so the
min-max game has **no equilibrium G can reach**.

What the first run showed (`docs/open-problems.md`, problem 2):

| Signal | Value |
|---|---|
| ADA augmentation probability | at its cap (0.8) from step 250 to 23,000 |
| World critic logit on generated latents | -3.7 at step 2,000, then -9.4 at step 22,000 |
| G's gradient norm (before clipping at 10) | 24, then 110 |
| Generator loss | rose from 14 to 26 while rebuild and code terms fell |

G's only option is to write detail loud enough to drown the layout it cannot change, which shows up as
texture.

There is a second, smaller giveaway: `real` has never been through shift, low-pass and projection, while
`fake` has, so any trace of that pipeline (for example the leak of `L - L²` near each cutoff) is also
something the critic can use.

---

## 4. Problem 2: with the detail only, the critic ignores the shape

The fix that was tried, `critic.sees = "detail"`, shows the critics only `z - L z`. The layout is hidden,
the critic can no longer win by it, and training is stable (ADA's signal returned to its 0.6 target by
step 1,500).

But the critic now judges the detail **without the shape it sits in**. It can tell whether the detail
looks like w2's texture, but not whether it fits the silhouette. A tree-shaped fill of a lamp's outline
and a flat forest texture over the same outline score the same. The signal that could reward an analogue
has been removed.

Side effects listed in `docs/open-problems.md`:

* the world critic barely rejects mismatched pairs any more (logit -0.17 against -1.9), because the detail
  band hides the channel means;
* in this mode the patch critic compares detail patches with full-band reference patches.

### The dilemma

| The critic sees | Can G fool it? | Does it check that detail fits the shape? | Result |
|---|---|---|---|
| the whole latent | no (the layout gives it away) | yes | loud texture |
| the detail only | yes | no | texture |

---

## 5. Problem 3: the one shape-conditioned term averages

`L_rec` is the only term that learns shape -> detail. It is an L1 regression. The detail above the cutoff
is largely unpredictable from the coarse bands, especially at large cutoffs, and under uncertainty L1
pushes G toward a quiet, averaged guess rather than one plausible sample.

The repository measured this on 64 held-out crops (`docs/open-problems.md`, problem 1):

| | rebuild ratio | alignment with the true detail | loudness |
|---|---|---|---|
| first run, step 23,500 | 1.25 | 0.12 | 0.84 |
| `sees = "detail"`, step 1,500 | 1.02 | 0.04 | 0.24 |
| writes nothing | 1.00 | 0 | 0 |

The first run wrote at 84% of real strength with almost no alignment: the critics' texture. The detail
probe stays close to "writes nothing" by writing quietly, with even less alignment: L1 averaging. Neither
predicts the actual detail.

---

## 6. A possible fix: a conditional critic on pairs that share the coarse bands

Do the adversarial training **inside each world, on the rebuild task**, with a critic that sees the coarse
bands and the detail together:

```
real:  C( L z2,  z2 - L z2,        w2 )    a real w2 image: its own coarse bands and its true detail
fake:  C( L z2,  G(L z2, w2, n),   w2 )    the same coarse bands, G's detail (n = a noise input)
```

* Real and fake share the same coarse bands, so the critic cannot win on layout. It has to judge whether
  the detail fits this shape for this world, which is exactly p(detail | shape, world).
* Both sides go through the same low-pass with the same entities, so neither carries a pipeline trace
  the other lacks.
* An adversarial term samples instead of averaging. G is deterministic now; a noise input `n` would let
  it produce different plausible fills (pix2pix-style setups can work without one, but tend to collapse
  to one answer).
* `L_rec` can stay as an anchor at a lower weight; `L_code` and `L_temp` are unchanged.

The cross-world swap (content shape + w2) is then used only at inference. This makes the model's real bet
explicit and testable: a G that has learned what w2 puts inside **w2's own** shapes generalises to shapes
taken from the content.

### What this does not fix

* **The features are low-level.** ConvNeXt-V2 Tiny stages 0-1 (192 channels at 1/8), 16 x 16 cells per
  128-pixel crop, 176 pixels at inference by default. The "shape" G sees may not be object-like enough for
  lamp -> tree.
* **There is little data.** About 1k paintings in 2 categories may be too few to learn a conditional
  distribution for any world.
* **Training shapes are not object shapes.** Training entities are random noise blobs (at most 3, cutoffs
  up to 6 cells); inference uses Ward-tree segments (up to 12, cutoffs up to 8 cells).

---

## 7. Experiments to run, in order

1. **Critics off** (the repository's own next experiment): 1,000 steps with `w_world = 0`, `w_patch = 0`;
   measure alignment and loudness per cutoff. If alignment stays near 0 even at cutoffs under 2 cells, G
   cannot predict detail from these inputs at all, and no critic design will help.
2. **Layout leak check**: train a small classifier to tell `L z2` (target world) from `L shift(z -> w2)`
   (content shifted to w2). High accuracy confirms problem 1: the critic can win on coarse bands alone.
3. **Conditional in-world critic** (section 6): compare alignment, loudness and rebuild ratio with the
   L1-only run from step 1, on 64+ held-out crops and 2+ seeds.
4. **Cross-world test**: only once step 3 beats L1 within each world, run the swap on held-out content and
   judge it in pixel space against the closed-form baselines (per-clip and per-entity Gaussian transport,
   `stwm_utils/transfer.py`).
