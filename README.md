# Semantic style transfer on a CPU: an experiment that did not work

**The task: take a video and a reference image that picks a world, and turn every object into its
analogue in that world. A street lamp moved into a forest becomes a tree, with the same place, size
and outline.**

I tried to solve it with a small convolutional generator working in the latent space of a frozen
encoder, through three versions of the model. The last one trains well and passes every check I set
for it. It still paints the lamp in the forest's colours and strokes, and never turns it into a tree.
I now think that this architecture cannot do it, however long it trains. This page explains the task,
what I tried, why it falls short and what a new attempt has to change. **I will try again with a new
experiment.**

![A street crossing moved into the world of a woodblock print. The colours and strokes change, the
poles stay poles.](docs/images/hero.jpg)

*What the last version does. The poles of a street crossing should become something that belongs to
the print's world, such as trees. They take its colours and strokes, and stay poles.*

**Contents:** [The task](#the-task) · [What I tried](#what-i-tried) · [What came out](#what-came-out)
· [Why this architecture cannot solve it](#why-this-architecture-cannot-solve-it) · [What the next
experiment has to change](#what-the-next-experiment-has-to-change) · [What is worth
keeping](#what-is-worth-keeping) · [In this repository](#in-this-repository) · [Licences](#licences)

## The task

"Turn the lamp into a tree" hides two questions. *Where* the object is, how big it is and what outline
it has must survive. *What* it is must change, and the answer has to come from the world.

The second question is the hard one. The reference only picks the world: it can be a photo of a forest
path with nothing lamp-shaped in it, so the answer cannot be copied from it. The model needs to know
which objects live in a world, and which of them fit a given silhouette:

> p(object | world, silhouette) ∝ p(silhouette | object) · p(object | world)

The last factor is knowledge about the world, and it can only come from data in which those objects
appear ([a longer note](docs/evolution.md)).

I also set myself some limits: no labels and no paired examples, as little data as possible, no
attention, no transformers, no diffusion, and training and inference on a desktop CPU with a few GB of
RAM.

## What I tried

The idea was to **destroy, then regenerate**. Inside each object, blur away the fine detail that says
what it is and keep the coarse part that says where it is and how it is shaped. Then let a generator
that knows the world fill the detail back in. The more is removed, the more room there is for a new
object in the old silhouette.

Around that idea, all three versions share the same skeleton: a frozen encoder that turns frames into
latents at 1/8 resolution, a closed-form step that moves their statistics into the new world, a
generator G of about 1.1 million parameters, and a decoder back to frames. What changed is how G
learns.

![Architecture of version 1.2: encoder, change of world, blur inside each object, G, decoder. Four
numbered marks show where the limits are.](docs/images/architecture.svg)

| Version | How G learns | What happened |
|---|---|---|
| **1.0** | rebuild the image, with critics judging realism and world | the critics won from step 250 on. After 23,740 steps G rebuilt detail worse than writing nothing at all |
| **1.1** | one critic kept on a leash, and noise so that G can sample | 50,000 stable steps, and the output ended farther from the target world than a formula with no training. G ignored its noise |
| **1.2** | no critic. The world's colours and grain are read off the reference, G learns only the detail that a shape implies, from one loss | training works, and the task is still not solved |

The first two are told in [past versions](docs/past-versions.md), the third in [version
1.2](docs/version-1.2.md).

## What came out

Version 1.2 does what its training asks. Measured on held-out images, with the same crops for both
versions:

| | version 1.1, 50,000 steps | version 1.2, 5,000 steps | limit |
|---|---|---|---|
| Error in rebuilding detail (lower is better) | 0.58 | 0.42 | below 0.6 |
| Variety of the samples (1 is right) | 0.07 | 1.00 | 0.8 to 1.25 |
| Output recognised as the target world, among 8 | 23% | 60% | above 29%, the simplest formula |

![Two test clips: reference, input frame, the formula with no network, and version
1.2.](docs/images/results.jpg)

*Two clips the model never saw in training. The formula alone, with no network, is often the cleaner
picture.*

It passes all seven of its checks, on held-out images and on a separate test set. But none of the
seven asks whether a lamp became a tree, and the pictures answer that:

* No picture from any version shows an object replaced by another. They show new colours, strokes and
  grain.
* When more detail is removed, to leave room for a new object, the result is texture without form.
* The closed-form step alone, with no network, is recognised as the target world almost as often (56%)
  and often looks cleaner than the full model.

![The same two clips with more and more detail blurred away before G fills it in. At a quarter of each
object's width only texture is left.](docs/images/more-removed.jpg)

*The knob that should have turned objects into others. The more each object is blurred, the more G has
to invent, and what it invents is texture.*

So this is a style transfer that repaints objects. It is not the one I wanted, which replaces them.

## Why this architecture cannot solve it

A model that is only undertrained gets better with more steps. These four limits, marked in the
diagram above, are part of the design, and more steps do not move them. The first two follow from how
the model is built. The last two are my reading of the measurements, and I have not isolated them with
an experiment.

1. **G can only give one answer.** Its output is one predicted detail plus random texture. If a
   silhouette could be a round tree or a tall one, the best it can do is something close to the
   average of the two, with grain on top. It has no way to pick one.
2. **The loss never looks at an object.** It compares patches of at most 3 × 3 cells, 24 pixels wide.
   Detail that is right in every patch and forms nothing as a whole costs nothing.
3. **The latents describe strokes, not things.** The encoder is cut after its second stage, where
   features are edges and textures. Small pieces of a reference, shuffled at random, are recognised as
   their world 66% of the time, more often than the trained model's output (60%); intact detail
   reaches 86%. At this depth a world is mostly its texture, so there is little about objects to
   learn.
4. **Nothing in the training shows an analogue.** The training shapes are random blobs, not objects,
   and the worlds come from two categories of paintings. The knowledge of what a forest puts where a
   street puts a lamp is not in there.

What this does not say: it does not prove that the task is impossible, or that it is impossible
without labels or on a CPU. It says that this combination of latents, output, loss and data cannot get
there. Version 1.2 also never had a full 50,000-step run. I expect one to improve its numbers, not to
change this conclusion.

## What the next experiment has to change

The four limits, turned around, are the requirements for the next attempt:

* **Features that know objects**, from a deeper stage of a pretrained encoder. This can be tested
  before training anything: if shuffled pieces of a reference are still recognised almost as often as
  the real thing, there is still nothing about objects to learn at that depth.
* **A generator that can choose** between different answers for the same silhouette, and commit to one.
* **An objective that sees whole objects**, not patches.
* **Training on real silhouettes, in worlds that contain the analogues.** This pulls against using
  little data, and it is probably the hardest limit to keep.

And one rule for myself: check the goal first. A test that asks "did the object change?" comes before
the first long run, because here the checks passed and the task did not.

## What is worth keeping

These parts did their job and can be reused:

* **One proper score instead of a critic.** Four samples are pulled toward the truth and rewarded for
  differing from each other. There is no game to lose, and the samples do not collapse. A step also
  costs about a quarter of what it did in version 1.1.
* **What a formula can do, a network should not learn.** Reading the world's colours and grain off the
  reference beat the trained generator of version 1.1, with no weights.
* **Blur inside each object, and put its outline back.** Each object is blurred only with itself, so
  its silhouette does not melt into the background.
* **Checks with reference lines.** Every number is read next to what a formula without training gets,
  and that is how the failures became visible.
* **The tooling:** a causal video decoder, entity tracking without a network, a latent cache,
  resumable training and tracking in MLflow.

## In this repository

Everything needed to train and run the last version is here, and it works as described above.

* [Usage guide](docs/usage.md): install, data, training, stylising.
* [Version 1.2](docs/version-1.2.md): how the last model works, what it costs, how it was tested, with
  references.
* [Past versions](docs/past-versions.md): versions 1.0 and 1.1 and their full numbers.
* [Open problems](docs/open-problems.md): the evidence behind each limit.
* [Loss analysis](docs/loss-analysis.md): why the first objective could not learn analogues.
* [`stwm/`](stwm) is the model and its training, [`stwm_utils/`](stwm_utils) the parts it builds on,
  and [`scripts/`](scripts) the commands.

## Licences

The encoder's weights (ConvNeXt-V2 FCMAE, from timm) are CC BY-NC 4.0, so a model built on them is for
non-commercial use. DAVIS is for research use. Art Institute of Chicago and Cleveland Museum of Art
images are CC0. Openverse images carry their own licence, CC0 or the public domain mark by default;
any wider licence chosen with `--licenses` needs the attribution recorded in SOURCES.csv. The pictures
on this page use frames from DAVIS and prints from the Art Institute of Chicago.