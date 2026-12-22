"""Semantic STWM v1.2: the Style Transfer World Model turning each object into its analogue in the style's world.

A frozen open-weight encoder and a trained decoder; in between, each entity of a frame (the
background included) keeps its coarse latent bands inside its own mask, and a small convolutional
generator, conditioned on an orderless world code taken from the reference, writes the finer bands:
the detail the shape predicts, and how much of a zero-weight texture of the world to leave where the
shape decides nothing. It learns without labels, pairs or a critic, from one loss: an energy score
inside each image. No attention, no transformers, no diffusion: one forward pass per frame.

What is specific to the semantic generator lives here; the encoder, decoder, entity tree, data,
metrics and the decoder training stage are the building blocks in stwm_utils, next to this package.
"""

from pathlib import Path

from stwm_utils.hub import load_env

__version__ = "1.2.0"

# HF_TOKEN and HF_HUB_CACHE from the repository's .env, before anything imports huggingface_hub (stwm_utils/hub.py).
load_env(Path(__file__).resolve().parents[1] / ".env")
