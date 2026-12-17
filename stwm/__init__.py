"""Semantic STWM v1.0: the Style Transfer World Model turning each object into its analogue in the style's world.

v0.1's frozen encoder and trained decoder, unchanged; in between, each entity of a frame (the
background included) keeps its coarse latent bands inside its own mask, and a small convolutional
generator, conditioned on an orderless world code taken from the reference, writes the finer bands.
The generator learns without labels or pairs: reconstruction with an image's own world code, and a
world critic plus a patch critic when the code comes from another image. No attention, no
transformers, no diffusion: one forward pass per frame.

What is specific to v1.0 lives here; the encoder, decoder, entity tree, data, metrics and the decoder
training stage come from the shared package stwm_utils in ../utils.
"""

import sys
from pathlib import Path

try:
    import stwm_utils  # noqa: F401  installed by `uv sync` (path dependency ../utils)
except ImportError:  # run without installing: use the copy next to this folder
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils"))

from stwm_utils.hub import load_env  # noqa: E402

__version__ = "1.0.0"

# HF_TOKEN and HF_HUB_CACHE from this folder's .env, before anything imports huggingface_hub (stwm_utils/hub.py).
load_env(Path(__file__).resolve().parents[1] / ".env")
