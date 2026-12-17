"""stwm_utils: the building blocks under semantic STWM (the `stwm` package), kept apart from what is specific
to the semantic generator.

Models      nn (blocks), encoders (frozen ConvNeXt-V2 FCMAE and the alternatives, LatentStats),
            decoder (the causal decoder D), dynamics (P_dyn), sigreg (SIGReg for the JEPA fallback)
Transfer    transfer (Gaussian optimal transport, streaming statistics, noise-gain cap),
            colour (the MKL colour finish in Lab)
Data        data (reading, caching, clip sampling), flow (DIS optical flow, warps, visibility), hub (weights)
Entities    tree (Ward merge trees over the latent grid, cuts, linking across windows),
            memberships (soft entity memberships: random walk, temporal carry)
Training    config (the base config sections), training (the decoder, dynamics and JEPA stages)
Scoring     metrics (PSNR, SSIM, flicker, edges, colour)
Scripts     scripting (logging, contact sheets)

The dataset downloaders are in scripts/ (get_davis.py, get_paintings.py).
"""

__version__ = "0.1.0"
