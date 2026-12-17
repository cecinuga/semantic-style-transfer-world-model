"""stwm_utils: the code every STWM version shares.

Models      nn (blocks), encoders (frozen ConvNeXt-V2 FCMAE and the alternatives, LatentStats),
            decoder (the causal decoder D), dynamics (P_dyn), sigreg (SIGReg for the JEPA fallback)
Transfer    transfer (Gaussian optimal transport, streaming statistics, noise-gain cap),
            colour (the MKL colour finish in Lab)
Data        data (reading, caching, clip sampling), flow (DIS optical flow, warps, visibility), hub (weights)
Entities    tree (Ward merge trees over the latent grid, cuts, linking across windows),
            memberships (soft entity memberships: random walk, temporal carry, guided filter)
Training    config (shared config sections), training (the decoder, dynamics and JEPA stages)
Scoring     metrics (PSNR, SSIM, flicker, edges, colour), judges and baselines (the benchmark's),
            evaluation (the gate check), bench (the Sintel benchmark harness)
Scripts     scripting (logging, style-strength options, contact sheets)

The dataset downloaders sit next to this package, in utils/scripts/.
"""

__version__ = "0.1.0"
