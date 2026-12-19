"""The encoder E: frames (and the style image) -> latent maps at 1/8 resolution.

STWM needs one encoder that turns both the video and the style image into
clouds of feature vectors living in the same space. Three ways to get it, in the
order this project tries them ("train only when really necessary"):

1. ``convnextv2`` (default): the first two stages of a ConvNeXt-V2 pretrained with
   FCMAE (a fully convolutional masked autoencoder) and used frozen. Open weights,
   self-supervised (no labels), no attention, and, the reason it comes first, its
   pretraining used no colour jitter: MAE-style training only crops and flips. A
   self-supervised encoder becomes invariant to whatever you augment, so a
   colour-jittered encoder would have thrown away the palette that style transfer
   needs. Truncated after stage 1 it is 1.24M parameters (tiny) with a ~220 px
   receptive field at stride 8: the same regime as VGG relu4_1, the classic
   style-transfer layer. Weights: CC-BY-NC 4.0 (research use).
2. ``vicreg_resnet50``: the first layers of a ResNet-50 trained with VICReg, the
   joint-embedding method of the JEPA position paper. Frozen, open weights. Its
   pretraining used colour jitter and grayscale, so it is kept as a comparison,
   not as the default.
3. ``jepa``: this project's own encoder (blur-pooled ConvNeXt, 3.34M) trained from
   scratch as a JEPA world model with SIGReg (``stwm_utils.training.train_jepa``).
   Only needed if a frozen encoder fails the gates (paintings reconstruct badly,
   style statistics look alike across references).

Every encoder takes RGB in [0, 1] and returns raw features; ``LatentStats``
standardises them per channel, which is the space the decoder and the transport map
work in.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .nn import BlurPool, ConvNeXtBlock, Downsample, LayerNorm2d, count_params, swap_grn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VICREG_URL = "https://dl.fbaipublicfiles.com/vicreg/resnet50.pth"


@dataclass
class EncoderInfo:
    channels: int
    stride: int
    frozen: bool
    source: str
    description: str


class Encoder(nn.Module):
    """Base class: forward(x in [0, 1], (B, 3, H, W)) -> (B, C, H / stride, W / stride)."""

    info: EncoderInfo

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """RGB in [0, 1] -> the input statistics the weights were trained with (ImageNet mean / std)."""
        return (x - self.mean) / self.std

    def freeze(self) -> "Encoder":
        """No gradients for the weights, and eval mode for good."""
        return self.requires_grad_(False).eval()

    def train(self, mode: bool = True):  # a frozen encoder stays in eval mode (BatchNorm statistics fixed)
        return super().train(mode and not self.info.frozen)


class ConvNeXtV2Encoder(Encoder):
    """timm ConvNeXt-V2 cut after `stage` (stage 1 = stride 8). Frozen."""

    def __init__(self, variant: str = "convnextv2_tiny.fcmae", stage: int = 1, pretrained: bool = True):
        super().__init__()
        import timm

        from .hub import timm_weights

        # The weights file resolved here (local cache first, download only on a miss) and handed to timm,
        # which would otherwise ask the hub for the latest revision on every load.
        weights = timm_weights(variant) if pretrained else None
        overlay = dict(file=str(weights)) if weights else None
        self.body = timm.create_model(variant, pretrained=pretrained, features_only=True, out_indices=(stage,),
                                      pretrained_cfg_overlay=overlay)
        swap_grn(self.body)  # same maths, about 2x faster encoder on a CPU (stwm_utils/nn.py, FastGRN)
        ch = self.body.feature_info.channels()[-1]
        stride = self.body.feature_info.reduction()[-1]
        self.info = EncoderInfo(
            channels=ch, stride=stride, frozen=True,
            source=f"open weights, timm '{variant}'" + ("" if pretrained else " (RANDOM init: smoke test only)"),
            description=f"ConvNeXt-V2 pretrained with FCMAE (self-supervised masked autoencoding, no colour "
                        f"jitter), cut after stage {stage}: {count_params(self.body) / 1e6:.2f}M parameters, "
                        f"{ch} channels at 1/{stride}.",
        )
        self.freeze()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(self.normalize(x))[-1]


class VICRegResNet50Encoder(Encoder):
    """torchvision ResNet-50 with VICReg weights, cut after layer2 (stride 8, 512 channels). Frozen."""

    def __init__(self, layer: int = 2, pretrained: bool = True, url: str = VICREG_URL):
        super().__init__()
        import torchvision

        r = torchvision.models.resnet50(weights=None)
        if pretrained:
            sd = torch.hub.load_state_dict_from_url(url, map_location="cpu", progress=True)
            sd = sd.get("state_dict", sd)
            sd = {k.removeprefix("module.").removeprefix("backbone."): v for k, v in sd.items()}
            missing, _ = r.load_state_dict(sd, strict=False)
            used = [k for k in missing if k.split(".")[0] in ("conv1", "bn1", *(f"layer{i}" for i in range(1, layer + 1)))]
            if used:
                raise RuntimeError(f"VICReg checkpoint is missing weights the encoder uses: {used[:5]}...")
        layers = [r.conv1, r.bn1, r.relu, r.maxpool] + [getattr(r, f"layer{i}") for i in range(1, layer + 1)]
        self.body = nn.Sequential(*layers)
        ch, stride = {1: 256, 2: 512, 3: 1024}[layer], {1: 4, 2: 8, 3: 16}[layer]
        self.info = EncoderInfo(
            channels=ch, stride=stride, frozen=True,
            source="open weights, VICReg (Bardes, Ponce, LeCun 2022)" + ("" if pretrained else " (RANDOM init)"),
            description=f"Joint-embedding (JEPA-family) ResNet-50 cut after layer{layer}: "
                        f"{count_params(self.body) / 1e6:.2f}M parameters, {ch} channels at 1/{stride}. Pretrained "
                        f"with colour jitter, so expect weaker palette.",
        )
        self.freeze()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(self.normalize(x))


class JEPAEncoder(Encoder):
    """This project's own E: blur-pooled ConvNeXt, /4 at 64 channels (2 blocks), /8 at 256 (6 blocks). 3.34M.

    Trained from scratch by `stwm_utils.training.train_jepa` (next-latent prediction + SIGReg); frozen afterwards.
    """

    def __init__(self, widths: tuple[int, int] = (64, 256), depths: tuple[int, int] = (2, 6), frozen: bool = False):
        super().__init__()
        w0, w1 = widths
        self.stem = nn.Sequential(
            nn.Conv2d(3, w0 // 2, 3, padding=1, padding_mode="reflect"), nn.GELU(), BlurPool(w0 // 2),
            nn.Conv2d(w0 // 2, w0, 3, padding=1, padding_mode="reflect"), BlurPool(w0),
        )
        self.stage0 = nn.Sequential(*[ConvNeXtBlock(w0) for _ in range(depths[0])])
        self.down = Downsample(w0, w1)
        self.stage1 = nn.Sequential(*[ConvNeXtBlock(w1) for _ in range(depths[1])])
        self.norm = LayerNorm2d(w1)
        self.info = EncoderInfo(
            channels=w1, stride=8, frozen=frozen, source="trained in this project (stage 'jepa')",
            description=f"Blur-pooled ConvNeXt, {count_params(self) / 1e6:.2f}M parameters, trained as a JEPA world "
                        f"model (predict the next frame's latent) with SIGReg against collapse. No colour "
                        f"augmentation.",
        )
        if frozen:
            self.freeze()

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Trained from scratch on this data, so a fixed centring is enough."""
        return (x - 0.5) / 0.25

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(self.normalize(x))
        h = self.stage0(h)
        h = self.stage1(self.down(h))
        return self.norm(h)


def build_encoder(kind: str, variant: str = "convnextv2_tiny.fcmae", pretrained: bool = True,
                  checkpoint: str = "", stage: int = 1) -> Encoder:
    """A frozen encoder by kind: convnextv2 (default), vicreg_resnet50, or jepa (needs `checkpoint`)."""
    if kind == "convnextv2":
        return ConvNeXtV2Encoder(variant, stage=stage, pretrained=pretrained)
    if kind == "vicreg_resnet50":
        return VICRegResNet50Encoder(layer=stage + 1, pretrained=pretrained)
    if kind == "jepa":
        enc = JEPAEncoder(frozen=True)
        if checkpoint:
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
            enc.load_state_dict(ck["encoder"])
            enc.info.source = f"trained in this project (stage 'jepa', {checkpoint})"
        elif pretrained:
            raise ValueError("encoder.kind = 'jepa' needs encoder.checkpoint "
                             "(the output of stwm_utils.training.train_jepa)")
        return enc
    raise ValueError(f"unknown encoder kind {kind!r} (convnextv2, vicreg_resnet50, jepa)")


class LatentStats(nn.Module):
    """Per-channel mean and std of the encoder's latents, measured on training data.

    The decoder reads standardised latents, the noise augmentation is in standardised
    units, and the transport map is fitted there too: without it, a few channels with
    large activations would dominate every covariance.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(channels))
        self.register_buffer("std", torch.ones(channels))
        self.register_buffer("fitted", torch.tensor(False))

    @classmethod
    def from_state(cls, channels: int, state: dict) -> "LatentStats":
        """Statistics saved in a checkpoint (their state_dict), for an encoder with `channels` channels."""
        stats = cls(channels)
        stats.load_state_dict(state)
        return stats

    @torch.no_grad()
    def fit(self, latents: list[torch.Tensor]) -> None:
        """Measure mean and std per channel over every position of raw latent maps (B, C, h, w)."""
        z = torch.cat([l.transpose(0, 1).reshape(l.shape[1], -1) for l in latents], 1).double()  # (C, N)
        self.mean.copy_(z.mean(1).float())
        self.std.copy_(z.std(1).clamp_min(1e-4).float())
        self.fitted.fill_(True)

    def norm(self, z: torch.Tensor) -> torch.Tensor:
        """Raw latents (B, C, h, w) or (B, T, C, h, w) -> standardised."""
        shape = (1, -1, 1, 1) if z.dim() == 4 else (1, 1, -1, 1, 1)
        return (z - self.mean.view(shape)) / self.std.view(shape)

    def denorm(self, z: torch.Tensor) -> torch.Tensor:
        shape = (1, -1, 1, 1) if z.dim() == 4 else (1, 1, -1, 1, 1)
        return z * self.std.view(shape) + self.mean.view(shape)
