"""Benchmark judges: the scores published video style transfer papers report, computed one way for every method.

Time     warping error (Lai et al., ECCV 2018) between frame t and frame t + gap, gap 1 and 10;
         flow is Sintel's ground truth when the clip has it, DIS otherwise; long gaps chain one-frame flows.
Content  LPIPS (Zhang et al., CVPR 2018, AlexNet), CFSD (VGG19 relu3_1 self-similarity, as in StyleID, CVPR 2024).
Style    Gram loss (VGG19), and FID with the art-trained Inception of ArtFID (Wright and Ommer, 2022).

Every network here is a judge, never STWM's own encoder: at alpha 1 the transport matches the
style's mean and covariance in that encoder's space by construction, so a score measured there
would read near-perfect whatever the decoder draws. The judges' weights are downloaded once and
checked by SHA-256 (except the Inception, which the Hugging Face hub addresses by content).
`pretrained=False` builds every judge with random weights: for tests only, its numbers mean nothing.
"""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .flow import ClipFlow, dis_clip_flow, warp  # noqa: F401  (ClipFlow, dis_clip_flow: re-exported)

log = logging.getLogger(__name__)

# url, sha256 of the file
WEIGHTS = {
    # VGG19 normalised for style transfer (Huang and Belongie's AdaIN release; also the Gram judge's VGG)
    "vgg_normalised": ("https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/vgg_normalised.pth",
                       "804ca2835ecf7539f0cd2a7ac3c18ce81e6f8468969ae7117ac0c148d286bb4a"),
    "adain_decoder": ("https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/decoder.pth",
                      "379ca41d59f3a37eed3599bbbc2560c19da5c458870a5ffd3a9dd41aa88f9472"),
    # LPIPS v0.1 linear calibration layers for AlexNet (the AlexNet itself comes from torchvision)
    "lpips_alex": ("https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/alex.pth",
                   "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"),
}
ART_INCEPTION = ("matthias-wright/art_inception", "art_inception.pth")  # ArtFID's Inception-v3, on the HF hub


def fetch(name: str) -> dict:
    """The state dict of WEIGHTS[name]: downloaded once into torch's hub cache, SHA-256 checked, loaded as tensors only."""
    url, sha = WEIGHTS[name]
    path = Path(torch.hub.get_dir()) / "checkpoints" / "stwm-bench" / url.rsplit("/", 1)[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        log.warning("judge weights %s: downloading %s", name, url)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha:
        raise RuntimeError(f"{path}: SHA-256 {digest} is not the expected {sha}; delete the file to download it again")
    return torch.load(path, map_location="cpu", weights_only=True)


def _batches(frames: np.ndarray, n: int):
    """RGB uint8 (T, H, W, 3) -> float (n, 3, H, W) tensors in [0, 1], n frames at a time."""
    for i in range(0, len(frames), n):
        yield torch.from_numpy(np.ascontiguousarray(frames[i:i + n])).permute(0, 3, 1, 2).float() / 255


# ---------------------------------------------------------------------------------------------- time

def warping_error(frames: np.ndarray, cf: ClipFlow, gap: int = 1) -> float:
    """Warping error of RGB uint8 frames (T, H, W, 3) at a gap: mean over t of the squared RGB distance
    (pixels in [0, 1], summed over channels) between frame t and frame t + gap warped back, over visible pixels.
    With gap 1 this is E_warp of Lai et al.; lower is steadier."""
    errs = []
    for t, (fl, ok) in enumerate(cf.chain(gap)):
        if t + gap >= len(frames) or not ok.any():
            continue
        a = frames[t].astype(np.float32) / 255
        b = warp(frames[t + gap].astype(np.float32) / 255, fl)
        errs.append(float(((a - b) ** 2).sum(-1)[ok].mean()))
    return float(np.mean(errs)) if errs else float("nan")


# ---------------------------------------------------------------------------------------------- VGG

# vgg_normalised: (in, out) of each 3x3 conv, "M" a max-pool; preceded by a 1x1 conv that turns RGB in [0, 1]
# into the mean-subtracted 0-255 BGR the original Caffe VGG19 expects.
_VGG_CFG = [(3, 64), (64, 64), "M", (64, 128), (128, 128), "M", (128, 256), (256, 256), (256, 256), (256, 256), "M",
            (256, 512), (512, 512), (512, 512), (512, 512), "M", (512, 512)]
RELU = {"relu1_1": 4, "relu2_1": 11, "relu3_1": 18, "relu4_1": 31, "relu5_1": 44}  # end index in vgg_normalised


def vgg_normalised(upto: str = "relu5_1", pretrained: bool = True) -> nn.Sequential:
    """VGG19 up to a ReLU, laid out exactly as AdaIN's vgg_normalised.pth so its weights load by index."""
    layers: list[nn.Module] = [nn.Conv2d(3, 3, 1)]
    for c in _VGG_CFG:
        if c == "M":
            layers.append(nn.MaxPool2d(2, 2, ceil_mode=True))
        else:
            layers += [nn.ReflectionPad2d(1), nn.Conv2d(*c, 3), nn.ReLU()]
    net = nn.Sequential(*layers[:RELU[upto]])
    if pretrained:
        keep = {k: v for k, v in fetch("vgg_normalised").items() if int(k.split(".")[0]) < RELU[upto]}
        net.load_state_dict(keep)
    return net.eval().requires_grad_(False)


class VGGJudge:
    """Gram loss (style) and CFSD (content structure), both on the normalised VGG19."""

    def __init__(self, pretrained: bool = True, batch: int = 2):
        self.net, self.batch = vgg_normalised("relu5_1", pretrained), batch
        ends = list(RELU.values())
        self.cuts = list(zip([0] + ends[:-1], ends))

    @torch.no_grad()
    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """(N, 3, H, W) in [0, 1] -> activations at relu1_1 ... relu5_1."""
        out = []
        for lo, hi in self.cuts:
            x = self.net[lo:hi](x)
            out.append(x)
        return out

    @staticmethod
    def _gram(f: torch.Tensor) -> torch.Tensor:
        n, c, h, w = f.shape
        f = f.reshape(n, c, h * w)
        return f @ f.transpose(1, 2) / (h * w)

    def style_grams(self, style: np.ndarray) -> list[torch.Tensor]:
        """The Gram matrices of a style image (h, w, 3) uint8, one per layer."""
        return [self._gram(f) for f in self.features(next(_batches(style[None], 1)))]

    def gram_loss(self, frames: np.ndarray, grams: list[torch.Tensor]) -> np.ndarray:
        """Per frame: mean over the five layers of the mean squared difference between the frame's Gram matrix
        (F F^T / HW) and the style's. Lower = closer style statistics."""
        out = []
        for x in _batches(frames, self.batch):
            per_layer = [((self._gram(f) - g) ** 2).mean((1, 2)) for f, g in zip(self.features(x), grams)]
            out.append(torch.stack(per_layer).mean(0))
        return torch.cat(out).numpy()

    @torch.no_grad()
    def cfsd(self, content: np.ndarray, frames: np.ndarray, rows: int = 1024) -> np.ndarray:
        """Per frame pair: CFSD = mean over positions i of KL(S_c[i] || S_o[i]), S = row softmax of F F^T / C, F the
        relu3_1 features (positions x C channels). Measures whether each patch still resembles the same other
        patches, i.e. structure, whatever the colours. Lower = closer.

        The papers that define CFSD give no softmax temperature. Raw products saturate it (each row is
        one-hot: 0.03 nats of entropy out of 8.8 on a 512 x 216 photo, and the scores run into the
        hundreds); dividing by C leaves informative rows (6.6 nats). Compare CFSD within this benchmark only."""
        out = []
        for xc, xo in zip(_batches(content, 1), _batches(frames, 1)):
            fc, fo = (self.net[:RELU["relu3_1"]](x)[0] for x in (xc, xo))
            c = fc.shape[0]
            fc, fo = (f.reshape(c, -1).T / c**0.5 for f in (fc, fo))  # (N, C): products come out divided by C
            kl = 0.0
            for i in range(0, fc.shape[0], rows):
                lc = F.log_softmax(fc[i:i + rows] @ fc.T, dim=1)
                lo = F.log_softmax(fo[i:i + rows] @ fo.T, dim=1)
                kl += float((lc.exp() * (lc - lo)).sum())
            out.append(kl / fc.shape[0])
        return np.array(out)


# ---------------------------------------------------------------------------------------------- LPIPS

class LPIPSJudge:
    """LPIPS v0.1 with AlexNet (Zhang et al., 2018), the content term of ArtFID: same numbers as the `lpips`
    package's LPIPS(net='alex'), without the dependency. 0 = identical; higher = more perceptually different."""

    SHIFT = torch.tensor([-0.030, -0.088, -0.188]).view(1, 3, 1, 1)
    SCALE = torch.tensor([0.458, 0.448, 0.450]).view(1, 3, 1, 1)

    def __init__(self, pretrained: bool = True, batch: int = 4):
        import torchvision

        alex = torchvision.models.alexnet(weights="IMAGENET1K_V1" if pretrained else None).features
        self.slices = [alex[0:2], alex[2:5], alex[5:8], alex[8:10], alex[10:12]]
        self.lins = []
        state = fetch("lpips_alex") if pretrained else None
        for k, ch in enumerate((64, 192, 384, 256, 256)):
            lin = nn.Conv2d(ch, 1, 1, bias=False)
            if state is not None:
                lin.weight.data.copy_(state[f"lin{k}.model.1.weight"])
            else:
                nn.init.uniform_(lin.weight, 0, 0.1)
            self.lins.append(lin.eval())
        for s in self.slices:
            s.eval().requires_grad_(False)
        self.batch = batch

    @torch.no_grad()
    def _feats(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = ((2 * x - 1) - self.SHIFT) / self.SCALE
        out = []
        for s in self.slices:
            x = s(x)
            out.append(x / (x.pow(2).sum(1, keepdim=True).sqrt() + 1e-10))
        return out

    @torch.no_grad()
    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Per frame LPIPS between RGB uint8 stacks a and b of the same shape."""
        out = []
        for xa, xb in zip(_batches(a, self.batch), _batches(b, self.batch)):
            d = sum(lin((fa - fb) ** 2).mean((1, 2, 3)) for lin, fa, fb in zip(self.lins, self._feats(xa), self._feats(xb)))
            out.append(d)
        return torch.cat(out).numpy()


# ---------------------------------------------------------------------------------------------- ArtFID

class ArtInception:
    """2048-dimensional features of the Inception-v3 that ArtFID trained on 241K artworks (artist and period
    labels): images in [0, 1], native size, no normalisation, as the art-fid package feeds them."""

    def __init__(self, pretrained: bool = True, batch: int = 4):
        import torchvision

        net = torchvision.models.Inception3(aux_logits=False, transform_input=False, init_weights=not pretrained)
        if pretrained:
            from .hub import hub_file

            state = torch.load(hub_file(*ART_INCEPTION[:1], [ART_INCEPTION[1]]), map_location="cpu", weights_only=True)
            state = {k: v for k, v in state.items() if not k.startswith(("fc", "AuxLogits"))}
            missing, unexpected = net.load_state_dict(state, strict=False)
            if unexpected or any(not k.startswith("fc.") for k in missing):
                raise RuntimeError(f"art Inception weights do not fit: missing {missing}, unexpected {unexpected}")
        net.fc = nn.Identity()
        self.net, self.batch = net.eval().requires_grad_(False), batch

    @torch.no_grad()
    def __call__(self, frames: np.ndarray) -> np.ndarray:
        """RGB uint8 (N, H, W, 3), all one size -> (N, 2048) float64 features."""
        return torch.cat([self.net(x) for x in _batches(frames, self.batch)]).double().numpy()


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    """FID between feature sets a (na, d) and b (nb, d): |mu_a - mu_b|^2 + tr(Sa) + tr(Sb) - 2 tr sqrt(Sa Sb).

    Exact for any set sizes without a d x d square root: with Sa = A^T A and Sb = B^T B (A, B the centred
    sets over sqrt(n - 1)), the non-zero eigenvalues of Sa Sb are those of (A B^T)(A B^T)^T, so
    tr sqrt(Sa Sb) is the sum of the singular values of the small na x nb matrix A B^T. A style set of
    10 images makes Sb rank 9 at most: the classic scipy sqrtm route then needs an epsilon fudge, this one does not.
    """
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    A = (a - a.mean(0)) / np.sqrt(max(len(a) - 1, 1))
    B = (b - b.mean(0)) / np.sqrt(max(len(b) - 1, 1))
    if len(a) > a.shape[1]:                      # reduce a tall set to d rows: same Gram, same singular values
        A = np.linalg.qr(A, mode="r")
    if len(b) > b.shape[1]:
        B = np.linalg.qr(B, mode="r")
    cross = np.linalg.svd(A @ B.T, compute_uv=False).sum()
    diff = a.mean(0) - b.mean(0)
    return float(diff @ diff + (A * A).sum() + (B * B).sum() - 2 * cross)


# ---------------------------------------------------------------------------------------------- statistics

def bootstrap_ci(values: np.ndarray, n: int = 1000, seed: int = 0, stat=np.mean) -> tuple[float, float, float]:
    """(statistic, 2.5th percentile, 97.5th percentile) of `stat` over `n` resamples of `values` with replacement.
    Pass paired differences to get the interval of a difference between two methods."""
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return float(stat(v)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
