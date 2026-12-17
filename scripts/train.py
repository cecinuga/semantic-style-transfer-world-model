"""Train semantic STWM v1.0's modules, each stage live in the trainboard dashboard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stwm.config import load_config  # noqa: E402  (importing stwm also finds ../utils when it is not installed)
from stwm.semantic import train_semantic  # noqa: E402
from stwm_utils.training import train_decoder  # noqa: E402

EXAMPLES = """examples:
  uv run scripts/train.py decoder                                    # the decoder D (v0.1's stage)
  uv run scripts/train.py semantic --decoder checkpoints/decoder.pt  # the semantic generator G
  uv run scripts/train.py semantic --resume checkpoints/semantic/<run id>/last.pt
  uv run scripts/train.py decoder --config configs/smoke.toml && \\
  uv run scripts/train.py semantic --config configs/smoke.toml --decoder checkpoints/smoke/decoder.pt"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_argument_group("stage")
    what.add_argument("stage", choices=["decoder", "semantic"],
                      help="decoder: the decoder D (a v0.1 or v0.2 decoder.pt works unchanged); semantic: the "
                           "generator G and its two critics, on top of a decoder checkpoint")
    conf = p.add_argument_group("configuration")
    conf.add_argument("--config", default="configs/semantic.toml", metavar="PATH",
                      help="config file; every key and its default is in stwm/config.py and "
                           "../utils/stwm_utils/config.py. Default: %(default)s")
    conf.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                      help="override a config value, e.g. --set semantic.steps=500 (repeatable). Default: none")
    ck = p.add_argument_group("checkpoints")
    ck.add_argument("--decoder", default="checkpoints/decoder.pt", metavar="PATH",
                    help="semantic stage: the decoder checkpoint that gives the encoder, the latent statistics "
                         "and D. Default: %(default)s")
    ck.add_argument("--resume", default=None, metavar="PATH",
                    help="continue a stage from its last.pt (same dashboard run). Default: start fresh")
    a = p.parse_args(argv)
    if a.stage == "semantic" and not a.resume and not Path(a.decoder).exists():
        p.error(f"no decoder checkpoint at {a.decoder}: train one with `train.py decoder` or pass --decoder PATH")
    if a.resume and not Path(a.resume).exists():
        p.error(f"no checkpoint at {a.resume}")
    return a


def main() -> None:
    a = parse_args()
    cfg = load_config(a.config, a.overrides)
    if a.stage == "decoder":
        out = train_decoder(cfg, resume=a.resume)
    else:
        out = train_semantic(cfg, decoder_ckpt=a.decoder, resume=a.resume)
    print(f"checkpoint: {out}")


if __name__ == "__main__":
    main()
