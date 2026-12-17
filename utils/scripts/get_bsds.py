"""Download BSDS500 images with their human segmentations, for grouping benchmarks. Needs only the standard library.
By default it writes into the repository's datasets/ folder, wherever it runs; folders given on the
command line are relative to where it runs (the examples below run from an STWM version's folder).

  python ../utils/scripts/get_bsds.py                          # the 100 validation images -> datasets/bsds/val
  python ../utils/scripts/get_bsds.py --split test             # the 200 test images
  python ../utils/scripts/get_bsds.py --ids 101085 101087      # only these images

Files come from the BSDS500 mirror on GitHub (github.com/BIDS/BSDS500): <id>.jpg and <id>.mat, the
.mat holding every annotator's segmentation. The Berkeley Segmentation Dataset (Arbelaez, Maire,
Fowlkes and Malik) is for research use; see its site for terms.
"""

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

# The repository's datasets/ folder (this file is utils/scripts/<name>.py), so the default output
# does not depend on the folder the script is run from.
DATASETS = Path(__file__).resolve().parents[2] / "datasets"

REPO = "BIDS/BSDS500"
RAW = f"https://raw.githubusercontent.com/{REPO}/master/BSDS500/data"
API = f"https://api.github.com/repos/{REPO}/contents/BSDS500/data/images"


def fetch(url: str, dst: Path, tries: int = 3) -> bool:
    """Download url to dst (via a temporary file); False on a 404, raises after `tries` other failures."""
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            tmp = dst.with_suffix(dst.suffix + ".part")
            tmp.write_bytes(data)
            tmp.rename(dst)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            if i == tries - 1:
                raise
        except OSError:
            if i == tries - 1:
                raise
        time.sleep(2 * (i + 1))
    return False


def list_ids(split: str) -> list[str]:
    """Image ids of a split, from the GitHub contents API (one request)."""
    req = urllib.request.Request(f"{API}/{split}", headers={"Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        items = json.load(r)
    return sorted(i["name"][:-4] for i in items if i["name"].endswith(".jpg"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = p.add_argument_group("which images")
    which.add_argument("--split", choices=["val", "test", "train"], default="val",
                       help="BSDS500 split (default: %(default)s)")
    which.add_argument("--ids", nargs="+", default=None, metavar="ID",
                       help="only these image ids (default: every image of the split, listed through the GitHub API)")
    out = p.add_argument_group("output")
    out.add_argument("--out", default=None, metavar="DIR", help=f"where they go (default: {DATASETS / 'bsds'}/<split>)")
    a = p.parse_args()
    dst = Path(a.out) if a.out else DATASETS / "bsds" / a.split
    dst.mkdir(parents=True, exist_ok=True)
    ids = a.ids or list_ids(a.split)
    got, missing = 0, []
    for n, i in enumerate(ids, 1):
        ok = True
        for sub, ext in (("images", ".jpg"), ("groundTruth", ".mat")):
            f = dst / f"{i}{ext}"
            if not f.exists():
                ok &= fetch(f"{RAW}/{sub}/{a.split}/{i}{ext}", f)
        got += ok
        if not ok:
            missing.append(i)
        print(f"[{n}/{len(ids)}] {i}{'' if ok else ' (missing on the mirror)'}", flush=True)
    print(f"{got} images with segmentations in {dst}" + (f"; missing: {' '.join(missing)}" if missing else ""))
    if not got:
        sys.exit(1)


if __name__ == "__main__":
    main()
