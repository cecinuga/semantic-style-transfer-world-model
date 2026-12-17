"""Download MPI Sintel training clips with their ground-truth optical flow, for benchmark.py. Needs numpy and OpenCV.
By default it writes into the repository's datasets/ folder, wherever it runs; folders given on the
command line are relative to where it runs (the examples below run from an STWM version's folder).

  python ../utils/scripts/get_sintel.py                          # the 10 benchmark clips -> datasets/sintel/clips
  python ../utils/scripts/get_sintel.py --sequences all          # all 23 training sequences (1,064 frames)
  python ../utils/scripts/get_sintel.py --sequences alley_2 market_2 --frames 20
  python ../utils/scripts/get_sintel.py --list                   # the names of all sequences

MPI Sintel (Butler et al., sintel.is.tue.mpg.de): see the README inside each archive for its terms.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from get_davis import open_zip  # the same HTTP range reader: only the clips asked for are fetched

# The repository's datasets/ folder (this file is utils/scripts/<name>.py), so the default output
# does not depend on the folder the script is run from.
DATASETS = Path(__file__).resolve().parents[2] / "datasets"

MIRRORS = {"eu": "http://files.is.tue.mpg.de/sintel/", "us": "http://sintel.cs.washington.edu/"}
IMAGES = "MPI-Sintel-training_images.zip"    # 1.7 GB: albedo, clean and final passes
EXTRAS = "MPI-Sintel-training_extras.zip"    # 3.1 GB: flow, occlusion and invalid-pixel maps
# Ten 50-frame sequences across all scene types (CCPL's protocol: 10 clips x 50 frames; it does not
# name its clips, so this choice is ours).
DEFAULT = ["alley_2", "ambush_5", "bamboo_2", "bandage_1", "cave_4", "market_2", "mountain_1", "shaman_3",
           "sleeping_2", "temple_2"]
ENTRY = re.compile(r"(?:^|/)training/(final|clean|flow|occlusions|invalid)/([^/]+)/frame_(\d+)\.(png|flo)$")
FLO_MAGIC = 202021.25


def read_flo(data: bytes) -> np.ndarray:
    """A Middlebury .flo file -> (H, W, 2) float32 flow in pixels: pixel (x, y) of frame t moves to
    (x + u, y + v) in frame t + 1."""
    if np.frombuffer(data[:4], "<f4")[0] != FLO_MAGIC:
        raise ValueError("not a .flo file (bad magic number)")
    w, h = np.frombuffer(data[4:12], "<i4")
    return np.frombuffer(data[12:12 + 8 * w * h], "<f4").reshape(h, w, 2).copy()


def write_flo(path: Path, flow: np.ndarray) -> None:
    """(H, W, 2) float flow -> a .flo file (for tests and round trips)."""
    h, w = flow.shape[:2]
    path.write_bytes(np.array([FLO_MAGIC], "<f4").tobytes() + np.array([w, h], "<i4").tobytes()
                     + flow.astype("<f4").tobytes())


def entries(zf) -> dict[tuple[str, str], dict[int, object]]:
    """{(kind, sequence): {frame number: ZipInfo}} for every Sintel training file in the zip."""
    out: dict[tuple[str, str], dict[int, object]] = {}
    for info in zf.infolist():
        m = ENTRY.search(info.filename)
        if m:
            out.setdefault((m.group(1), m.group(2)), {})[int(m.group(3))] = info
    return out


def prefetch(remote, infos: list) -> None:
    """Fetch a group of zip members with one range request when they sit close together in the zip."""
    if remote is None or not infos:
        return
    start = min(i.header_offset for i in infos)
    end = max(i.header_offset + i.compress_size for i in infos) + 1024
    if end - start < 3 * sum(i.compress_size for i in infos) + (1 << 20):  # not scattered across the archive
        remote.prefetch(start, end)


def mask(data: bytes) -> np.ndarray:
    """A Sintel occlusion or invalid map (PNG, white = flagged) -> bool (H, W)."""
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) > 127


def save_clip(name: str, out: Path, img_zip, img_remote, ex_zip, ex_remote, img_idx, ex_idx, pas: str,
              frames: int) -> int:
    """Write one sequence: frames/*.png (copied as they are in the zip, no re-encoding) and flow.npz with
    the forward flow (float16), the occlusion map and the invalid-pixel map of every frame but the last."""
    imgs = img_idx[(pas, name)]
    nums = sorted(imgs)[:frames if frames > 0 else None]
    kinds = {k: ex_idx.get((k, name), {}) for k in ("flow", "occlusions", "invalid")}
    pairs = nums[:-1]  # the flow of frame t goes to t + 1, so the last frame has none
    for k in ("flow", "occlusions"):
        missing = [n for n in pairs if n not in kinds[k]]
        if missing:
            sys.exit(f"{name}: the extras zip has no {k} for frames {missing[:5]}")
    dst = out / name
    (dst / "frames").mkdir(parents=True, exist_ok=True)
    prefetch(img_remote, [imgs[n] for n in nums])
    for i, n in enumerate(nums):
        (dst / "frames" / f"frame_{i + 1:04d}.png").write_bytes(img_zip.read(imgs[n]))
    flows, occ, inv = [], [], []
    for k in ("flow", "occlusions", "invalid"):
        prefetch(ex_remote, [kinds[k][n] for n in pairs if n in kinds[k]])
    for n in pairs:
        f = read_flo(ex_zip.read(kinds["flow"][n]))
        flows.append(f.astype(np.float16))
        occ.append(mask(ex_zip.read(kinds["occlusions"][n])))
        inv.append(mask(ex_zip.read(kinds["invalid"][n])) if n in kinds["invalid"] else np.zeros(f.shape[:2], bool))
    np.savez_compressed(dst / "flow.npz", flow=np.stack(flows), occluded=np.stack(occ), invalid=np.stack(inv))
    (dst / "meta.json").write_text(json.dumps({"sequence": name, "pass": pas, "frames": len(nums),
                                               "source": "MPI Sintel training set"}, indent=1))
    return len(nums)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = p.add_argument_group("which clips")
    which.add_argument("--sequences", nargs="+", default=DEFAULT, metavar="NAME",
                       help="sequence names, as --list prints them, or 'all' (default: the 10 benchmark clips)")
    which.add_argument("--frames", type=int, default=0, metavar="N",
                       help="first N frames of each sequence, 0 = all of them (default: %(default)s)")
    which.add_argument("--pass", dest="pas", choices=["final", "clean"], default="final",
                       help="final has motion blur, fog and lighting effects; clean has none (default: %(default)s)")
    which.add_argument("--list", action="store_true", help="print the names of all sequences and exit")
    out = p.add_argument_group("output and source")
    out.add_argument("--out", default=DATASETS / "sintel" / "clips", metavar="DIR", help="where the clips go (default: %(default)s)")
    out.add_argument("--mirror", choices=sorted(MIRRORS), default="eu",
                     help="download server: eu (Tuebingen) or us (Washington) (default: %(default)s)")
    out.add_argument("--cache", default=DATASETS / "sintel" / "zip", metavar="DIR",
                     help="where the whole zips go if the server does not do range requests (default: %(default)s)")
    a = p.parse_args()

    img_zip, img_remote = open_zip(MIRRORS[a.mirror] + IMAGES, Path(a.cache))
    img_idx = entries(img_zip)
    seqs = sorted(s for k, s in img_idx if k == a.pas)
    if a.list:
        print(" ".join(seqs))
        return
    names = seqs if a.sequences == ["all"] else a.sequences
    unknown = [s for s in names if s not in seqs]
    if unknown:
        sys.exit(f"not in the {a.pas} pass: {', '.join(unknown)}. Run with --list to see the names.")
    out = Path(a.out)
    todo = [s for s in names if not (out / s / "flow.npz").exists()]
    for s in sorted(set(names) - set(todo)):
        print(f"{out / s} exists, skipped")
    if not todo:
        return
    ex_zip, ex_remote = open_zip(MIRRORS[a.mirror] + EXTRAS, Path(a.cache))
    ex_idx = entries(ex_zip)
    for name in todo:
        n = save_clip(name, out, img_zip, img_remote, ex_zip, ex_remote, img_idx, ex_idx, a.pas, a.frames)
        print(f"{out / name}: {n} frames, {n - 1} flow fields")


if __name__ == "__main__":
    main()
