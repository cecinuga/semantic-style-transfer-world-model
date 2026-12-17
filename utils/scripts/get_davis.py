"""Download DAVIS 2017 clips into datasets/davis/train/videos as MJPG .avi. Standalone: needs only numpy and OpenCV.
DAVIS 2017 comes as three zips, the splits: trainval (90 clips, the default), test-dev and test-challenge
(30 each); --split picks which ones the clips come from.
By default it writes into the repository's datasets/ folder, wherever it runs; folders given on the
command line are relative to where it runs (the examples below run from an STWM version's folder).

  python ../utils/scripts/get_davis.py                                  # 12 calm clips -> datasets/davis/train/videos
  python ../utils/scripts/get_davis.py --count 30                       # 30 clips: the 12 calm ones, then A to Z
  python ../utils/scripts/get_davis.py --count 6 --out ../datasets/davis/test/videos --exclude ../datasets/davis/train/videos   # a test set
  python ../utils/scripts/get_davis.py --list                           # names of the 90 trainval clips
  python ../utils/scripts/get_davis.py --split all --count 150          # all of DAVIS 2017, from the three zips

DAVIS (Pont-Tuset et al., davischallenge.org) is for research use; see its site for terms.
"""

import argparse
import io
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

# The repository's datasets/ folder (this file is utils/scripts/<name>.py), so the default output
# does not depend on the folder the script is run from.
DATASETS = Path(__file__).resolve().parents[2] / "datasets"

# The DAVIS 2017 480p zips, by split. The test splits come without full annotations, which STWM does not use.
SPLITS = {s: f"https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-{s}-480p.zip"
          for s in ("trainval", "test-dev", "test-challenge")}
FPS = 24  # DAVIS frames are 24 fps
# Calm camera, natural scenes, little motion blur: good clips for a flicker test.
DEFAULT = ["bear", "blackswan", "boat", "camel", "car-shadow", "cows",
           "elephant", "flamingo", "goat", "mallard-water", "rhino", "train"]
BLOCK = 1 << 20
FRAME = re.compile(r"(?:^|/)JPEGImages/480p/([^/]+)/(\d+)\.jpg$")


class NoRanges(Exception):
    """The server does not answer HTTP Range requests."""


class RemoteZip(io.RawIOBase):
    """A read-only, seekable view of a file on an HTTP server, fetched in 1 MiB blocks with Range requests."""

    def __init__(self, url: str):
        self.url, self.pos, self.blocks = url, 0, {}
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            if r.headers.get("Accept-Ranges", "").lower() != "bytes":
                raise NoRanges("server does not advertise byte ranges")
            self.size = int(r.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def prefetch(self, start: int, end: int) -> None:
        """Fetch every missing block in [start, end) with one request."""
        first, last = start // BLOCK, min(end, self.size - 1) // BLOCK
        missing = [b for b in range(first, last + 1) if b not in self.blocks]
        if not missing:
            return
        lo, hi = missing[0] * BLOCK, min((missing[-1] + 1) * BLOCK, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{hi}"})
        with urllib.request.urlopen(req, timeout=300) as r:
            if r.status != 206:
                raise NoRanges(f"server answered {r.status} to a range request")
            data = r.read()
        for b in range(missing[0], missing[-1] + 1):
            self.blocks[b] = data[(b - missing[0]) * BLOCK:(b - missing[0] + 1) * BLOCK]

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        self.prefetch(self.pos, self.pos + n)
        out = bytearray()
        while len(out) < n:
            b, off = divmod(self.pos, BLOCK)
            chunk = self.blocks[b][off:off + n - len(out)]
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def readinto(self, buf) -> int:
        data = self.read(len(buf))
        buf[:len(data)] = data
        return len(data)


def open_zip(url: str, cache: Path) -> tuple[zipfile.ZipFile, RemoteZip | None]:
    """The zip read in place with Range requests or, if the server cannot do ranges, downloaded once into
    `cache`. Returns the zip and the remote reader (None when the zip is local).

    DAVIS ships every clip as a folder of JPEG frames inside one zip of several hundred MB. A zip keeps
    its table of contents at the very end, so reading it in place costs that table plus the bytes of
    the clips actually asked for, a few MB each.
    """
    local = cache / url.rsplit("/", 1)[-1]
    if not local.exists():
        try:
            remote = RemoteZip(url)
            return zipfile.ZipFile(remote), remote
        except NoRanges as e:
            print(f"no range requests ({e}): downloading the whole zip once to {local}")
            cache.mkdir(parents=True, exist_ok=True)
            tmp = local.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
                total, done = int(r.headers.get("Content-Length", 0)), 0
                while chunk := r.read(BLOCK):
                    f.write(chunk)
                    done += len(chunk)
                    print(f"\r  {done / 2**20:.0f}/{total / 2**20:.0f} MiB", end="", flush=True)
            print()
            tmp.rename(local)
    return zipfile.ZipFile(local), None


def frames_by_sequence(zf: zipfile.ZipFile) -> dict[str, list[zipfile.ZipInfo]]:
    """The JPEG frames of every 480p sequence in the zip, in frame order."""
    seqs: dict[str, list[zipfile.ZipInfo]] = {}
    for info in zf.infolist():
        m = FRAME.search(info.filename)
        if m:
            seqs.setdefault(m.group(1), []).append(info)
    for infos in seqs.values():
        infos.sort(key=lambda i: int(FRAME.search(i.filename).group(2)))
    return seqs


def open_sources(urls: list[str], cache: Path) -> tuple[dict[str, list[zipfile.ZipInfo]],
                                                         dict[str, tuple[zipfile.ZipFile, RemoteZip | None]]]:
    """Open every zip and merge their sequences. Returns the frames of each sequence and, for each sequence,
    the zip it is in with that zip's remote reader (None when the zip is local). Exits if two zips hold a
    sequence of the same name, since both would be written to the same file."""
    seqs: dict[str, list[zipfile.ZipInfo]] = {}
    source: dict[str, tuple[zipfile.ZipFile, RemoteZip | None]] = {}
    for url in urls:
        zf, remote = open_zip(url, cache)
        for name, infos in frames_by_sequence(zf).items():
            if name in seqs:
                sys.exit(f"sequence {name} is in more than one of the zips: {', '.join(urls)}")
            seqs[name], source[name] = infos, (zf, remote)
    return seqs, source


def write_clip(zf: zipfile.ZipFile, infos: list[zipfile.ZipInfo], path: Path, fps: float, quality: int) -> int:
    """Write the frames to an MJPG .avi at this JPEG quality; returns the number of frames.

    MJPG, not mp4, on purpose: MJPG stores every frame as its own JPEG, while an mp4 codec predicts each
    frame from its neighbours, and its compression artefacts change from frame to frame. That is a
    flicker of its own, and flicker is what the evaluation measures.
    """
    writer = None
    for info in infos:
        img = cv2.imdecode(np.frombuffer(zf.read(info), np.uint8), cv2.IMREAD_COLOR)
        if writer is None:
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(str(path), cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
            writer.set(cv2.VIDEOWRITER_PROP_QUALITY, quality)
        writer.write(img)
    writer.release()
    return len(infos)


def pick_by_count(available: list[str], have: set[str], count: int) -> list[str]:
    """The clips to download so that `count` clips are on disk: the calm DEFAULT ones first, then the rest
    alphabetically, skipping the ones in `have` (which already count towards the total)."""
    order = [s for s in DEFAULT if s in available] + sorted(s for s in available if s not in DEFAULT)
    missing = count - len(have)
    return [s for s in order if s not in have][:max(missing, 0)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    clips = p.add_argument_group("which clips", "--sequences or --count, not both (default: the 12 calm clips)")
    which = clips.add_mutually_exclusive_group()
    which.add_argument("--sequences", nargs="+", default=None, metavar="NAME",
                       help="DAVIS clip names, as --list prints them")
    which.add_argument("--count", type=int, default=None, metavar="N",
                       help="how many clips the output folder should hold: clips already there count, so a larger N "
                            "only adds the difference; the 12 calm clips come first, then the rest from A to Z")
    clips.add_argument("--exclude", nargs="+", default=[], metavar="DIR",
                       help="skip every clip already in these folders, e.g. --exclude ../datasets/davis/train/videos when "
                            "building a test set, so the two never share a clip")
    clips.add_argument("--list", action="store_true", help="print the names of all clips and exit")
    out = p.add_argument_group("output and source")
    out.add_argument("--out", default=DATASETS / "davis" / "train" / "videos", metavar="DIR",
                     help="where the clips go (default: %(default)s)")
    out.add_argument("--quality", type=int, default=95, metavar="Q",
                     help="JPEG quality of each stored frame (default: %(default)s)")
    out.add_argument("--split", nargs="+", default=["trainval"], choices=[*SPLITS, "all"], metavar="NAME",
                     help=f"the DAVIS 2017 splits to take clips from: {', '.join(SPLITS)} or all "
                          "(default: %(default)s)")
    out.add_argument("--url", nargs="+", default=None, metavar="URL",
                     help="DAVIS 480p zips to read instead of the official ones that --split names")
    out.add_argument("--cache", default=DATASETS / "davis" / "zip", metavar="DIR",
                     help="where the whole zip goes if the server does not do range requests (default: %(default)s)")
    args = p.parse_args()

    urls = args.url or [SPLITS[s] for s in (SPLITS if "all" in args.split else dict.fromkeys(args.split))]
    seqs, source = open_sources(urls, Path(args.cache))
    if args.list:
        print(" ".join(sorted(seqs)))
        return
    out = Path(args.out)
    excluded = {s for s in seqs if any((Path(d) / f"davis-{s}.avi").exists() for d in args.exclude)}
    if args.count is not None:
        if args.count < 1:
            sys.exit("--count must be at least 1")
        have = {s for s in seqs if (out / f"davis-{s}.avi").exists()}
        names = pick_by_count([s for s in seqs if s not in excluded], have, args.count)
        if args.count > len(seqs) - len(excluded):
            print(f"{'this zip has' if len(urls) == 1 else 'these zips have'} {len(seqs) - len(excluded)} clips "
                  f"left after --exclude: fetching all of them, "
                  f"not {args.count}")
        print(f"{len(have)} DAVIS clips already in {out}, {len(names)} to fetch"
              + (f" ({len(excluded)} excluded: already in {', '.join(args.exclude)})" if excluded else ""))
    else:
        names = args.sequences or DEFAULT
        unknown = [s for s in names if s not in seqs]
        if unknown:
            sys.exit(f"not in {'this zip' if len(urls) == 1 else 'these zips'}: {', '.join(unknown)}. "
                     "Run with --list to see the names, or pick other zips with --split.")
        clash = [s for s in names if s in excluded]
        if clash:
            sys.exit(f"already in {', '.join(args.exclude)} (--exclude): {', '.join(clash)}")

    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = out / f"davis-{name}.avi"
        if path.exists():
            print(f"{path} exists, skipped")
            continue
        infos = seqs[name]
        zf, remote = source[name]
        if remote is not None:  # one request for the whole clip instead of one per frame
            start = min(i.header_offset for i in infos)
            end = max(i.header_offset + i.compress_size for i in infos) + 1024
            remote.prefetch(start, end)
        n = write_clip(zf, infos, path, FPS, args.quality)
        if remote is not None:
            # The zip's table of contents was parsed when it was opened, so the fetched bytes are not needed
            # again: dropping them keeps memory at one clip instead of every clip downloaded so far.
            remote.blocks.clear()
        print(f"{path}: {n} frames")


if __name__ == "__main__":
    main()
