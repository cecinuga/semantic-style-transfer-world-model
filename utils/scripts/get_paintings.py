"""Download open-access paintings: the Art Institute of Chicago set STWM trains on, or art by category.

By default it writes into the repository's datasets/ folder, wherever it runs; folders given on the
command line are relative to where it runs. `--help` lists the options with examples.

Without --categories: only works the Art Institute's API marks public domain (CC0 images) and of
type "Painting"; SOURCES.csv in the output folder lists the title, artist and id of every image.

With --categories: one folder per art category (art_categories.toml, next to this script, says what
each one searches for; edit it to add your own). Each category draws from up to three open sources,
taking turns between its search words so that no single word fills the folder:

  aic        Art Institute of Chicago, works marked public domain (CC0 images)
  cma        Cleveland Museum of Art open access, works marked CC0
  openverse  Openverse, an index of openly licensed images; by default only CC0 and the public domain
             mark (--licenses widens it). Museums hold almost nothing public domain made after about
             1930, so the modern categories (sixties, eighties, cyberpunk, ...) come from here.

Every image is kept only once across all categories, and never if it is already in one of the
--exclude folders (by default the DAVIS training and test paintings and the benchmark's styles, so a
test image never leaks into training). SOURCES.csv in each category folder records source, id,
title, artist, date, licence, landing page and Openverse's ready-made attribution line.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

# The repository's datasets/ folder (this file is utils/scripts/<name>.py), so the default output
# does not depend on the folder the script is run from.
DATASETS = Path(__file__).resolve().parents[2] / "datasets"
CATEGORIES = Path(__file__).with_name("art_categories.toml")

API = "https://api.artic.edu/api/v1/artworks/search"
IIIF = "https://www.artic.edu/iiif/2/{image_id}/full/{width},/0/default.jpg"
CMA_API = "https://openaccess-api.clevelandart.org/api/artworks/"
OPENVERSE_API = "https://api.openverse.org/v1/images/"
HEADERS = {"AIC-User-Agent": "style-transfer-world-model (research script)", "User-Agent": "style-transfer-world-model"}

# What each source calls the object types a category may ask for.
AIC_TYPES = {"painting": "Painting", "print": "Print", "drawing": "Drawing and Watercolor"}
CMA_TYPES = {"painting": "Painting", "print": "Print", "drawing": "Drawing"}
# Default exclusions in category mode: data that must never leak into training (or be counted twice).
DEFAULT_EXCLUDE = [DATASETS / "davis" / "train" / "paintings", DATASETS / "davis" / "test" / "paintings",
                   DATASETS / "sintel" / "styles"]
FIELDS = ["source", "id", "title", "artist", "date", "license", "file", "url", "landing", "attribution"]


def get(url: str, timeout: int = 60) -> bytes:
    """The body of a GET request (raises urllib's errors)."""
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def search(page: int, limit: int = 100) -> dict:
    """One page of the API's search for public-domain paintings, as parsed JSON."""
    q = {
        "q": "painting",
        "query[term][is_public_domain]": "true",
        "fields": "id,title,artist_title,image_id,artwork_type_title,is_public_domain",
        "page": str(page),
        "limit": str(limit),
    }
    return json.loads(get(API + "?" + urllib.parse.urlencode(q)))


def ids_in(folder: Path) -> set[str]:
    """Art Institute ids of the paintings in `folder`: its SOURCES.csv rows and its aic-<id>.jpg file names."""
    ids = {p.stem.removeprefix("aic-") for p in folder.glob("aic-*.jpg")}
    if (folder / "SOURCES.csv").exists():
        with open(folder / "SOURCES.csv") as f:
            ids |= {row["id"] for row in csv.DictReader(f) if row.get("source", "aic") == "aic"}
    return ids


# ---------------------------------------------------------------------------------------------- categories


class RateLimited(Exception):
    """A source said "too many requests" (Openverse allows anonymous clients about 200 searches a day)."""


@dataclass
class Item:
    """One image a source offers, with what SOURCES.csv records about it."""
    source: str
    id: str
    title: str
    artist: str
    date: str
    license: str
    url: str
    landing: str
    attribution: str = ""

    @property
    def key(self) -> str:
        """Unique across sources; also the file name (aic-<id> matches the old Art Institute files)."""
        return f"{self.source}-{self.id}"


def load_categories(path: Path = CATEGORIES) -> dict[str, dict]:
    """The category definitions of a TOML file, checked: known object types, at least one list of search words."""
    with open(path, "rb") as f:
        cats = tomllib.load(f)
    for name, c in cats.items():
        bad = set(c.get("types", ["painting"])) - set(AIC_TYPES)
        if bad:
            raise ValueError(f"category {name}: unknown types {sorted(bad)} (painting, print, drawing)")
        if not c.get("museum") and not c.get("openverse"):
            raise ValueError(f"category {name}: give museum or openverse search words")
    return cats


def in_years(start, end, years) -> bool:
    """Does a work dated start..end (either may be missing) overlap the [first, last] range? No range: yes."""
    if not years:
        return True
    if start is None and end is None:
        return False  # undated: the range cannot be checked
    s = start if start is not None else end
    e = end if end is not None else start
    return s <= years[1] and e >= years[0]


def aic_items(query: str, years, types, delay: float, width: int) -> Iterator[Item]:
    """Public-domain works of the given types matching `query`, from the Art Institute of Chicago."""
    wanted = {AIC_TYPES[t] for t in types}
    fields = "id,title,artist_title,image_id,artwork_type_title,is_public_domain,date_start,date_end,date_display"
    page = 1
    while page * 100 <= 10_000:  # the search API stops at 10,000 results
        q = {"q": query, "query[term][is_public_domain]": "true", "fields": fields, "page": str(page), "limit": "100"}
        res = json.loads(get(API + "?" + urllib.parse.urlencode(q)))
        time.sleep(delay)
        data = res.get("data", [])
        if not data:
            return
        for it in data:
            if not it.get("image_id") or not it.get("is_public_domain") or it.get("artwork_type_title") not in wanted:
                continue
            if not in_years(it.get("date_start"), it.get("date_end"), years):
                continue
            yield Item("aic", str(it["id"]), it.get("title") or "", it.get("artist_title") or "",
                       it.get("date_display") or "", "CC0", IIIF.format(image_id=it["image_id"], width=width),
                       f"https://www.artic.edu/artworks/{it['id']}")
        page += 1


def cma_items(query: str, years, types, delay: float) -> Iterator[Item]:
    """CC0 works of the given types matching `query`, from the Cleveland Museum of Art's open-access API."""
    fields = "id,title,creators,creation_date,images,share_license_status,url"
    for t in types:
        skip = 0
        while True:
            q = {"q": query, "type": CMA_TYPES[t], "has_image": "1", "limit": "100", "skip": str(skip),
                 "fields": fields}
            if years:
                q["created_after"], q["created_before"] = str(years[0]), str(years[1])
            res = json.loads(get(CMA_API + "?" + urllib.parse.urlencode(q) + "&cc0"))  # cc0 is a flag, no value
            time.sleep(delay)
            data = res.get("data", [])
            if not data:
                break
            for it in data:
                web = ((it.get("images") or {}).get("web") or {}).get("url")
                if it.get("share_license_status") != "CC0" or not web:
                    continue
                artist = ", ".join(c.get("description", "") for c in it.get("creators") or [])
                yield Item("cma", str(it["id"]), it.get("title") or "", artist, it.get("creation_date") or "", "CC0",
                           web, it.get("url") or "")
            skip += len(data)
            if skip >= int((res.get("info") or {}).get("total", 0)):
                break


def openverse_items(query: str, licenses: list[str], kinds: list[str], delay: float) -> Iterator[Item]:
    """Openly licensed images matching `query` from Openverse (anonymous: 20 results a page)."""
    page = 1
    while True:
        q = {"q": query, "license": ",".join(licenses), "page": str(page), "page_size": "20", "mature": "false"}
        if kinds:
            q["category"] = ",".join(kinds)
        try:
            res = json.loads(get(OPENVERSE_API + "?" + urllib.parse.urlencode(q)))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                raise RateLimited(query) from e
            if e.code in (400, 401, 403):  # past the last page anonymous clients may read
                return
            raise
        time.sleep(delay)
        results = res.get("results", [])
        for it in results:
            if not it.get("url"):
                continue
            lic = " ".join(x for x in (it.get("license", ""), it.get("license_version", "")) if x)
            yield Item("openverse", str(it["id"]), it.get("title") or "", it.get("creator") or "", "", lic,
                       it["url"], it.get("foreign_landing_url") or "", it.get("attribution") or "")
        if not results or page >= int(res.get("page_count") or page):
            return
        page += 1


def category_sources(cat: dict, a: argparse.Namespace) -> list[tuple[str, Iterator[Item]]]:
    """One generator per (source, search word) of a category, in the order they take turns."""
    years, types = cat.get("years"), cat.get("types", ["painting"])
    out = []
    for word in cat.get("museum", []):
        if "aic" in a.sources:
            out.append(("aic", aic_items(word, years, types, a.delay, a.width)))
        if "cma" in a.sources:
            out.append(("cma", cma_items(word, years, types, a.delay / 2)))
    if "openverse" in a.sources:
        kinds = [] if a.openverse_kinds == ["any"] else a.openverse_kinds
        for word in cat.get("openverse", []):
            out.append(("openverse", openverse_items(word, a.licenses, kinds, a.openverse_delay)))
    return out


def take_turns(sources: list[tuple[str, Iterator[Item]]], log=print) -> Iterator[Item]:
    """Items from each generator in turn until all are exhausted. A rate-limited source drops out with all its
    search words (its limit is per client, not per search); any other error drops only that one search."""
    live = list(sources)
    j = 0
    while live:
        j %= len(live)
        name, gen = live[j]
        try:
            item = next(gen)
        except StopIteration:
            live.pop(j)
            continue
        except RateLimited:
            log(f"\n{name}: too many requests, no more searches there for now (anonymous limit); the others go on")
            live = [(n, g) for n, g in live if n != name]
            continue
        except (OSError, ValueError) as e:  # network errors (URLError is an OSError) and bad JSON
            log(f"\n{name}: a search failed ({e}); skipping it")
            live.pop(j)
            continue
        yield item
        j += 1


def keys_in(folder: Path) -> set[str]:
    """Image keys (source-id) recorded in a folder tree: SOURCES.csv rows and file names."""
    keys = {p.stem for p in folder.rglob("*.jpg")} if folder.exists() else set()
    for src in folder.rglob("SOURCES.csv") if folder.exists() else []:
        with open(src) as f:
            keys |= {f"{row.get('source') or 'aic'}-{row['id']}" for row in csv.DictReader(f)}
    return keys


def save_image(data: bytes, dst: Path, max_side: int, min_side: int) -> bool:
    """Decode (to check it is an image), shrink so the long side is at most max_side, save as JPEG.
    Images whose short side is under min_side (icons, thumbnails) are refused."""
    import cv2
    import numpy as np

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < min_side:
        return False
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return bool(cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92]))


def fill_category(name: str, cat: dict, out: Path, target: int, seen: set[str], a: argparse.Namespace,
                  log=print) -> int:
    """Download until `out` holds `target` images of this category (or the sources run dry). Returns the count."""
    out.mkdir(parents=True, exist_ok=True)
    sources = out / "SOURCES.csv"
    new_file = not sources.exists()
    have = len(list(out.glob("*.jpg")))
    if have >= target:
        return have
    per_source: dict[str, int] = {}
    with open(sources, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for it in take_turns(category_sources(cat, a), log=log):
            if have >= target:
                break
            if it.key in seen:
                continue
            seen.add(it.key)
            dst = out / f"{it.key}.jpg"
            try:
                ok = save_image(get(it.url), dst, a.max_side, a.min_side)
            except Exception as e:  # one bad image should not stop the download
                log(f"\nskipped {it.key}: {e}")
                ok = False
            time.sleep(a.image_delay)
            if not ok:
                continue
            w.writerow({"source": it.source, "id": it.id, "title": it.title, "artist": it.artist, "date": it.date,
                        "license": it.license, "file": dst.name, "url": it.url, "landing": it.landing,
                        "attribution": it.attribution})
            f.flush()
            have += 1
            per_source[it.source] = per_source.get(it.source, 0) + 1
            print(f"\r{name}: {have}/{target}", end="", flush=True)
    got = ", ".join(f"{k} {v}" for k, v in sorted(per_source.items())) or "nothing new"
    log(f"\r{name}: {have}/{target} images ({got})" + ("" if have >= target else "; the sources ran dry"))
    return have


def run_categories(a: argparse.Namespace) -> None:
    """Fill each chosen category's folder under --out (default datasets/art), never repeating an image."""
    cats = load_categories(Path(a.categories_file))
    names = list(cats) if a.categories == ["all"] else a.categories
    unknown = [n for n in names if n not in cats]
    if unknown:
        raise SystemExit(f"unknown categories {unknown}; known: {', '.join(cats)} (or all)")
    root = Path(a.out) if a.out else DATASETS / "art"
    exclude = [Path(d) for d in a.exclude] if a.exclude is not None else [d for d in DEFAULT_EXCLUDE if d.exists()]
    seen = keys_in(root)
    for d in exclude:
        seen |= keys_in(d)
    if exclude:
        print(f"skipping images already in {', '.join(str(d) for d in exclude)}")
    total = 0
    for n in names:
        total += fill_category(n, cats[n], root / n, a.per_category, seen, a)
    print(f"{total} images in {root} ({len(names)} categories; sources in each folder's SOURCES.csv)")


# ---------------------------------------------------------------------------------------------- the original mode


def run_aic(a: argparse.Namespace) -> None:
    """The original mode, unchanged: --count Art Institute paintings into one folder."""
    out = Path(a.out) if a.out else DATASETS / "davis" / "train" / "paintings"
    out.mkdir(parents=True, exist_ok=True)
    sources = out / "SOURCES.csv"
    seen = set()
    if sources.exists():
        with open(sources) as f:
            seen = {row["id"] for row in csv.DictReader(f)}
    new_file = not sources.exists()
    have = len(list(out.glob("aic-*.jpg")))
    excluded = set().union(*(ids_in(Path(d)) for d in a.exclude or []))
    if excluded:
        print(f"skipping the {len(excluded)} paintings already in {', '.join(a.exclude)}")
    page = 1
    with open(sources, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "title", "artist", "file", "url"])
        if new_file:
            w.writeheader()
        while have < a.count and page * 100 <= 10_000:  # the search API stops at 10,000 results
            res = search(page)
            time.sleep(a.delay)
            items = res.get("data", [])
            if not items:
                break
            for it in items:
                if have >= a.count:
                    break
                if not it.get("image_id") or not it.get("is_public_domain") or it.get("artwork_type_title") != "Painting":
                    continue
                if str(it["id"]) in seen or str(it["id"]) in excluded:
                    continue
                url = IIIF.format(image_id=it["image_id"], width=a.width)
                dst = out / f"aic-{it['id']}.jpg"
                try:
                    dst.write_bytes(get(url))
                except Exception as e:  # one bad image should not stop the download
                    print(f"skipped {it['id']}: {e}")
                    time.sleep(a.delay)
                    continue
                w.writerow({"id": it["id"], "title": it.get("title", ""), "artist": it.get("artist_title", ""),
                            "file": dst.name, "url": url})
                seen.add(str(it["id"]))
                have += 1
                print(f"\r{have}/{a.count} paintings", end="", flush=True)
                time.sleep(a.delay)
            page += 1
    print(f"\n{have} paintings in {out} (sources in {sources})")


def list_categories(path: Path) -> None:
    """Print each category, its description, its sources and its years."""
    for name, c in load_categories(path).items():
        src = [s for s, k in (("aic, cma", "museum"), ("openverse", "openverse")) if c.get(k)]
        years = f", {c['years'][0]} to {c['years'][1]}" if c.get("years") else ""
        print(f"{name:20s} {c.get('description', '')}  [{' + '.join(src)}{years}]")


EXAMPLES = """examples (from an STWM version's folder):
  uv run ../utils/scripts/get_paintings.py                    # 600 paintings -> datasets/davis/train/paintings
  uv run ../utils/scripts/get_paintings.py --count 1500       # only the difference is fetched
  uv run ../utils/scripts/get_paintings.py --count 12 --out ../datasets/davis/test/paintings \\
      --exclude ../datasets/davis/train/paintings             # a test set that shares no painting with training
  uv run ../utils/scripts/get_paintings.py --list-categories
  uv run ../utils/scripts/get_paintings.py --categories all --per-category 300   # -> datasets/art/<category>/
  uv run ../utils/scripts/get_paintings.py --categories medieval cyberpunk --per-category 500"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("the Art Institute set (no --categories)")
    g.add_argument("--count", type=int, default=600, metavar="N",
                   help="how many paintings the output folder should hold. Default: %(default)s")
    g = p.add_argument_group("art by category")
    g.add_argument("--categories", nargs="+", default=None, metavar="NAME",
                   help="categories to fill, or 'all'; each gets its own folder under datasets/art/. Default: none "
                        "(the Art Institute set)")
    g.add_argument("--per-category", type=int, default=300, metavar="N",
                   help="how many images each category folder should hold. Default: %(default)s")
    g.add_argument("--list-categories", action="store_true",
                   help="print the known categories and their sources, then exit. Default: off")
    g.add_argument("--categories-file", default=str(CATEGORIES), metavar="TOML",
                   help="the category definitions. Default: art_categories.toml next to this script")
    g.add_argument("--sources", nargs="+", default=["aic", "cma", "openverse"], choices=["aic", "cma", "openverse"],
                   help="aic: Art Institute of Chicago (CC0); cma: Cleveland Museum of Art (CC0); openverse: "
                        "openly licensed images, the modern categories. Default: all three")
    g.add_argument("--licenses", nargs="+", default=["cc0", "pdm"], metavar="CODE",
                   help="Openverse licences to accept: cc0, pdm (public domain mark), by, by-sa, ...; beyond cc0 "
                        "and pdm, reuse needs the attribution SOURCES.csv keeps. Default: cc0 pdm")
    g.add_argument("--openverse-kinds", nargs="+", default=["illustration", "digitized_artwork"], metavar="KIND",
                   help="Openverse categories to accept: photograph, illustration, digitized_artwork, or 'any'. "
                        "Default: illustration digitized_artwork")
    g.add_argument("--max-side", type=int, default=1024, metavar="PX",
                   help="shrink images whose long side is larger. Default: %(default)s")
    g.add_argument("--min-side", type=int, default=256, metavar="PX",
                   help="refuse images whose short side is smaller. Default: %(default)s")
    g.add_argument("--openverse-delay", type=float, default=3.2, metavar="S",
                   help="seconds between Openverse searches; anonymous clients get 20 a minute. Default: %(default)s")
    g.add_argument("--image-delay", type=float, default=0.3, metavar="S",
                   help="seconds between image downloads. Default: %(default)s")
    g = p.add_argument_group("both")
    g.add_argument("--out", default=None, metavar="DIR",
                   help="where they go. Default: datasets/davis/train/paintings, or datasets/art with --categories")
    g.add_argument("--exclude", nargs="*", default=None, metavar="DIR",
                   help="skip every image already in these folders, so a test image never reaches training; "
                        "--exclude alone = none. Default: none, or with --categories the DAVIS training and test "
                        "paintings and the benchmark styles")
    g.add_argument("--width", type=int, default=843, metavar="PX",
                   help="Art Institute image width; 843 is the size the museum caches, the fastest. "
                        "Default: %(default)s")
    g.add_argument("--delay", type=float, default=1.0, metavar="S",
                   help="seconds between museum API requests; the Art Institute asks for at least 1. "
                        "Default: %(default)s")
    return p.parse_args(argv)


def main() -> None:
    a = parse_args()
    if a.list_categories:
        list_categories(Path(a.categories_file))
    elif a.categories:
        run_categories(a)
    else:
        run_aic(a)


if __name__ == "__main__":
    main()
