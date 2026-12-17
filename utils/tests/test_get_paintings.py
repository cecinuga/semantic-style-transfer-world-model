"""get_paintings.py with every HTTP request answered by a fake server: categories, taking turns, rate limits,
de-duplication, image checks, and the original Art Institute mode."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import sys
import urllib.error
import urllib.parse
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def gp(monkeypatch):
    spec = importlib.util.spec_from_file_location("get_paintings", ROOT / "scripts" / "get_paintings.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "get_paintings", mod)      # dataclasses look their module up by name
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    return mod


def jpeg(h: int, w: int) -> bytes:
    return cv2.imencode(".jpg", np.full((h, w, 3), 128, np.uint8))[1].tobytes()


class FakeWeb:
    """Answers the three APIs from small in-memory collections; an image URL gives a JPEG of the size it names
    (HxW)."""

    def __init__(self, gp, aic=(), cma=(), openverse=(), openverse_429=False):
        self.gp, self.aic, self.cma, self.ov, self.ov_429 = gp, list(aic), list(cma), list(openverse), openverse_429
        self.calls: list[str] = []

    def __call__(self, url: str, timeout: int = 60) -> bytes:
        self.calls.append(url)
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        if url.startswith(self.gp.API):
            page = int(q["page"])
            return json.dumps({"data": self.aic[(page - 1) * 100: page * 100]}).encode()
        if url.startswith(self.gp.CMA_API):
            skip = int(q["skip"])
            return json.dumps({"data": self.cma[skip:skip + 100], "info": {"total": len(self.cma)}}).encode()
        if url.startswith(self.gp.OPENVERSE_API):
            if self.ov_429:
                raise urllib.error.HTTPError(url, 429, "Too Many Requests", None, None)
            return json.dumps({"results": self.ov, "page_count": 1}).encode()
        h, w = (int(x) for x in re.search(r"(\d+)x(\d+)", url).groups())
        return jpeg(h, w)


def aic(i: int, kind: str = "Painting", start: int = 1500, size: str = "400x300") -> dict:
    return {"id": i, "title": f"t{i}", "artist_title": "a", "image_id": f"img/{size}", "artwork_type_title": kind,
            "is_public_domain": True, "date_start": start, "date_end": start + 5, "date_display": str(start)}


def args(**kw) -> argparse.Namespace:
    base = dict(sources=["aic", "cma", "openverse"], licenses=["cc0", "pdm"], openverse_kinds=["illustration"],
                max_side=200, min_side=100, delay=0.0, openverse_delay=0.0, image_delay=0.0, width=843, out=None,
                exclude=[], count=3, categories=None, per_category=4, categories_file=None)
    base.update(kw)
    return argparse.Namespace(**base)


def test_shipped_categories_are_valid(gp):
    cats = gp.load_categories()
    assert len(cats) == 15
    assert {"medieval", "surrealism", "modernism", "cyberpunk", "retro", "sixties", "eighties"} <= set(cats)


def test_bad_category_file(gp, tmp_path):
    bad = tmp_path / "c.toml"
    bad.write_text('[x]\nmuseum = ["a"]\ntypes = ["sculpture"]\n')
    with pytest.raises(ValueError, match="unknown types"):
        gp.load_categories(bad)
    bad.write_text('[x]\ndescription = "no words"\n')
    with pytest.raises(ValueError, match="search words"):
        gp.load_categories(bad)


@pytest.mark.parametrize("start,end,years,ok", [(1500, 1510, [1400, 1505], True), (1600, 1610, [1400, 1505], False),
                                                (None, None, [1400, 1505], False), (None, 1450, [1400, 1505], True),
                                                (None, None, None, True)])
def test_in_years(gp, start, end, years, ok):
    assert gp.in_years(start, end, years) is ok


def test_take_turns(gp):
    def gen(tag, n, fail=None):
        for i in range(n):
            if fail is not None and i == fail:
                raise fail_exc
            yield f"{tag}{i}"

    fail_exc = OSError("network")
    out = list(gp.take_turns([("a", gen("a", 3)), ("b", gen("b", 1)), ("c", gen("c", 3, fail=1))], log=lambda m: None))
    assert out == ["a0", "b0", "c0", "a1", "a2"]

    def limited():
        raise gp.RateLimited("q")
        yield

    out = list(gp.take_turns([("ov", limited()), ("ov", gen("o", 5)), ("aic", gen("m", 2))], log=lambda m: None))
    assert out == ["m0", "m1"]                                  # one 429 drops every Openverse search


def test_fill_category(gp, monkeypatch, tmp_path):
    ov = [{"id": f"o{i}", "url": f"https://img/{s}.jpg", "license": "cc0", "creator": "c", "title": "x",
           "foreign_landing_url": "https://l", "attribution": "x by c, CC0"}
          for i, s in enumerate(["600x900", "50x50"])]
    web = FakeWeb(gp, aic=[aic(1), aic(2, kind="Sculpture"), aic(3, start=1900), aic(4), aic(5)], openverse=ov)
    monkeypatch.setattr(gp, "get", web)
    cat = {"museum": ["madonna"], "openverse": ["castle"], "years": [1400, 1600]}
    seen: set[str] = set()
    a = args(sources=["aic", "openverse"])
    n = gp.fill_category("medieval", cat, tmp_path / "medieval", 3, seen, a, log=lambda m: None)
    assert n == 3
    rows = list(csv.DictReader(open(tmp_path / "medieval" / "SOURCES.csv")))
    # sources take turns; aic 2 (a sculpture), aic 3 (out of the years) and o1 (too small) are refused
    assert [r["source"] + "-" + r["id"] for r in rows] == ["aic-1", "openverse-o0", "aic-4"]
    assert rows[1]["attribution"] == "x by c, CC0"
    img = cv2.imread(str(tmp_path / "medieval" / "openverse-o0.jpg"))
    assert max(img.shape[:2]) == 200                            # shrunk to max_side
    again = gp.fill_category("other", cat, tmp_path / "other", 5, seen, a, log=lambda m: None)
    assert again == 1 and (tmp_path / "other" / "aic-5.jpg").exists()   # no image twice across categories


def test_run_categories_excludes_existing(gp, monkeypatch, tmp_path):
    web = FakeWeb(gp, aic=[aic(1), aic(2), aic(3)])
    monkeypatch.setattr(gp, "get", web)
    old = tmp_path / "train"
    old.mkdir()
    (old / "aic-1.jpg").write_bytes(jpeg(300, 300))
    toml = tmp_path / "c.toml"
    toml.write_text('[medieval]\nmuseum = ["madonna"]\n')
    gp.run_categories(args(sources=["aic"], categories=["all"], categories_file=str(toml), out=str(tmp_path / "art"),
                           exclude=[str(old)], per_category=5))
    assert sorted(p.name for p in (tmp_path / "art" / "medieval").glob("*.jpg")) == ["aic-2.jpg", "aic-3.jpg"]
    with pytest.raises(SystemExit, match="unknown categories"):
        gp.run_categories(args(categories=["nope"], categories_file=str(toml)))


def test_original_mode_unchanged(gp, monkeypatch, tmp_path):
    web = FakeWeb(gp, aic=[aic(1), aic(2, kind="Print"), aic(3), aic(4)])
    monkeypatch.setattr(gp, "get", web)
    excl = tmp_path / "test"
    excl.mkdir()
    (excl / "aic-3.jpg").write_bytes(b"x")
    gp.run_aic(args(out=str(tmp_path / "p"), count=2, exclude=[str(excl)]))
    rows = list(csv.DictReader(open(tmp_path / "p" / "SOURCES.csv")))
    assert list(rows[0]) == ["id", "title", "artist", "file", "url"]   # the old header
    assert [r["id"] for r in rows] == ["1", "4"]
    assert web.calls[0].startswith(gp.API) and "q=painting" in web.calls[0]


def test_help_has_examples(gp, capsys):
    with pytest.raises(SystemExit):
        gp.parse_args(["--help"])
    out = capsys.readouterr().out
    assert "examples" in out and "Default:" in out
