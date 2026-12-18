"""AGENTS.md stays true: every rule marked as checked has a check in tools/check_guidelines.py, and the
quick checks pass on the installed PyTorch. The timing and memory checks are left to
`python tools/check_guidelines.py`, which runs them all."""

from __future__ import annotations

import warnings

import pytest

from tools import check_guidelines as cg

QUICK = [rid for rid, (_, slow) in cg.CHECKS.items() if not slow]


def test_marked_rules_match_checks():
    cg.check_ids(cg.ROOT / "AGENTS.md")


@pytest.mark.parametrize("rid", QUICK)
def test_rule(rid):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # several checks trigger warnings on purpose
        cg.CHECKS[rid][0]()
