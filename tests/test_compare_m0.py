"""next_steps/Oct2026/291026/compare_m0.py: m(0+) against M* in class F.

The kind of an entry follows the true graph (edge, reverse, shortcut, reverse shortcut, other, diagonal); the chain
1 -> 2 -> 3 just past F loses the edge 2 -> 3 to its reverse, and in the chain of 5 at eps = 4.3 only M_55 is zero."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "next_steps" / "Oct2026" / "291026"))

import compare_m0 as cm  # noqa: E402
import part1_population as pp  # noqa: E402


def test_kinds_of_entries():
    m = pp.drift("par3", 1.0)                         # 1 -> {2, 3, 4} -> 5; M[h, t] for the edge t -> h
    assert cm.kind(m, 1, 0) == "edge" and cm.kind(m, 0, 1) == "reverse" and cm.kind(m, 2, 2) == "diagonal"
    assert cm.kind(m, 4, 0) == "shortcut"             # M_51: edge 1 -> 5, a path 1 -> 2 -> 5 exists
    assert cm.kind(m, 0, 4) == "reverse shortcut"     # M_15
    assert cm.kind(m, 2, 1) == "other"                # M_32: siblings 2 and 3
    assert cm.reach(m)[4, 0] and not cm.reach(m)[0, 4]


def test_chain_just_past_the_boundary_and_the_diagonal_case():
    m, m0, _ = cm.m0_of("chain3", 2.46)              # the first eps of F
    c = cm.compare(m, m0)
    assert c["lost"] == [(2, 1)] and not c["flips"]   # M_32, the edge 2 -> 3
    assert {(i, j, k) for i, j, k in c["new"]} == {(0, 1, "reverse"), (1, 2, "reverse")}
    assert np.allclose(m0 @ pp.population(m, 2 * np.eye(3))["sigma"] + pp.population(m, 2 * np.eye(3))["sigma"] @ m0.T
                       + 2 * np.eye(3), 0, atol=1e-9)  # an exact fit
    m, m0, _ = cm.m0_of("chain5", 4.3)
    assert cm.compare(m, m0)["lost"] == [(4, 4)]      # only M_55: every edge kept
    m, m0, _ = cm.m0_of("chain3", 2.44)              # the last eps with m(0+) = M*
    assert cm.compare(m, m0)["lost"] == [] and cm.compare(m, m0)["new"] == []
