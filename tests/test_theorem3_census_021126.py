"""next_steps/Nov2026/021126/theorem3_census.py: DDK Theorem 3's ordering condition against m(0+) = M* near a diagonal
drift matrix, and the census machinery (graph enumeration, draws, classes)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "next_steps" / "Nov2026" / "021126"))

import theorem3_census as tc  # noqa: E402


def chain(d, eps):
    m = -np.diag(np.asarray(d, dtype=float))
    m[1, 0] = m[2, 1] = eps
    return m


def test_enumeration_counts_match_the_known_numbers():
    # weakly connected DAGs up to isomorphism: 4 on 3 nodes (chain, fork, collider, triangle), 24 on 4 nodes;
    # weakly connected digraphs on 3 nodes: 13, so 9 with a cycle
    assert len(tc.enumerate_graphs(3, "dag")) == 4
    assert len(tc.enumerate_graphs(3, "cyclic")) == 9
    assert len(tc.enumerate_graphs(4, "dag")) == 24
    names = [g["name"] for g in tc.enumerate_graphs(3, "dag")]
    assert len(set(names)) == 4
    assert all(not tc.has_cycle(_adj(g)) for g in tc.enumerate_graphs(4, "dag"))
    assert all(tc.has_cycle(_adj(g)) for g in tc.enumerate_graphs(3, "cyclic"))


def test_linear_extensions_give_the_right_ordering_probability():
    # chain 1>2>3: one ordering of 6; fork and collider: two; triangle: one; a 2-cycle: none
    assert tc.linear_extensions(3, ((0, 1), (1, 2))) == 1
    assert tc.linear_extensions(3, ((0, 1), (0, 2))) == 2
    assert tc.linear_extensions(3, ((0, 2), (1, 2))) == 2
    assert tc.linear_extensions(3, ((0, 1), (1, 2), (0, 2))) == 1
    assert tc.linear_extensions(3, ((0, 1), (1, 0), (1, 2))) == 0
    g = {x["edge_str"]: x for x in tc.enumerate_graphs(3, "dag")}
    assert g["1>2 2>3"]["lin_ext"] == 1 and g["1>2 1>3"]["lin_ext"] == 2


def _adj(g):
    adj = np.zeros((g["p"], g["p"]), dtype=bool)
    for t, h in g["edges"]:
        adj[t, h] = True
    return adj


def test_near_the_diagonal_bp_holds_iff_right_ordered_like_theorem3():
    # DDK Figure 1 / Example: the 3-chain with increasing and with decreasing decay rates
    for d, right in (((0.5, 1.0, 1.5), True), ((1.5, 1.0, 0.5), False)):
        m = chain(d, 0.01)
        ev = tc.evaluate(*tc.on_scale(m, "cov"))
        assert tc.ordering(np.asarray(d), ((0, 1), (1, 2)))[0] is right
        assert (ev["rho"] < 1) is right                       # Theorem 3
        assert ev["bp"] is right                              # the BP condition agrees
        assert (ev["t_star"] > tc.T_TOL) is right


def test_the_three_constants_meet_at_max_dt_over_dh_at_the_diagonal():
    # Proposition 3 / Remark 4 of near_diagonal_bp_021126.md: rho, rho_weak and 1 - t* -> max_e d_t / d_h
    rng = np.random.default_rng(3)
    g = tc.enumerate_graphs(4, "dag")[7]
    for _ in range(3):
        m, d, eps = tc.draw_model(rng, 4, g["edges"], "nearer")
        _, rmax = tc.ordering(d, g["edges"])
        ev = tc.evaluate(*tc.on_scale(m, "cov"))
        assert ev["rho"] == pytest.approx(rmax, abs=2e-2)
        assert ev["rho_weak"] == pytest.approx(rmax, abs=2e-2)
        assert 1.0 - ev["t_star"] == pytest.approx(rmax, abs=2e-2)


def test_a_two_cycle_fails_near_the_diagonal_whatever_the_rates():
    rng = np.random.default_rng(5)
    two_cycle = ((0, 1), (1, 0), (1, 2))                      # 6 nonzero entries = p(p+1)/2: still identified
    for _ in range(5):
        m, d, eps = tc.draw_model(rng, 3, two_cycle, "near")
        ev = tc.evaluate(*tc.on_scale(m, "cov"))
        assert ev["identified"] and not ev["bp"] and not ev["rho"] < 1 and np.isfinite(ev["t_star"])
    # 7 nonzero entries on 3 nodes: Gamma*_SS singular, no certificate, not the unique minimum-l1 fit
    m, d, eps = tc.draw_model(rng, 3, ((0, 1), (1, 0), (0, 2), (1, 2)), "near")
    ev = tc.evaluate(*tc.on_scale(m, "cov"))
    assert not ev["identified"] and ev["t_star"] == -np.inf and not ev["bp"] and ev["rho"] == np.inf
    rows, dropped = tc.one_task(({"name": "x", "p": 3, "kind": "cyclic", "edges": ((0, 1), (1, 0), (0, 2), (1, 2)),
                                  "n_edges": 4}, "cov", "near", 3, 2))
    assert len(rows) == 3 and dropped == 0


def test_the_standardised_chain_fails_in_a_thin_band_and_the_margin_scales_as_eps_squared():
    # theorem3_census_021126.md, standardised: the 3-chain is exact except for d_2 ~ d_1 with d_3/d_2 far from 1;
    # the band is real (t* ~ c eps^2 with c < 0, not LP noise) and the ordering plays no role
    def t_star(a, b, eps):
        d = np.array([1.0, 2.0 ** a, 2.0 ** (a + b)])
        m = -np.diag(d)
        m[1, 0] = m[2, 1] = eps
        return tc.evaluate(*tc.on_scale(m, "corr"))["t_star"]

    for a, b in ((1.0, 1.0), (-1.0, -1.0), (0.5, -2.0)):           # right- and wrong-ordered, all exact
        t = [t_star(a, b, eps) for eps in (0.1, 0.03, 0.01)]
        assert all(x > 0 for x in t) and t[0] / t[1] == pytest.approx((0.1 / 0.03) ** 2, rel=0.2)
    for a, b in ((-0.1, 1.5), (-0.2, -1.8)):                        # the band
        t = [t_star(a, b, eps) for eps in (0.1, 0.03, 0.01)]
        assert all(x < 0 for x in t) and t[0] / t[1] == pytest.approx((0.1 / 0.03) ** 2, rel=0.2)
        m = -np.diag(np.array([1.0, 2.0 ** a, 2.0 ** (a + b)]))
        m[1, 0] = m[2, 1] = 0.03
        assert not tc.evaluate(*tc.on_scale(m, "corr"))["bp"]


def test_classes_and_draws():
    assert tc.classify(0.5, 0.5, True) == "A"
    assert tc.classify(1.5, 0.5, True) == "B"
    assert tc.classify(1.5, 1.5, True) == "R"
    assert tc.classify(0.5, 0.5, False) == "F"
    rng = np.random.default_rng(0)
    m, d, eps = tc.draw_model(rng, 3, ((0, 1), (1, 2)), "range")
    assert eps >= 0.01 and eps <= 10 and np.all(np.diag(m) == -d) and abs(m[1, 0]) == eps and m[0, 1] == 0
    # the corr scale: the standardised model's covariance is a correlation matrix
    m_s, c_s = tc.on_scale(m, "corr")
    from gclm.lyapunov import solve_lyapunov
    assert np.allclose(np.diag(solve_lyapunov(m_s, c_s)), 1.0)
    rows, dropped = tc.one_task(({"name": "chain3", "p": 3, "kind": "dag", "edges": ((0, 1), (1, 2)), "n_edges": 2},
                                 "cov", "near", 4, 1))
    assert len(rows) == 4 and dropped == 0 and all(len(r) == len(tc.DRAW_FIELDS) for r in rows)
