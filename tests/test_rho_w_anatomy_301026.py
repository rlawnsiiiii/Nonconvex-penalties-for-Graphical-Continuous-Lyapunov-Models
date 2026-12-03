"""next_steps/Oct2026/301026/rho_w_anatomy.py: the lasso's last path segment M* + lam v, the pressures, the hand-over of the
chain 1 -> 2 -> 3, the edge-reverse trade on the two scales, and the FISTA pilot where t* vanishes."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "next_steps" / "Oct2026" / "301026"))

import rho_w_anatomy as ra  # noqa: E402
import rho_w_study as st  # noqa: E402
from gclm.config import S1Config  # noqa: E402
from gclm.lyapunov import unvec, vec  # noqa: E402


def labels(prob, kept):
    return [ra.pp.label(int(k), prob["p"]) for k in kept]


def test_last_segment_reproduces_the_fista_pilot():
    prob = ra.problem("chain3", 1.5, "cov")
    sd = ra.shrink_direction(prob)
    assert sd is not None and labels(prob, sd["kept"]) == ["M_12"] and sd["polished"] and sd["kkt"] < 1e-8
    pilot, _, converged, _ = st.pilot_and_weights(prob["sigma"], prob["c"], S1Config(), 1e-10, 50_000, ra.RATIO)
    predicted = prob["m"] + prob["lam0"] * unvec(sd["v"], prob["p"])
    assert converged and np.abs(pilot - predicted).max() < 1e-4 * prob["lam0"]
    rho_w_fista = ra.pilot_rho_w(prob, (vec(pilot) - vec(prob["m"])) / prob["lam0"])["rho_w"]
    assert ra.pilot_rho_w(prob, sd["v"])["rho_w"] == pytest.approx(rho_w_fista, rel=1e-3)
    assert ra.last_knot(prob, sd["v"]) > 100 * prob["lam0"]           # the pilot sits deep in the last segment
    exact = ra.lasso_at(prob)                                          # the lasso at lam_0 itself
    assert np.abs(exact - predicted).max() < 1e-6 * prob["lam0"]


def test_rho_w_is_linear_in_lam0_on_the_last_segment():
    prob = ra.problem("chain3", 1.0, "corr")
    sd = ra.shrink_direction(prob)
    r1 = ra.pilot_rho_w(prob, sd["v"], prob["lam0"])["rho_w"]
    r2 = ra.pilot_rho_w(prob, sd["v"], 10 * prob["lam0"])["rho_w"]
    assert r2 == pytest.approx(10 * r1, rel=2e-3)


def test_pressure_is_rho_weak_and_the_kept_set_is_empty_below_one():
    low = ra.problem("chain3", 0.5, "cov")                             # class A/B: rho_weak < 1
    pr = ra.pressure(low)
    assert max(abs(v) for v in pr.values()) == pytest.approx(low["rho_weak"], rel=1e-12)
    assert low["rho_weak"] < 1 and len(ra.shrink_direction(low)["kept"]) == 0
    high = ra.problem("chain3", 0.7, "cov")                            # just past rho_weak = 1
    pr = ra.pressure(high)
    assert max(pr, key=lambda k: abs(pr[k])) == "M_31" and high["rho_weak"] > 1
    assert labels(high, ra.shrink_direction(high)["kept"]) == ["M_31"]


def test_the_chain_hands_over_at_a_tie_of_two_vertices():
    hv = ra.handover("chain3", "cov", 1.48, 1.50, "M_31", "M_12")
    assert 1.489 < hv["eps0"] < 1.492
    assert hv["q_lo"] == pytest.approx(hv["q_hi"], abs=1e-8)          # both vertices optimal
    assert hv["a_n"] / hv["n_norm"] < 1e-10                            # their difference is a null direction of A
    assert hv["skew_defect"] < 1e-10                                   # n Sigma is skew: n = K Sigma^-1
    assert hv["pressure_in_under_old"] == pytest.approx(1.0, abs=1e-9)
    assert hv["pressure_out_under_new"] == pytest.approx(1.0, abs=1e-9)
    assert hv["slope_S"] + hv["slope_Sc"] == pytest.approx(0.0, abs=1e-8)
    assert hv["rho_w_hi"] > 4 * hv["rho_w_lo"]                         # the jump of rho_w


def test_the_edge_reverse_trade_rate_and_the_first_order_tie():
    m = ra.pp.drift("chain3", 1e-3)
    sigma = ra.solve_lyapunov(m, 2.0 * np.eye(3))
    assert ra.trade_rate(sigma, 0, 1) == pytest.approx(2.0, abs=1e-3)   # d_2 / d_1 near the diagonal
    assert ra.trade_rate(sigma, 1, 2) == pytest.approx(1.5, abs=1e-3)   # d_3 / d_2
    corr = sigma / np.outer(np.sqrt(np.diag(sigma)), np.sqrt(np.diag(sigma)))
    assert ra.trade_rate(corr, 0, 1) == pytest.approx(1.0, abs=1e-12)
    assert ra.trade_rate(corr, 1, 2) == pytest.approx(1.0, abs=1e-12)
    cov, std = ra.problem("chain3", 0.1, "cov"), ra.problem("chain3", 0.1, "corr")
    _, ratio_cov = ra.competitor(cov, (1, 0))                           # the cheapest exact fit without M_21
    alt, ratio_std = ra.competitor(std, (1, 0))
    assert ratio_cov - 1 > 1e-2 and 0 <= ratio_std - 1 < 1e-4            # a first-order tie when standardised
    assert alt[0, 1] == pytest.approx(std["m"][1, 0], rel=2e-3)          # the reverse replaces the edge one to one
    assert cov["t_star"] > 0.3 and std["t_star"] < 1e-3


def test_the_first_order_price_is_leading_term_plus_repair():
    cov = ra.problem("chain3", 1.0, "cov")
    rate, direction = ra.marginal_rate(cov, (1, 0))                       # shrink the edge 1 -> 2 by delta
    assert direction[1, 0] == pytest.approx(-1.0, abs=1e-9)
    assert direction[0, 1] == pytest.approx(ra.trade_rate(cov["sigma"], 0, 1), abs=1e-9)   # reverse: Sigma_11/Sigma_22
    assert np.trace(direction) == pytest.approx(0.0, abs=1e-9)           # the diagonal is free: tr(K Sigma^-1) = 0
    assert rate == pytest.approx(0.85, abs=1e-6)                         # 0.5 leading term + 0.35 repair (M_31, M_32)
    assert rate - (ra.trade_rate(cov["sigma"], 0, 1) - 1.0) == pytest.approx(0.35, abs=1e-6)
    for eps, bound in ((0.02, 1e-5), (1.0, 5e-3)):                        # standardised: the price is second order
        std = ra.problem("chain3", eps, "corr")
        rate_std, direction_std = ra.marginal_rate(std, (1, 0))
        assert 0 <= rate_std < bound
        assert direction_std[0, 1] == pytest.approx(1.0, abs=0.02)      # the reverse replaces the edge one to one
        assert np.trace(direction_std) == pytest.approx(0.0, abs=1e-9)
    rate2, _ = ra.marginal_rate(cov, (1, 0), delta=1e-2)                  # exact: piecewise linear in delta
    assert rate2 == pytest.approx(rate, abs=1e-9)


def test_budget_and_class_f():
    tri = ra.problem("triangle", 1.0, "cov")                             # |S| = 6 = rank A: no room for a non-edge
    assert tri["p"] * (tri["p"] + 1) // 2 - int(tri["s"].sum()) == 0
    assert len(ra.shrink_direction(tri)["kept"]) == 0
    assert ra.shrink_direction(ra.problem("chain3", 3.0, "cov")) is None  # t* < 0: Q unbounded, no last segment


def test_fista_pilot_leaves_the_optimum_where_t_star_vanishes():
    flat = ra.pilot_check("chain3", 1.80, "corr")                        # t* = 2.5e-6
    assert 0 < flat["t_star"] < 1e-5
    assert flat["excess_over_lam0_sq"] > 1e-6                            # FISTA stopped above the optimum
    assert flat["rho_w_fista"] > 3 * flat["rho_w_exact"]
    assert flat["max_nonedge_exact"] < 3 < flat["max_nonedge_fista"]
    sliver = ra.pilot_check("chain3", 1.76, "corr")                      # t* < 0: the exact pilot loses the edge
    assert sliver["t_star"] < 0 and sliver["min_S_exact"] < 1e-4 < sliver["min_S_fista"]
    assert sliver["rho_w_exact"] > 1e8 and sliver["rho_w_fista"] < 1e5
    fine = ra.pilot_check("chain3", 1.0, "cov")                          # t* = 0.37: FISTA is the solution
    assert abs(fine["excess_over_lam0_sq"]) < 1e-7
    assert fine["rho_w_fista"] == pytest.approx(fine["rho_w_exact"], rel=1e-3)


def test_entry_kinds():
    assert ra.entry_kind("chain3", "M_12") == "reverse" and ra.entry_kind("chain3", "M_31") == "shortcut"
    assert ra.entry_kind("chain3", "M_13") == "reverse shortcut" and ra.entry_kind("fork", "M_23") == "other"
    assert math.isfinite(ra.problem("fork", 1.0, "cov")["t_star"])
