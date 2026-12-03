"""next_steps/Nov2026/121126/complete_graphs.py: on a complete graph (one edge between every pair of nodes, with or
without a cycle) the certificate is unique and t* = 1 - rho_weak; the machinery around it (the enumeration of the
complete graphs, the sign classes, the constants, the experiments' tasks)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "next_steps" / "Nov2026" / "121126"))

import complete_graphs as cg  # noqa: E402

pp = cg.pp


def triangle(eps: float) -> np.ndarray:
    """The complete DAG on 3 nodes of part1_population.GRAPHS["triangle"]: d = (1, 2, 3), every weight eps."""
    return cg.drift(cg.transitive(3), cg.rates("arith", 3), eps)


def test_the_complete_graphs_are_enumerated_up_to_isomorphism():
    # tournaments on 3, 4, 5 nodes: 2, 4, 12 (OEIS A000568); exactly one of each is acyclic and it comes first
    for p, n in ((3, 2), (4, 4), (5, 12)):
        ts = cg.tournaments(p)
        assert len(ts) == n and len({g["name"] for g in ts}) == n
        assert [g["kind"] for g in ts] == ["dag"] + ["cyclic"] * (n - 1)
        assert all(cg.is_complete(g["adj"]) and cg.has_cycle(g["adj"]) == (g["kind"] == "cyclic") for g in ts)
        assert np.array_equal(np.sort(ts[0]["adj"].sum(axis=1)), np.arange(p))       # the transitive one
        assert all((g["n_3cycles"] == 0) == (g["kind"] == "dag") for g in ts)
    names = {g["name"]: g for g in cg.tournaments(3) + cg.tournaments(5)}
    assert names["t3_111"]["n_3cycles"] == 1 and names["t5_22222"]["n_3cycles"] == 5
    assert not cg.is_complete(cg.chain(3)) and cg.is_complete(cg.transitive(6))
    rng = np.random.default_rng(0)
    assert all(cg.is_complete(cg.random_tournament(rng, 7)) for _ in range(5))


def test_drift_puts_the_edge_t_to_h_at_M_ht_and_the_rates_follow_the_parents():
    adj = cg.transitive(3)
    m = cg.drift(adj, (1.0, 2.0, 3.0), 0.5)
    assert np.array_equal(m, np.array([[-1.0, 0, 0], [0.5, -2.0, 0], [0.5, 0.5, -3.0]]))
    w = np.arange(9.0).reshape(3, 3)
    assert np.array_equal(cg.drift(cg.chain(3), (1, 1, 1), w), np.array([[-1.0, 0, 0], [3.0, -1.0, 0], [0, 7.0, -1.0]]))
    for p in (3, 6):
        assert np.array_equal(cg.indegree_rates(cg.transitive(p)), cg.rates("arith", p))
    cyc = {g["name"]: g["adj"] for g in cg.tournaments(4)}
    assert np.array_equal(cg.indegree_rates(cg.tournaments(3)[1]["adj"]), [2.0, 2.0, 2.0])
    assert sorted(cg.indegree_rates(cyc["t4_0222"])) == [2.0, 2.0, 2.0, 4.0]         # a 3-cycle into a sink
    assert np.array_equal(cg.rates("geom", 4), [1.0, 2.0, 4.0, 8.0])


def test_sign_classes_are_counted_and_leave_the_constants_unchanged_under_node_flips():
    # 2^(edges - (p - 1)) classes: 2, 8, 64; the first pattern is all +
    for p, n in ((3, 2), (4, 8), (5, 64)):
        classes = cg.sign_classes(cg.transitive(p))
        assert len(classes) == n and np.all(classes[0][cg.transitive(p).T] == 1.0)
        assert len({c.tobytes() for c in classes}) == n
    adj = cg.tournaments(4)[2]["adj"]
    m = cg.drift(adj, cg.indegree_rates(adj), 0.4 * cg.sign_classes(adj)[3])
    flip = np.diag([1.0, -1.0, 1.0, -1.0])                    # X_2 -> -X_2, X_4 -> -X_4
    a, b = cg.constants(m), cg.constants(flip @ m @ flip)
    assert a["rho"] == pytest.approx(b["rho"], rel=1e-10) and a["rho_weak"] == pytest.approx(b["rho_weak"], rel=1e-10)


def test_the_constants_are_those_of_part1_population():
    # the triangle at eps = 1 (results/cov/part1_population.csv of 29 October): rho = 29/15, rho_weak = 21/25
    m = triangle(1.0)
    k, ref = cg.constants(m), pp.population(m, 2.0 * np.eye(3))
    assert k["rho"] == pytest.approx(29 / 15, abs=1e-10) and k["rho_weak"] == pytest.approx(21 / 25, abs=1e-10)
    assert np.allclose(k["P"], ref["P"], atol=1e-10) and k["rho"] == pytest.approx(ref["rho"], abs=1e-10)
    assert k["rank_ok"] and k["resid"] < 1e-12
    m = cg.drift(cg.chain(4), (1, 2, 3, 4), 0.7)               # not complete: the same constants, no zero residual
    k, ref = cg.constants(m), pp.population(m, 2.0 * np.eye(4))
    assert k["rho"] == pytest.approx(ref["rho"], abs=1e-10) and k["rho_weak"] == pytest.approx(ref["rho_weak"], abs=1e-10)
    assert k["resid"] > 1e-3


def test_one_edge_closed_forms():
    # the section's p = 2 example: rho_weak = Sigma_22 / Sigma_11, rho = rho_weak + 2|w| / (d_1 + d_2)
    for d1, d2, w in ((1.0, 2.0, 1.0), (1.0, 2.0, -1.5), (0.7, 1.9, 0.3)):
        ev = cg.evaluate(cg.drift(cg.transitive(2), (d1, d2), w), checks=True)
        weak = d1 / d2 + w ** 2 / (d2 * (d1 + d2))
        assert ev["rho_weak"] == pytest.approx(weak, abs=1e-12)
        assert ev["rho"] == pytest.approx(weak + 2 * abs(w) / (d1 + d2), abs=1e-12)
        assert ev["t_star"] == pytest.approx(1 - weak, abs=1e-9) and ev["t_closed"] == pytest.approx(1 - weak, abs=1e-12)


def test_the_identity_holds_on_complete_graphs_with_and_without_a_cycle():
    rng = np.random.default_rng(7)
    graphs = [cg.transitive(p) for p in (3, 5, 7)] + [g["adj"] for p in (3, 4, 5) for g in cg.tournaments(p)[1:4]]
    for adj in graphs:
        m, eps = cg.random_model(rng, adj)
        ev = cg.evaluate(m, checks=True)
        if ev["ill"]:
            continue
        scale = max(1.0, ev["rho_weak"])
        assert ev["rank_ok"] and ev["resid"] < 1e-9                        # the support columns span col(A)
        assert abs(ev["t_star"] - (1 - ev["rho_weak"])) < 1e-8 * scale     # the certificate LP
        assert abs(ev["t_closed"] - (1 - ev["rho_weak"])) < 1e-9 * scale   # the unique certificate
        assert ev["rho_kernel"] == pytest.approx(ev["rho"], rel=1e-8)      # rho from ker A = {QK}
        if abs(ev["t_star"]) > 1e-6:
            assert ev["bp"] == (ev["t_star"] > 0)                          # Zhang, Yin & Cheng


def test_the_identity_needs_completeness():
    # the chain 1 -> 2 -> 3 with d = (1, 2, 3), eps = 1 (the section's example): t* = 0.373, 1 - rho_weak = -0.249
    m = cg.drift(cg.chain(3), (1, 2, 3), 1.0)
    ev = cg.evaluate(m)
    assert ev["t_star"] == pytest.approx(0.373, abs=1e-3) and 1 - ev["rho_weak"] == pytest.approx(-0.249, abs=1e-3)
    assert ev["bp"]
    with pytest.raises(ValueError):
        cg.unique_certificate(m, cg.constants(m)["sigma"])
    # one edge less than complete is enough: the slack is zero for k = 0 only
    eps = np.array([0.5, 1.0])
    full = cg.deletion_task((4, (), eps))
    one = cg.deletion_task((4, (1,), eps))
    assert all(abs(r["slack"]) < 1e-9 for r in full) and all(r["slack"] > 1e-2 for r in one)
    assert one[0]["k"] == 1 and one[0]["removed"] == "1>3"


def test_a_normal_drift_matrix_ties_with_its_transpose():
    # the 3-cycle with equal rates and weights: M*' solves the same Lyapunov equation with the same l1 norm, so
    # rho_weak = 1 and t* = 0 exactly, whatever the weight and the signs
    adj = cg.tournaments(3)[1]["adj"]
    for signs in cg.sign_classes(adj):
        m = cg.drift(adj, (1.0, 1.0, 1.0), 0.5 * signs)
        assert np.allclose(m @ m.T, m.T @ m)
        sigma = cg.constants(m)["sigma"]
        assert np.allclose(m.T @ sigma + sigma @ m, -2.0 * np.eye(3))
        ev = cg.evaluate(m, checks=True)
        assert ev["rho_weak"] == pytest.approx(1.0, abs=1e-10) and abs(ev["t_star"]) < 1e-8
        assert cg.classify(ev["rho"], ev["rho_weak"], ev["t_star"]) == "T"
    assert cg.classify(0.5, 0.4, 0.6) == "A" and cg.classify(1.5, 0.4, 0.6) == "B"
    assert cg.classify(1.5, 1.2, 0.3) == "R" and cg.classify(1.5, 1.2, -0.2) == "F"


def test_the_scaled_minimum_l1_fit_is_part1s_and_survives_rates_far_apart():
    m = triangle(0.5)
    a = cg.constants(m)["a"]
    assert np.allclose(cg.min_l1_fit(a, 2.0 * np.eye(3)), pp.min_l1_fit(a, 2.0 * np.eye(3)), atol=1e-7)
    assert np.allclose(cg.min_l1_fit(a, 2.0 * np.eye(3)), m, atol=1e-9)
    m = cg.drift(cg.chain(9), cg.rates("geom", 9), 0.5)        # d = 1 .. 256: t* = 0.49, unscaled HiGHS misses 1e-8
    ev = cg.evaluate(m)
    assert ev["t_star"] > 0.4 and ev["bp"] and ev["bp_err"] < 1e-9 * 256
    m = triangle(2.0)                                          # t* < 0: another exact fit has the smaller l1 norm
    m0 = cg.min_l1_fit(cg.constants(m)["a"], 2.0 * np.eye(3))
    assert np.abs(m0).sum() < np.abs(m).sum() - 1e-3 and not cg.evaluate(m)["bp"]


def test_the_triangles_thresholds_are_those_of_29_october():
    # part1_intervals.csv (cov), triangle: rho < 1 up to 0.34, rho_weak < 1, t* > 0 and m(0+) = M* up to 1.36
    adj = cg.transitive(3)
    rows = cg.sweep_task(("by_p", "complete3", "dag", adj, cg.rates("arith", 3), "arith", 0, np.where(adj.T, 1.0, 0.0),
                          True, cg.EPS[:100]))
    thr = cg.sweep_thresholds(rows)[0]
    assert (thr["rho_up_to"], thr["weak_up_to"], thr["t_up_to"], thr["bp_up_to"]) == (0.34, 1.36, 1.36, 1.36)
    assert thr["max_slack"] < 1e-9 and thr["n_stable"] == 100
    eps = np.array([0.1, 0.2, 0.3, 0.4])
    assert cg.first_run(eps, np.array([True, True, False, True])) == 0.2
    assert cg.first_run(eps, np.array([False, True, True, True])) == 0.0
    assert cg.first_run(eps, np.ones(4, dtype=bool)) == 0.4


def test_a_complete_graph_with_a_cycle_fails_along_the_sweep_and_stops_at_instability():
    g = cg.tournaments(3)[1]
    signs = cg.sign_classes(g["adj"])[0]
    rows = cg.sweep_task(("tournaments", g["name"], "cyclic", g["adj"], cg.indegree_rates(g["adj"]), "indegree", 0,
                          signs, True, np.array([0.1, 1.0, 1.9, 2.5])))
    assert [r["stable"] for r in rows] == [True, True, True, False]       # -2 + eps is an eigenvalue
    assert all(r["rho"] > 1 and r["rho_weak"] >= 1 - 1e-9 for r in rows[:3]) and np.isnan(rows[3]["rho"])
    thr = cg.sweep_thresholds(rows)[0]
    assert thr["rho_up_to"] == 0.0 and thr["weak_up_to"] == 0.0 and thr["t_up_to"] == 0.0 and thr["stable_up_to"] == 1.9


def test_the_random_tasks_are_reproducible_and_the_summaries_count():
    task = ("cyclic", "t4_1122", 4, cg.tournaments(4)[3]["adj"], 6, 11)
    a, b = cg.identity_task(task), cg.identity_task(task)
    assert a == b and len(a) == 6
    summary = cg.identity_summary(a + cg.identity_task(("dag", "t4_dag", 4, cg.transitive(4), 6, 12)))
    assert [(s["family"], s["draws"]) for s in summary] == [("cyclic", 6), ("dag", 6)]
    assert all(s["max_dev_lp"] < 1e-8 and s["max_dev_closed"] < 1e-8 and s["bp_disagrees"] == 0 for s in summary)
    rows = cg.census_task(("dag", "t3_dag", 3, cg.transitive(3), "common", 40, 5))
    assert len(rows) == 40 and all(r["cls"] in "ABF" for r in rows)        # no class R on a complete graph
    summary, bins = cg.census_summary(rows)
    assert summary[0]["draws"] == 40 and summary[0]["n_R"] == 0
    assert summary[0]["t_pos_lp"] == pytest.approx(summary[0]["weak_lt1_lp"])
    assert sum(b["draws"] for b in bins) == 40


def test_the_best_case_search_stays_in_its_box():
    adj = cg.tournaments(3)[1]["adj"]
    for box, (ratio, w_lo, w_hi) in cg.BOXES.items():
        x = np.array([np.log(ratio), -np.log(ratio), 0.0, 1.0, -1.0, 0.0])
        m = cg.unpack(x, adj, box)
        assert np.allclose(sorted(-np.diag(m)), sorted([ratio, 1 / ratio, 1.0]))
        assert sorted(np.abs(m[adj.T])) == pytest.approx([w_lo, w_hi, w_hi])
    unstable = cg.unpack(np.array([0.0, 0.0, 0.0, 0.9, 0.9, 0.9]), adj, "census")   # weights ~ 5 > d = 1, all +
    assert not cg.is_stable(unstable) and cg.neg_margin(np.array([0.0, 0.0, 0.0, 0.9, 0.9, 0.9]), adj, "census") == 50.0
    best = cg.best_task(("t3_111", adj, "census", 3, 8, 6))
    assert best["t_search"] == pytest.approx(1 - best["rho_weak"], abs=1e-9)
    assert best["t_star"] == pytest.approx(best["t_search"], abs=1e-7) and best["d_ratio"] <= 16 * (1 + 1e-9)


def test_the_weight_floor_table_is_monotone_and_the_smallest_rho_stays_above_one():
    base = {"p": 3, "graph": "g", "t_star": 0.0, "bp": True, "rho": 2.0, "cond": 10.0, "d_ratio": 2.0, "w_min": 0.1,
            "w_max": 1.0, "matrix": ""}
    runs = [{**base, "box": "floor0.1", "t_search": 0.02}, {**base, "box": "floor0.1", "t_search": 0.05},
            {**base, "box": "floor1", "t_search": 0.08}]
    census = [{**base, "box": "census", "t_search": 0.03}, {**base, "box": "wide", "t_search": 0.9}]
    table = cg.floor_summary(runs, census)                    # a higher floor's optimum is admitted by a lower floor
    assert [(r["floor"], r["t_search"], r["t_env"]) for r in table] == [(0.01, 0.03, 0.08), (0.1, 0.05, 0.08),
                                                                        (1.0, 0.08, 0.08)]
    adj = cg.tournaments(3)[1]["adj"]
    r = cg.rho_task(("t3_111", adj, "census", 3, 8, 6))
    assert r["rho"] >= 1.0 - 1e-9 and r["rho_weak"] <= r["rho"] + 1e-12 and r["d_ratio"] <= 16 * (1 + 1e-9)
    assert cg.rho_summary([r, {**r, "rho": r["rho"] + 1.0, "seed": 9}])[0]["seed"] == 3


def test_a_complete_graph_with_a_cycle_can_have_a_positive_margin_away_from_the_diagonal():
    # the 3-cycle 1 -> 2 -> 3 -> 1 into the sink 4 with every |weight| >= 1 (results/floor.csv, rounded): the lasso's
    # rho is 5, yet M* is the unique minimum-l1 fit
    m = np.array([[-1.7, 0, -1.2, 0], [-1.0, -0.25, 0, 0], [0, -2.5, -1.1, 0], [1.0, -1.0, -1.6, -4.0]])
    adj = (m != 0).T & ~np.eye(4, dtype=bool)
    assert cg.is_complete(adj) and cg.has_cycle(adj) and cg.is_stable(m) and cg.edge_string(adj) == "1>2 1>4 2>3 2>4 3>1 3>4"
    ev = cg.evaluate(m, checks=True)
    assert ev["t_star"] == pytest.approx(0.2416, abs=1e-4) and ev["t_closed"] == pytest.approx(0.2416, abs=1e-4)
    assert ev["rho_weak"] == pytest.approx(0.7584, abs=1e-4) and ev["rho"] == pytest.approx(4.993, abs=1e-3) and ev["bp"]
