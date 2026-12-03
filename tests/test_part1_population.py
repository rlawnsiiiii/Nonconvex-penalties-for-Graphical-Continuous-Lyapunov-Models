"""next_steps/Oct2026/291026/part1_population.py: the Part 1 graphs of next_steps/Oct2026/261026/step2_261026.md in the population,
with rho, rho_weak, t*, m(0+) and the adaptive lasso's rho_w.

The drift matrices are the ones of the note; the lasso's constants agree with gclmth.conditions and, with the
diagonal free, the two LPs with gclmth's (a different parametrisation of the exact fits); t* > 0 exactly where the
minimum-l1 fit is M*, and t* >= 1 - rho_weak; near the diagonal everything is set by max d_t / d_h (step 1); the
boundaries of the step-2 table (independent scratch code) come out again; the pilot is the population lasso at
lam_0 with the rate 3.24 of step 3; everything is invariant under M* -> 2 M*.  On the standardised scale the model
is exact and P is the 22 Oct study's, at corr(Sigma*)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "next_steps" / "Oct2026" / "291026"))
sys.path.insert(0, str(ROOT / "next_steps" / "Oct2026" / "201026"))

import gclmth  # noqa: E402
import part1_population as pp  # noqa: E402
import rho_w_study as st  # noqa: E402


def depth(edges, p: int) -> np.ndarray:
    """The length of the longest directed path into each node (nodes numbered from 1)."""
    dep = np.zeros(p, dtype=int)
    for _ in range(p):
        for t, h in edges:
            dep[h - 1] = max(dep[h - 1], dep[t - 1] + 1)
    return dep


def lps(name: str, eps: float, penalize_diagonal: bool = True):
    m = pp.drift(name, eps)
    pop = pp.population(m, 2.0 * np.eye(m.shape[0]))
    t = pp.certificate(pop["a"], m, penalize_diagonal)
    m0 = pp.min_l1_fit(pop["a"], 2.0 * np.eye(m.shape[0]), penalize_diagonal)
    return m, pop, t, m0


def test_drift_matrices():
    e = 0.7
    assert np.array_equal(pp.drift("chain3", e), [[-1, 0, 0], [e, -2, 0], [0, e, -3]])
    assert np.array_equal(pp.drift("collider", e), [[-1, 0, 0], [0, -1, 0], [e, e, -2]])
    assert np.array_equal(pp.drift("triangle", e), [[-1, 0, 0], [e, -2, 0], [e, e, -3]])
    assert np.array_equal(pp.drift("diamond_neg", e), [[-1, 0, 0, 0], [-e, -2, 0, 0], [e, 0, -2, 0], [0, e, e, -3]])
    assert pp.drift("par3_neg", e)[1, 0] == -e and (pp.drift("par3_neg", e)[2:4, 0] == e).all()
    assert len(pp.GRAPHS) == 11 and len(pp.EPS) == 300 and pp.EPS[0] == 0.02 and pp.EPS[-1] == 6.0
    for name, (d, edges, signs) in pp.GRAPHS.items():
        m = pp.drift(name, e)
        p = len(d)
        assert (m != 0).sum() == p + len(edges) and np.allclose(np.sort(np.linalg.eigvals(m).real), -np.sort(d)[::-1])
        assert all(d[t - 1] < d[h - 1] for t, h in edges)                      # right ordering on every edge
        if name != "chain3_close":
            assert np.array_equal(d, 1 + depth(edges, p))
    assert pp.GRAPHS["chain3_close"][0] == (1, 1.2, 1.44)


@pytest.mark.parametrize("name, eps", [("chain3", 0.5), ("par3", 1.3), ("collider", 2.0), ("diamond_neg", 0.9)])
def test_lasso_constants_match_gclmth(name, eps):
    m = pp.drift(name, eps)
    pop = pp.population(m, 2.0 * np.eye(m.shape[0]))
    ref = gclmth.conditions(m, 2.0 * np.eye(m.shape[0]))
    for key in ("rho", "rho_weak", "c_gamma", "lam_min"):
        assert pop[key] == pytest.approx(ref[key], rel=1e-9)
    assert np.allclose(pop["sigma"], gclmth.lyap_cov(m, 2.0 * np.eye(m.shape[0])))


@pytest.mark.parametrize("name, eps", [("chain3", 0.5), ("chain3", 3.0), ("collider", 1.5), ("par3_neg", 1.0)])
def test_free_diagonal_lps_match_gclmth(name, eps):
    """With the diagonal free, t* and the minimum-l1 fit are gclmth's (exact fits written as M0 + W Sigma^-1)."""
    m, pop, t, m0 = lps(name, eps, penalize_diagonal=False)
    sigma, c = pop["sigma"], 2.0 * np.eye(m.shape[0])
    assert t == pytest.approx(gclmth.bp_certificate(sigma, c, m)["t_star"], abs=1e-7)
    ref = gclmth.min_l1_exact_fit(sigma, c)
    off = ~np.eye(m.shape[0], dtype=bool)
    assert np.abs(m0[off]).sum() == pytest.approx(np.abs(ref[off]).sum(), rel=1e-8)
    assert np.allclose(m0 @ sigma + sigma @ m0.T + c, 0.0, atol=1e-9)              # an exact fit
    if t > 1e-9:                                                                   # unique: both are M*
        assert np.allclose(m0, m, atol=1e-8) and np.allclose(ref, m, atol=1e-8)


@pytest.mark.parametrize("name", ["chain3", "par3", "fork", "triangle", "diamond_neg"])
def test_certificate_decides_the_minimum_l1_fit(name):
    """t* > 0 iff M* is the minimum-l1 exact fit; otherwise the fit has a strictly smaller l1 norm."""
    for eps in (0.3, 1.0, 2.0, 3.0, 4.5):
        m, pop, t, m0 = lps(name, eps)
        assert t >= 1.0 - pop["rho_weak"] - 1e-9
        exact = np.allclose(m0, m, rtol=0.0, atol=pp.EXACT_TOL * np.abs(m).max())
        assert (t > pp.T_TOL) == exact
        if not exact:
            assert np.abs(m0).sum() < np.abs(m).sum() - 1e-9


@pytest.mark.parametrize("name, ratio", [("chain3", 2 / 3), ("chain3_close", 1 / 1.2), ("par3", 2 / 3),
                                         ("collider", 1 / 2), ("fork", 1 / 2)])
def test_near_diagonal_all_constants_are_max_d_ratio(name, ratio):
    """Step 1: near the diagonal rho, rho_weak and 1 - t* all equal max over edges of d_t / d_h."""
    m, pop, t, m0 = lps(name, 1e-3)
    assert pop["rho"] == pytest.approx(ratio, abs=5e-3)
    assert pop["rho_weak"] == pytest.approx(ratio, abs=5e-3)
    assert 1.0 - t == pytest.approx(ratio, abs=5e-3)
    assert np.allclose(m0, m, atol=1e-10)


@pytest.mark.parametrize("name, weak_from, exact_to", [("chain3", 0.62, 2.44), ("par3", 0.18, 1.64),
                                                       ("triangle", 1.38, 1.36), ("collider", 0.98, 1.82)])
def test_boundaries_of_the_step2_table(name, weak_from, exact_to):
    """next_steps/Oct2026/261026/step2_261026.md, Part 1 (scratch code with its own design matrix and LPs)."""
    step = 0.02
    assert lps(name, round(weak_from - step, 2))[1]["rho_weak"] < 1.0 < lps(name, weak_from)[1]["rho_weak"]
    _, _, t_in, _ = lps(name, exact_to)
    _, _, t_out, _ = lps(name, round(exact_to + step, 2))
    assert t_in > 0.0 > t_out


def test_pilot_is_the_population_lasso_at_lam0():
    """Chain d = (1, 2, 3), eps = 1 (class R): the pilot meets the lasso's KKT conditions, keeps S, keeps the
    non-edge M_31 at O(lam_0), so rho_w is O(lam_0); the error is 3.24 lam_0 (step 3)."""
    row, pilots = pp.one_point(("chain3", 1.0, (1e-3, 1e-4), "cov"))
    assert row["rho_weak"] > 1.0 and row["t_star"] > 0.0 and row["bp_exact"] and row["bp_rho_w"] == 0.0
    by = {r["ratio"]: r for r in pilots}
    for r in by.values():
        assert r["converged"] and r["kkt"] < 1e-4
        assert r["n_missed_off"] == r["n_missed_diag"] == 0 and r["n_kept_nonedges"] == 1 and r["worst"] == "M_31"
        assert r["pilot_err"] / r["lam0"] == pytest.approx(3.24, abs=0.01)
        assert 0.0 < r["rho_w"] <= row["rho"] * r["r"] + 1e-12
    assert by[1e-3]["rho_w"] / by[1e-4]["rho_w"] == pytest.approx(10.0, rel=0.02)


def test_invariant_under_scaling_the_drift(monkeypatch):
    """M* -> 2 M* with C fixed: Sigma halves, P, t* and the pilot's weights do not change."""
    row, pilots = pp.one_point(("chain3", 1.0, (1e-3,), "cov"))
    d, edges, signs = pp.GRAPHS["chain3"]
    monkeypatch.setitem(pp.GRAPHS, "chain3", (tuple(2 * x for x in d), edges, signs))
    row2, pilots2 = pp.one_point(("chain3", 2.0, (1e-3,), "cov"))
    assert row2["rho"] == pytest.approx(row["rho"], rel=1e-8)
    assert row2["rho_weak"] == pytest.approx(row["rho_weak"], rel=1e-8)
    assert row2["t_star"] == pytest.approx(row["t_star"], abs=1e-7)
    assert row2["bp_exact"] == row["bp_exact"]
    assert pilots2[0]["rho_w"] == pytest.approx(pilots[0]["rho_w"], rel=1e-3)


def test_runs_and_table_entries():
    eps = np.array([0.02, 0.04, 0.06, 0.08, 0.10])
    assert pp.runs(eps, np.array([1, 1, 0, 1, 1], bool)) == [(0.02, 0.04), (0.08, 0.10)]
    assert pp.up_to(eps, np.array([1, 1, 0, 1, 1], bool)) == "0.04; 0.08-0.10"
    assert pp.up_to(eps, np.array([0, 1, 1, 0, 0], bool)) == "-; 0.04-0.06"
    assert pp.up_to(eps, np.ones(5, bool)) == "all"
    assert pp.up_to(eps, np.zeros(5, bool)) == "never"


@pytest.mark.parametrize("name, eps", [("chain3", 1.0), ("par3", 0.7), ("fork", 2.3)])
def test_standardised_model_is_the_22_oct_studys(name, eps):
    """corr: (D^-1 M* D, 2 D^-2) solves the Lyapunov equation with corr(Sigma*), and P, rho, rho_weak are the ones
    rho_w_study.population computes at corr(Sigma*) (slides/281026, F4-F6)."""
    m_std, c_std = pp.model(name, eps, "corr")
    pop = pp.population(m_std, c_std)
    ref = st.population(pp.drift(name, eps), 2.0 * np.eye(m_std.shape[0]))
    assert np.allclose(np.diag(pop["sigma"]), 1.0) and np.allclose(pop["sigma"], ref["r_pop"])
    assert np.allclose(m_std @ pop["sigma"] + pop["sigma"] @ m_std.T + c_std, 0.0, atol=1e-12)
    assert np.array_equal(m_std != 0, pp.drift(name, eps) != 0) and np.array_equal(np.sign(m_std), np.sign(pp.drift(name, eps)))
    assert np.allclose(pop["P"], ref["P"]) and pop["rho"] == pytest.approx(ref["rho"]) and pop["rho_weak"] == pytest.approx(ref["rho_weak"])
    assert pp.model(name, eps, "cov")[1].tolist() == (2.0 * np.eye(m_std.shape[0])).tolist()
    with pytest.raises(ValueError):
        pp.model(name, eps, "log")
