"""next_steps/Oct2026/301026/population_constants_packages.py: the pilot at lam_0 by cvxpy + Clarabel, scikit-learn's
coordinate descent and R's glmnet, and rho_w from each."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "next_steps" / "Oct2026" / "301026"))

import population_constants_packages as pk  # noqa: E402
from gclm.lyapunov import unvec  # noqa: E402
from gclm.objective.direct import lambda_max  # noqa: E402
from gclm.rbridge import r_available  # noqa: E402
from gclm.solvers.path import lambda_grid  # noqa: E402

pp, st = pk.pp, pk.st


def setup(name: str, eps: float, scale: str):
    m_true, c = pp.model(name, eps, scale)
    pop = pp.population(m_true, c)
    lambdas = np.sort(lambda_grid(lambda_max(pop["sigma"], c, penalize_diagonal=True), 100, pk.RATIO))[::-1]
    return m_true, c, pop, lambdas


def test_clarabel_and_sklearn_solve_the_same_lasso():
    m_true, c, pop, lambdas = setup("chain3", 1.0, "cov")
    a, lam0, p = pop["a"], float(lambdas[-1]), m_true.shape[0]
    ref, info = pk.pilot_clarabel(a, c, lam0)
    assert info["status"] == "optimal" and info["tol"] == 1e-14
    cd, cd_info = pk.pilot_sklearn(a, c, lambdas)
    assert np.abs(cd - ref).max() < 1e-9
    excess = (pk.objective(a, c, lam0, unvec(cd, p)) - pk.objective(a, c, lam0, unvec(ref, p))) / lam0 ** 2
    assert abs(excess) < 1e-6                                              # both at the optimum to far below lam0^2
    assert pp.kkt_violation(pk.snap(unvec(ref, p)), pop["sigma"], c, lam0) < 1e-6   # relative to lam0
    assert pp.kkt_violation(pk.snap(unvec(cd, p)), pop["sigma"], c, lam0) < 1e-6


@pytest.mark.skipif(not r_available("glmnet", "jsonlite"), reason="Rscript with glmnet + jsonlite not available")
def test_glmnet_pilot_runs_and_is_close_where_the_problem_is_benign():
    m_true, c, pop, lambdas = setup("chain3", 1.0, "cov")
    a, lam0, p = pop["a"], float(lambdas[-1]), m_true.shape[0]
    ref, _ = pk.pilot_clarabel(a, c, lam0)
    g, info = pk.pilot_glmnet(a, c, lambdas)
    assert info["thresh"] <= 1e-14
    assert np.abs(g - ref).max() < 1e-2 * lam0                                 # not standardised: a smooth problem
    assert pk.objective(a, c, lam0, unvec(g, p)) - pk.objective(a, c, lam0, unvec(ref, p)) < 1e-4 * lam0 ** 2


def test_rho_w_from_the_exact_pilot_matches_the_study_where_fista_converged():
    m_true, c, pop, lambdas = setup("chain3", 1.0, "cov")
    a, lam0, p = pop["a"], float(lambdas[-1]), m_true.shape[0]
    ref, _ = pk.pilot_clarabel(a, c, lam0)
    w = pk.weights_of(unvec(ref, p), pop["sigma"], c)                      # a p x p matrix
    assert w.shape == (p, p)
    assert np.isfinite(w[np.abs(unvec(ref, p)) >= pk.ZERO_TOL]).all()
    rho_w = st.weighted(pop["P"], m_true, w)["rho_w"]
    study = [r for r in st.read_csv(pk.STUDY / "cov" / "part1_pilots.csv")
             if r["graph"] == "chain3" and abs(r["eps"] - 1.0) < 1e-9 and r["ratio"] == pk.RATIO]
    assert len(study) == 1
    assert rho_w == pytest.approx(study[0]["rho_w"], rel=1e-3)


def test_weights_are_infinite_exactly_where_the_snapped_pilot_is_zero():
    m_true, c, pop, lambdas = setup("fork", 0.5, "cov")
    pilot = m_true.copy()
    pilot[0, 1] = 5e-13                                                    # below the path's snap: a zero
    pilot[0, 2] = 5e-12                                                    # above it: kept
    w = pk.weights_of(pilot, pop["sigma"], c)
    wm = unvec(w, m_true.shape[0]) if w.ndim == 1 else w
    assert np.isinf(wm[0, 1]) and np.isfinite(wm[0, 2])
    assert np.isfinite(wm[np.abs(m_true) > 0]).all()


def test_log_ratio_handles_the_off_scale_values():
    assert pk.log_ratio(0.0, 0.0) == 0.0 and pk.log_ratio(math.inf, math.inf) == 0.0
    assert math.isinf(pk.log_ratio(0.0, 1.0)) and math.isinf(pk.log_ratio(1.0, math.inf))
    assert pk.log_ratio(10.0, 1.0) == pytest.approx(1.0)
