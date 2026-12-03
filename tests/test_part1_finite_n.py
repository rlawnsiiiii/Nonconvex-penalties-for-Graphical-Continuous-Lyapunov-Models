"""next_steps/Oct2026/291026/part1_finite_n.py: the Part 1 graphs at finite n.

The pilot is rho_w_study's, bit for bit; one eps per population class is picked as documented; a replicate is
reproducible from its seed, and n = inf is the population run of part1_population.py; on the standardised scale
the data are standardised with the sample sd and fitted with the rescaled C, as in the campaign."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "next_steps" / "Oct2026" / "291026"))

import part1_finite_n as fn  # noqa: E402
import part1_population as pp  # noqa: E402
import rho_w_study as st  # noqa: E402
from gclm.config import S1Config  # noqa: E402


@pytest.mark.parametrize("ratio", [1e-4, 1e-2])
def test_pilot_path_is_the_implemented_pilot(ratio):
    m = pp.drift("collider", 1.2)
    pop = pp.population(m, 2.0 * np.eye(3))
    path, pilot, weights = fn.pilot_path(pop["sigma"], 2.0 * np.eye(3), ratio)
    pilot_ref, weights_ref, _, _ = st.pilot_and_weights(pop["sigma"], 2.0 * np.eye(3), S1Config(), pp.TOL,
                                                        pp.MAX_ITER, ratio)
    assert np.array_equal(pilot, pilot_ref) and np.array_equal(weights, weights_ref)
    assert path.lambdas.min() == pytest.approx(ratio * path.lambdas.max())


def test_sign_errors_along_a_path():
    m = np.array([[-1.0, 0.0], [0.5, -2.0]])
    path = [np.zeros((2, 2)), np.array([[-1.0, 0.1], [0.4, -2.0]]), np.array([[-0.9, 0.0], [0.3, -1.9]])]
    assert fn.sign_errors(path, m) == 0
    assert fn.sign_errors(path[:2], m) == 1
    assert fn.sign_errors([np.array([[-1.0, 0.0], [-0.5, -2.0]])], m) == 1


def test_class_points_take_the_middle_of_each_run():
    eps = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    weak = [0.5, 0.6, 0.9, 1.2, 1.5, 1.7, 2.0, 2.5, 3.0, 3.5]
    t = [0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01, -0.1, -0.2, -0.3]
    rows = [{"graph": "chain3", "eps": e, "rho_weak": w, "t_star": s, "bp_exact": s > 0}
            for e, w, s in zip(eps, weak, t)]
    assert fn.class_points(rows) == {"chain3": {"AB": 0.2, "R": 0.5, "F": 0.9}}
    rows = [{**r, "rho_weak": 0.5} for r in rows]                 # no class R: the lasso's condition throughout
    assert fn.class_points(rows) == {"chain3": {"AB": 0.5, "F": 0.9}}
    # exact again after a short F stretch (chain3 standardised): the F point is the F point nearest to 1.25 x 0.3
    rows = [{**r, "rho_weak": 1.5, "bp_exact": e not in (0.4, 0.5), "t_star": 0.1 if e not in (0.4, 0.5) else -0.1}
            for r, e in zip(rows, eps)]
    assert fn.class_points(rows) == {"chain3": {"R": 0.8, "F": 0.4}}      # R: the middle of the longer run


def test_replicates_are_reproducible_and_n_inf_is_the_population():
    a = fn.one_rep(("chain3", "R", 1.0, 1000, 3, "cov"))
    b = fn.one_rep(("chain3", "R", 1.0, 1000, 3, "cov"))
    assert {k: v for k, v in a.items() if k != "seconds"} == {k: v for k, v in b.items() if k != "seconds"}
    c = fn.one_rep(("chain3", "R", 1.0, 1000, 4, "cov"))
    assert c["rho_w_r4"] != a["rho_w_r4"]                           # another replicate, other data
    inf = fn.one_rep(("chain3", "R", 1.0, math.inf, 0, "cov"))
    _, pilots = pp.one_point(("chain3", 1.0, (1e-4, 1e-2), "cov"))
    assert inf["rho_w_r4"] == pilots[0]["rho_w"] and inf["rho_w_r2"] == pilots[1]["rho_w"]
    assert inf["ada_min_err_r4"] == 0 and inf["lasso_min_err"] > 0      # class R: only the adaptive lasso


def test_standardised_fit_data_are_the_campaigns():
    """corr: the sample covariance divided by the sample sd, C = 2 diag(1 / s_hat^2); at n = inf the population model."""
    cov, c_cov = fn.fit_data("collider", "R", 1.4, 1000, 0, "cov")
    r, c = fn.fit_data("collider", "R", 1.4, 1000, 0, "corr")
    sd = np.sqrt(np.diag(cov))
    assert np.allclose(np.diag(r), 1.0) and np.allclose(r, cov / np.outer(sd, sd)) and np.allclose(c, np.diag(2 / sd ** 2))
    assert np.array_equal(c_cov, 2.0 * np.eye(3))
    r_inf, c_inf = fn.fit_data("collider", "R", 1.4, math.inf, 0, "corr")
    m_std, c_std = pp.model("collider", 1.4, "corr")
    assert np.allclose(r_inf, pp.population(m_std, c_std)["sigma"]) and np.allclose(c_inf, c_std)
    inf = fn.one_rep(("collider", "R", 1.4, math.inf, 0, "corr"))
    _, pilots = pp.one_point(("collider", 1.4, (1e-4, 1e-2), "corr"))
    assert inf["rho_w_r4"] == pytest.approx(pilots[0]["rho_w"], rel=1e-9, abs=1e-15)
