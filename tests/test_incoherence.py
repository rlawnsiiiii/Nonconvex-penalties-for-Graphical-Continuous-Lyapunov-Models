"""simulations/diagnostics/incoherence.py: Definition 8.1 of Zhou, van de Geer & Buehlmann (2009) on the design of
the direct loss.  kappa must be the dual of the weighted lasso on the non-edges whenever that lasso finds the true
signed support (population, correct C: lambda cancels), and kappa > 1 must rule that support out at every lambda."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "simulations" / "diagnostics"))

import incoherence as inc  # noqa: E402
from gclm.config import S1Config  # noqa: E402
from gclm.data.simulate import CChoice, draw_instance, estimation_volatility  # noqa: E402
from gclm.lyapunov import design_matrix, solve_lyapunov, vec  # noqa: E402
from gclm.objective.direct import diagonal_fit, direct_grad  # noqa: E402
from gclm.objective.penalties import penalty_weights  # noqa: E402
from gclm.solvers.path import adaptive_lasso_path  # noqa: E402
from gclm.solvers.proxgrad import solve_fista  # noqa: E402


@pytest.fixture
def model():
    """Edges 0 -> 1, 1 -> 2, 0 -> 3 on the correlation scale, with the C that makes the truth exact."""
    m = np.array([[-1.5, 0, 0, 0], [0.6, -1.2, 0, 0], [0, -0.7, -1.8, 0], [0.5, 0, 0, -1.0]])
    sigma = solve_lyapunov(m, 2.0 * np.eye(4))
    s = np.sqrt(np.diag(sigma))
    return m * np.outer(1 / s, s), sigma / np.outer(s, s), np.diag(2.0 / s ** 2)


def weights_for(m, w_nonedge):
    w = np.where(m != 0, 1.0, w_nonedge)
    np.fill_diagonal(w, 0.0)
    return w


def weighted_lasso(m, r, c, w, rel_lams):
    """Weighted-lasso solutions at lambda = rel * lambda_max, and their duals |grad_j| / (lambda w_j) on S^c."""
    off = ~np.eye(len(m), dtype=bool)
    lam_max = (np.abs(direct_grad(diagonal_fit(r, c), r, c))[off] / w[off]).max()
    out = []
    for rel in rel_lams:
        lam = rel * lam_max
        m_hat = solve_fista(r, c, lam, weights=w, tol=1e-14, max_iter=2_000_000)
        signed = np.array_equal(np.sign(m_hat), np.sign(m))
        dual = (np.abs(direct_grad(m_hat, r, c))[m == 0] / (lam * w[m == 0])).max()
        out.append((signed, dual))
    return out


@pytest.mark.parametrize("w_nonedge", [10.0, 3.0])
def test_kappa_is_the_lambda_free_dual_of_the_weighted_lasso_on_the_non_edges(model, w_nonedge):
    m, r, c = model
    res = inc.incoherence(r, m, weights_for(m, w_nonedge))
    assert res["kappa"] < 1 and res["n_missed"] == 0 and res["lam_min"] > 0
    for signed, dual in weighted_lasso(m, r, c, weights_for(m, w_nonedge), (1e-1, 1e-3, 1e-5)):
        assert signed
        assert dual == pytest.approx(res["kappa"], rel=1e-6)


def test_kappa_above_one_rules_out_the_true_signed_support_at_every_lambda(model):
    m, r, c = model
    w = weights_for(m, 0.3)
    assert inc.incoherence(r, m, w)["kappa"] > 1
    for signed, _ in weighted_lasso(m, r, c, w, np.logspace(-1, -5, 5)):
        assert not signed


def test_unit_weights_give_the_weak_constant_from_the_explicit_design(model):
    m, r, _ = model
    a = design_matrix(r)
    s = vec(m != 0)                                       # the diagonal is nonzero: S with the diagonal
    p_mat = a[:, ~s].T @ a[:, s] @ np.linalg.inv(a[:, s].T @ a[:, s])
    z = np.where(vec(np.eye(4, dtype=bool))[s], 0.0, np.sign(vec(m)[s]))   # unpenalised diagonal: 0
    res = inc.incoherence(r, m, penalty_weights(4))
    assert res["kappa"] == pytest.approx(np.abs(p_mat @ z).max(), rel=1e-10)
    assert res["kappa"] > 1 and res["worst_is_reverse"]  # the lasso fails here, at the reverse of a true edge


def test_infinite_weights_miss_a_true_edge_or_drop_a_non_edge(model):
    m, r, _ = model
    w = weights_for(m, 3.0)
    w[1, 0] = np.inf                                      # the true edge 0 -> 1
    res = inc.incoherence(r, m, w)
    assert res["n_missed"] == 1 and math.isinf(res["kappa"]) and not res["suff_85"]
    w = weights_for(m, 1.0)
    w[0, 1] = np.inf                                      # its reverse, the worst non-edge with unit weights
    assert inc.incoherence(r, m, w)["kappa"] < inc.incoherence(r, m, weights_for(m, 1.0))["kappa"]
    w = np.full((4, 4), np.inf)
    w[m != 0] = 1.0                                       # every non-edge excluded: nothing can leak
    assert inc.incoherence(r, m, w)["kappa"] == 0.0


def test_the_pilot_and_weights_are_the_campaigns():
    cfg = S1Config()
    rng = np.random.default_rng([cfg.seed, 5, 2, 0, 0])
    _, _, _, sigma_hat, scale = draw_instance(5, 2, 1000, CChoice.ID, rng, standardize=True, return_scale=True)
    c_est = estimation_volatility(scale, "variance")
    pilot, weights, _ = inc.pilot_of(sigma_hat, c_est, cfg, cfg.tol, 50_000)
    path = adaptive_lasso_path(sigma_hat, c_est, n_lambda=cfg.n_lambda, ratio=cfg.lambda_ratio, tol=cfg.tol)
    assert np.array_equal(pilot, path.pilot) and np.array_equal(weights, path.weights)


def test_n_tag_spells_sample_sizes_as_the_campaign_cells():
    assert [inc.n_tag(n) for n in (1000, 10000, 100000, math.inf, 500)] == ["1000", "1e4", "1e5", "inf", "500"]
