"""next_steps/Oct2026/221026/rho_w_study.py: the weighted irrepresentability constants of Theorem W.1 / Corollary W.4
(next_steps/Oct2026/211026/adaptive_lasso_theorem_211026.md) with the diagonal penalised.

With unit weights they must be DDK's rho and weak constant; rho_w is bounded by rho * r and excluded entries drop
out; an entry of S with weight inf gives inf.  In the population with the correct C, rho_w_sgn must be the
lambda-free dual of the weighted lasso on the non-edges whenever that lasso has the signed support of M*, so
rho_w_sgn < 1 lets the support in and rho_w_sgn > 1 keeps it out."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "next_steps" / "Oct2026" / "221026"))

import rho_w_study as st  # noqa: E402
from gclm.config import S1Config  # noqa: E402
from gclm.data.simulate import CChoice, draw_instance, estimation_volatility  # noqa: E402
from gclm.lyapunov import solve_lyapunov, vec  # noqa: E402
from gclm.objective.direct import direct_grad, lambda_max  # noqa: E402
from gclm.solvers.proxgrad import solve_fista  # noqa: E402


@pytest.fixture
def model():
    """Edges 1 -> 2, 2 -> 3, 1 -> 4 (entries (1,0), (2,1), (3,0)), true C = 2I, with the standardised model:
    drift D^-1 M D, covariance R* = corr(Sigma*), volatility 2 diag(1 / sd^2)."""
    m = np.array([[-1.5, 0, 0, 0], [0.6, -1.2, 0, 0], [0, -0.7, -1.8, 0], [0.5, 0, 0, -1.0]])
    sigma = solve_lyapunov(m, 2.0 * np.eye(4))
    sd = np.sqrt(np.diag(sigma))
    return m, m * np.outer(1 / sd, sd), sigma / np.outer(sd, sd), np.diag(2.0 / sd ** 2)


def test_unit_weights_give_ddk_constants(model):
    m, m_std, r, c = model
    pop = st.population(m, 2.0 * np.eye(4))
    assert pop["identified"] and pop["P"].shape == (16 - 7, 7)
    assert np.allclose(m_std @ r + r @ m_std.T + c, 0.0)                 # the standardised model is exact
    w = st.weighted(pop["P"], m, np.ones((4, 4)))
    assert w["rho_w"] == pytest.approx(pop["rho"]) and w["rho_w_sgn"] == pytest.approx(pop["rho_weak"])
    assert w["r"] == 1.0 and w["bound"] == pytest.approx(pop["rho"]) and w["n_kept_nonedges"] == 9
    assert w["n_missed_off"] == w["n_missed_diag"] == 0 and w["frac_excluded"] == 0.0


def test_rho_w_bounded_by_rho_r_and_excluded_entries_drop_out(model):
    m, *_ = model
    pop = st.population(m, 2.0 * np.eye(4))
    rng = np.random.default_rng(0)
    weights = np.exp(rng.normal(size=(4, 4)))
    full = st.weighted(pop["P"], m, weights)
    assert 0 < full["rho_w"] <= full["bound"] + 1e-12 and full["rho_w_sgn"] <= full["rho_w"] + 1e-12
    # the ratio r does not see the normalisation, nor does rho_w
    scaled = st.weighted(pop["P"], m, 7.3 * weights)
    assert scaled["rho_w"] == pytest.approx(full["rho_w"]) and scaled["r"] == pytest.approx(full["r"])
    # excluding the worst non-edge can only lower rho_w; excluding every non-edge gives 0 and r = 0
    i, j = full["worst"] % 4, full["worst"] // 4
    assert m[i, j] == 0
    w2 = weights.copy()
    w2[i, j] = np.inf
    less = st.weighted(pop["P"], m, w2)
    assert less["rho_w"] <= full["rho_w"] and less["frac_excluded"] == pytest.approx(1 / 9)
    w3 = np.where(m != 0, weights, np.inf)
    none = st.weighted(pop["P"], m, w3)
    assert none["rho_w"] == none["rho_w_sgn"] == none["r"] == 0.0 and none["n_kept_nonedges"] == 0


def test_weight_inf_on_the_support_fails_the_condition(model):
    m, *_ = model
    pop = st.population(m, 2.0 * np.eye(4))
    w = np.ones((4, 4))
    w[1, 0] = np.inf                                                        # a true edge zeroed by the pilot
    out = st.weighted(pop["P"], m, w)
    assert out["n_missed_off"] == 1 and out["n_missed_diag"] == 0
    assert math.isinf(out["rho_w"]) and math.isinf(out["rho_w_sgn"]) and math.isinf(out["r"])
    w = np.ones((4, 4))
    w[2, 2] = np.inf                                                        # a diagonal entry shrunk to zero
    out = st.weighted(pop["P"], m, w)
    assert out["n_missed_diag"] == 1 and math.isinf(out["rho_w"])
    assert math.isinf(st.weighted(None, m, np.ones((4, 4)))["rho_w"])      # Gamma_SS singular: (W1) fails


def weighted_lasso(m_std, r, c, w, rel):
    """The weighted lasso (every entry penalised) at lambda = rel * lambda_max on the population with the
    correct C, and its dual |grad_j| / (lambda w_j) on the non-edges."""
    lam = rel * lambda_max(r, c, penalize_diagonal=True, weights=w)
    m_hat = solve_fista(r, c, lam, weights=w, tol=1e-14, max_iter=2_000_000)
    off_nonedge = (m_std == 0)
    dual = (np.abs(direct_grad(m_hat, r, c))[off_nonedge] / (lam * w[off_nonedge])).max()
    return m_hat, dual


@pytest.mark.parametrize("w_nonedge", [12.0, 4.0])
def test_rho_w_sgn_is_the_dual_of_the_weighted_lasso_on_the_non_edges(model, w_nonedge):
    """Weights that favour the support: the weighted lasso finds the signed support at every small lambda and its
    dual on the non-edges is rho_w_sgn, below 1 (Theorem W.1 in the population, where (W3) and (W4) are free)."""
    m, m_std, r, c = model
    pop = st.population(m, 2.0 * np.eye(4))
    rng = np.random.default_rng(1)
    w = np.where(m != 0, 1.0 + 0.5 * rng.random((4, 4)), w_nonedge)
    out = st.weighted(pop["P"], m, w)
    assert out["rho_w_sgn"] < 1
    for rel in (1e-2, 1e-3):
        m_hat, dual = weighted_lasso(m_std, r, c, w, rel)
        assert np.array_equal(np.sign(m_hat), np.sign(m_std)), "signed support not recovered"
        assert dual == pytest.approx(out["rho_w_sgn"], rel=1e-5, abs=1e-7)


def test_rho_w_sgn_above_one_rules_the_support_out(model):
    """A weight that favours a non-edge: rho_w_sgn > 1, and the weighted lasso never has the support of M*
    (Proposition W.5 in the population)."""
    m, m_std, r, c = model
    pop = st.population(m, 2.0 * np.eye(4))
    s, z, _ = st.signed_support(m)
    worst = int(np.flatnonzero(~s)[np.argmax(np.abs(pop["P"] @ z))])      # the non-edge with the largest |[P z]_j|
    i, j = worst % 4, worst // 4
    assert m[i, j] == 0 and i != j
    w = np.where(m != 0, 1.0, 12.0)
    w[i, j] = 0.5 * float(np.abs(pop["P"] @ z).max())                      # its row of rho_w_sgn becomes 2
    out = st.weighted(pop["P"], m, w)
    assert out["rho_w_sgn"] == pytest.approx(2.0) and out["worst"] == worst
    for rel in (1e-2, 1e-3, 1e-4):
        m_hat, _ = weighted_lasso(m_std, r, c, w, rel)
        assert m_hat[i, j] != 0 and not np.array_equal(m_hat != 0, m_std != 0)


def test_pilot_and_weights_are_the_implemented_ones():
    cfg = S1Config()
    rng = np.random.default_rng([cfg.seed, 6, 1, 0, 3])
    _, _, _, sigma_hat, scale = draw_instance(6, 1, 2000, CChoice.ID, rng, standardize=True, return_scale=True)
    c_est = estimation_volatility(scale, "variance")
    pilot, weights, converged, iters = st.pilot_and_weights(sigma_hat, c_est, cfg, 1e-8, 50_000)
    assert converged and iters > 0
    size = np.abs(pilot)
    expected = np.full((6, 6), np.inf)
    expected[size > 0] = size.max() / size[size > 0]
    assert np.allclose(weights, expected) and np.all(weights[np.isfinite(weights)] >= 1.0)
    assert np.isfinite(np.diag(weights)).sum() == np.count_nonzero(np.diag(pilot))   # the diagonal by the same rule


def test_ratio_moves_the_dense_end():
    """``ratio`` is the pilot's lambda_min / lambda_max: a large ratio gives a sparser dense end, the rows record it,
    and the default is the campaign's 1e-4 (an 8-tuple task, as before the option)."""
    cfg = S1Config()
    rng = np.random.default_rng([cfg.seed, 6, 2, 0, 1])
    _, _, _, sigma_hat, scale = draw_instance(6, 2, 500, CChoice.ID, rng, standardize=True, return_scale=True)
    c_est = estimation_volatility(scale, "variance")
    coarse, *_ = st.pilot_and_weights(sigma_hat, c_est, cfg, 1e-8, 50_000, ratio=1e-1)
    default, *_ = st.pilot_and_weights(sigma_hat, c_est, cfg, 1e-8, 50_000)
    campaign, *_ = st.pilot_and_weights(sigma_hat, c_est, cfg, 1e-8, 50_000, ratio=1e-4)
    assert np.array_equal(default, campaign) and np.count_nonzero(coarse) < np.count_nonzero(default)
    _, rows, _, _ = st.one_graph((6, "random", 2, 1, (500,), ("variance",), 1e-8, 50_000, 1e-1))
    assert rows[0]["ratio"] == 1e-1
    _, rows, _, _ = st.one_graph((6, "random", 2, 1, (500,), ("variance",), 1e-8, 50_000))
    assert rows[0]["ratio"] == cfg.lambda_ratio == 1e-4


def test_one_graph_rows_are_consistent():
    task = (6, "dag", 1, 0, (math.inf, 1000), ("variance",), 1e-8, 50_000)
    graph_row, rows, m_true, pilots = st.one_graph(task)
    assert graph_row["graph_class"] == "dag" and graph_row["n_two_cycles"] == 0
    assert graph_row["d"] == 6 + graph_row["n_edges"] and len(rows) == 2 and set(pilots) == {("inf", "Cresc"), ("1000", "Cresc")}
    for r in rows:
        assert r["holds"] == (r["rho_w"] < 1.0) and r["holds_sgn"] == (r["rho_w_sgn"] < 1.0)
        assert (r["max_missed_abs"] > 0) == (r["n_missed_off"] > 0)
        if r["n_missed_off"] + r["n_missed_diag"] > 0:
            assert math.isinf(r["rho_w"]) and math.isinf(r["r"])
        else:
            assert math.isfinite(r["rho_w"]) and r["rho_w"] <= r["bound"] + 1e-9
        assert 0 <= r["pilot_nnz_off"] <= 30 and 0 <= r["pilot_nnz_diag"] <= 6 and 0 <= r["frac_excluded"] <= 1
    summary = st.summarise([graph_row], rows, [1])
    assert len(summary) == 2 and all(0 <= s["W2_holds"] <= 100 for s in summary)
