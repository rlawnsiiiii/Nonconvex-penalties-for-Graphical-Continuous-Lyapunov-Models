"""Conditions for recovering a known support, every entry of ``M`` penalised (diagonal included).

In vec coordinates (:func:`gclm.lyapunov.vec`) the direct loss is ``0.5 m' Gamma m - g' m + const`` with
``Gamma = A' A``, ``g = -A' vec(C)``, ``A = A(Sigma)``.  ``S`` is the support of ``vec(M*)`` and ``s`` its signs.

``irrepresentability``      ``P = Gamma*_{S^c S} (Gamma*_SS)^{-1}``, ``rho = ||P||_inf`` (Dettling et al. 2024, (4.1))
                            and ``rho_weak = ||P s||_inf`` (their (G.1)), at the population covariance
``certificate``             ``t* = max t`` s.t. ``(A*' h)_S = s``, ``|(A*' h)_j| <= 1 - t`` on ``S^c``: ``t* > 0`` iff
                            ``M*`` is the unique minimum-l1 exact fit (Fuchs 2004), the end of the lasso path at n = inf
``local_minimiser_exists``  MCP / SCAD: at some lambda of a grid a strict local minimiser with support ``S`` and signs
                            ``s`` exists, by Lemma N.0 (theory note MCP_literature_research_extended.md, 2a.4): (a)
                            stationarity on ``S``, (b) strict dual feasibility off ``S``, (c) curvature
                            ``Gamma_SS - diag(mu) > 0``; all regime patterns

Ported from next_steps/Oct2026/291026/part1_population.py and from the finite-sample pilot of 1 December 2026
(next_steps/Dec2026/gclm_theory_pilot_011226/finite_sample_pilot.py, ``tstar`` and ``exists_concave``);
tests/test_conditions.py checks them against both.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import linprog

from gclm.lyapunov import design_matrix, gram_matrix, solve_lyapunov, vec
from gclm.objective.penalties import canonical, resolve_gamma


def irrepresentability(m_true: np.ndarray, c: np.ndarray) -> dict:
    """``P``, ``rho`` and ``rho_weak`` at ``Sigma* = Sigma(M*, C)``."""
    gam = gram_matrix(solve_lyapunov(m_true, c))
    supp = vec(m_true) != 0
    p_mat = gam[np.ix_(~supp, supp)] @ np.linalg.inv(gam[np.ix_(supp, supp)])
    return {"P": p_mat, "rho": float(np.abs(p_mat).sum(axis=1).max()),
            "rho_weak": float(np.abs(p_mat @ np.sign(vec(m_true)[supp])).max())}


def certificate(m_true: np.ndarray, c: np.ndarray) -> float:
    """``t*`` at ``Sigma* = Sigma(M*, C)``, a linear program in ``(h, t)`` with ``t <= 1`` (HiGHS)."""
    a = design_matrix(solve_lyapunov(m_true, c))
    supp = vec(m_true) != 0
    at_s, at_c = a.T[supp], a.T[~supp]
    one = np.ones((len(at_c), 1))
    cost = np.zeros(a.shape[0] + 1)
    cost[-1] = -1.0                                        # maximise t
    res = linprog(cost, A_ub=np.vstack([np.hstack([at_c, one]), np.hstack([-at_c, one])]), b_ub=np.ones(2 * len(at_c)),
                  A_eq=np.hstack([at_s, np.zeros((len(at_s), 1))]), b_eq=np.sign(vec(m_true)[supp]),
                  bounds=[(None, None)] * a.shape[0] + [(None, 1.0)], method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return float(res.x[-1])


def local_minimiser_exists(sigma: np.ndarray, c: np.ndarray, m_true: np.ndarray, lambdas, penalty: str = "MCP",
                           gamma: float | None = None) -> bool:
    """Does the MCP / SCAD objective (textbook convention) on ``(Sigma, C)`` have a strict local minimiser with the
    support and signs of ``M*`` at some lambda in ``lambdas``?  No solver.  Lemma N.0 for ``J = S``:

        (a) stationarity on S          [Gamma m - g]_k + p'_lam(|m_k|) s_k = 0,   k in S
        (b) strict dual feasibility    |[Gamma m - g]_j| < lam,                   j not in S
        (c) curvature                  Gamma_SS - diag(mu(|m_k|)) positive definite

    ``mu`` is the penalty's concavity: 1/gamma on the concave part of MCP, 1/(gamma - 1) on that of SCAD, 0 elsewhere.
    For a fixed regime pattern (in which part each entry of S lies) ``p'_lam`` is affine, so (a) is the linear system
    ``H v = g_S + lam * slope`` with ``H`` the matrix of (c), and its solution is affine in lambda.  A pattern passes
    at lambda if ``H`` is positive definite (c), its solution has the signs ``s`` and lies in the assumed parts (then
    it solves (a)), and (b) holds.  Every correct strict local minimiser has a pattern, so none is missed."""
    penalty = canonical(penalty)
    g_ = resolve_gamma(penalty, gamma)

    # The loss in vec coordinates: 0.5 m' Gamma m - g' m + const.  S = supp(vec M*), s = the signs of M* on S.
    a = design_matrix(sigma)
    gam, g = a.T @ a, -a.T @ vec(c)
    supp = vec(m_true) != 0
    s = np.sign(vec(m_true)[supp])
    k = len(s)

    # All regime patterns, one row each, one column per entry of S: which part of the penalty the entry lies in.
    #   MCP:  0 = flat (|v| > gamma lam),  1 = concave (|v| < gamma lam)
    #   SCAD: 0 = l1 (|v| < lam),  1 = concave (lam < |v| < gamma lam),  2 = flat (|v| > gamma lam)
    pats = np.array(list(itertools.product((0, 1) if penalty == "MCP" else (0, 1, 2), repeat=k)))
    conc = pats == 1                                       # the entries on the concave part

    # (c) curvature: H = Gamma_SS - diag(mu), mu = the concavity on the concave part and 0 elsewhere.  It depends on
    # the pattern only, not on lambda, so it is checked once per pattern.  A pattern that fails gets the identity in
    # place of H, only to keep the solves below well defined; pd excludes it from every lambda.
    curv = 1.0 / g_ if penalty == "MCP" else 1.0 / (g_ - 1.0)
    hess = gam[np.ix_(supp, supp)][None] - conc[:, :, None] * np.eye(k)[None] * curv
    pd = np.linalg.eigvalsh(hess)[:, 0] > 1e-10
    hess = np.where(pd[:, None, None], hess, np.eye(k)[None])

    # (a) stationarity for a fixed pattern.  On each part p'_lam(|v|) s is affine in v and lambda, given sign(v) = s:
    #   MCP concave  lam s - v / gamma                  ->  slope -s,                 curvature term in H
    #   SCAD l1      lam s                              ->  slope -s
    #   SCAD concave (gamma lam s - v) / (gamma - 1)    ->  slope -gamma s/(gamma-1), curvature term in H
    #   flat         0                                  ->  slope 0
    # so (a) reads H v = g_S + lam * slope, and its solution is v(lam) = v0 + lam v1, for every pattern at once.
    slope = -s[None] * conc if penalty == "MCP" else -s[None] * (pats == 0) - g_ / (g_ - 1.0) * s[None] * conc
    v0 = np.linalg.solve(hess, np.broadcast_to(g[supp], (len(pats), k))[..., None])[..., 0]
    v1 = np.linalg.solve(hess, slope[..., None])[..., 0]

    # (b) needs the gradient off S at (v(lam), 0): Gamma_{S^c S} v(lam) - g_{S^c} = d0 + lam d1, affine as well.
    g_ns = gam[np.ix_(~supp, supp)]
    d0, d1 = v0 @ g_ns.T - g[~supp][None], v1 @ g_ns.T

    for lam in lambdas:
        v = v0 + lam * v1
        av = np.abs(v)
        # v solves (a) only if it lies in the parts its pattern assumed (else the slope used was not p'_lam(|v|))
        if penalty == "MCP":
            regime = np.where(conc, av < g_ * lam, av > g_ * lam)
        else:
            regime = np.where(pats == 0, av < lam, np.where(conc, (av > lam) & (av < g_ * lam), av > g_ * lam))
        ok = (pd                                                                         # (c)
              & regime.all(axis=1) & np.all(np.sign(v) == s[None], axis=1)               # (a): v fits its pattern
              & (np.abs(d0 + lam * d1).max(axis=1, initial=0.0) < lam))                  # (b)
        if ok.any():                       # one pattern suffices: a correct strict local minimiser at this lambda
            return True
    return False
