"""Fixed models from the papers, used as milestone M0 and as regression tests.

Dettling et al. (2024), Example 2 / Appendix A / Figure 3:
``G1`` is the path 1->2->3->4->5 and ``G2`` the 5-cycle obtained by adding 5->1.
The published result is that the Direct Lyapunov Lasso recovers ``G1`` (whose
drift matrix satisfies the irrepresentability condition) but *not* ``G2``, even
in the population limit.

Also the small DAGs of the theory studies, :data:`SMALL_DAGS` and :func:`small_dag`
(simulations/run_small_graphs.py).
"""

from __future__ import annotations

import numpy as np

DIAGONAL = (-2.0, -3.0, -4.0, -5.0, -6.0)
SUBDIAGONAL = 0.65
M15_FIXED = 0.65


def example2_path() -> np.ndarray:
    """``M*_1``: diagonal (-2,...,-6), four sub-diagonal entries 0.65.

    Edge ``i -> j`` corresponds to ``M[j, i]``, so the sub-diagonal entries
    ``M[i+1, i]`` are the path 1->2->3->4->5.
    """
    m = np.diag(np.array(DIAGONAL))
    for i in range(4):
        m[i + 1, i] = SUBDIAGONAL
    return m


def example2_cycle(m15: float = M15_FIXED) -> np.ndarray:
    """``M*_2``: the path plus the edge 5 -> 1, i.e. entry ``M[0, 4]``."""
    m = example2_path()
    m[0, 4] = m15
    return m


#: Small DAGs of the theory studies (next_steps/Oct2026/291026, next_steps/Dec2026/gclm_theory_pilot_011226):
#: name -> (d, edges t -> h with nodes counted from 1, edge signs).  d_i = 1 + the longest directed path into i, so
#: d_t < d_h on every edge, except ``chain3_close`` (close rates) and ``chain3_rev`` (the wrong-ordered chain).
SMALL_DAGS = {
    "chain3": ((1, 2, 3), ((1, 2), (2, 3)), (1, 1)),
    "chain3_rev": ((3, 2, 1), ((1, 2), (2, 3)), (1, 1)),
    "chain3_close": ((1, 1.2, 1.44), ((1, 2), (2, 3)), (1, 1)),
    "chain4": ((1, 2, 3, 4), ((1, 2), (2, 3), (3, 4)), (1, 1, 1)),
    "chain5": ((1, 2, 3, 4, 5), ((1, 2), (2, 3), (3, 4), (4, 5)), (1, 1, 1, 1)),
    "collider": ((1, 1, 2), ((1, 3), (2, 3)), (1, 1)),
    "fork": ((1, 2, 2), ((1, 2), (1, 3)), (1, 1)),
    "triangle": ((1, 2, 3), ((1, 2), (2, 3), (1, 3)), (1, 1, 1)),
    "diamond": ((1, 2, 2, 3), ((1, 2), (1, 3), (2, 4), (3, 4)), (1, 1, 1, 1)),
    "diamond_neg": ((1, 2, 2, 3), ((1, 2), (1, 3), (2, 4), (3, 4)), (-1, 1, 1, 1)),
    "par3": ((1, 2, 2, 2, 3), ((1, 2), (1, 3), (1, 4), (2, 5), (3, 5), (4, 5)), (1, 1, 1, 1, 1, 1)),
    "par3_neg": ((1, 2, 2, 2, 3), ((1, 2), (1, 3), (1, 4), (2, 5), (3, 5), (4, 5)), (-1, 1, 1, 1, 1, 1)),
}


def small_dag(name: str, eps: float) -> np.ndarray:
    """``M* = -diag(d) + eps B`` of graph ``name`` in :data:`SMALL_DAGS`: ``M[h, t] = s_e eps`` for each edge
    ``e = t -> h``, one weight ``eps`` on every edge."""
    if name not in SMALL_DAGS:
        raise ValueError(f"unknown graph {name!r}; expected one of {sorted(SMALL_DAGS)}")
    d, edges, signs = SMALL_DAGS[name]
    m = -np.diag(np.asarray(d, dtype=float))
    for (t, h), s in zip(edges, signs):
        m[h - 1, t - 1] = s * eps
    return m
