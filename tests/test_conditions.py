"""gclm.conditions and gclm.data.examples.small_dag: the constants of the pilot note of 28 November 2026, and the same
answers as the code they were ported from (the pilot's finite_sample_pilot.py; skipped where that folder is absent)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from gclm.conditions import certificate, irrepresentability, local_minimiser_exists
from gclm.data.examples import SMALL_DAGS, small_dag
from gclm.lyapunov import solve_lyapunov

PILOT = Path(__file__).resolve().parents[1] / "next_steps" / "Dec2026" / "gclm_theory_pilot_011226"
needs_pilot = pytest.mark.skipif(not (PILOT / "finite_sample_pilot.py").exists(), reason="pilot folder absent")
#: the pilot's six graphs (finite_sample_pilot.GRAPHS, in its order)
CASES = (("chain3", 0.3), ("chain3_rev", 0.5), ("chain3", 1.0), ("collider", 1.5), ("diamond", 0.5), ("diamond_neg", 0.5))


@pytest.fixture(scope="module")
def fsp():
    sys.path.insert(0, str(PILOT))
    import finite_sample_pilot
    return finite_sample_pilot


def test_small_dag_entries():
    assert np.array_equal(small_dag("chain3", 0.5), [[-1, 0, 0], [0.5, -2, 0], [0, 0.5, -3]])
    assert small_dag("diamond_neg", 0.5)[1, 0] == -0.5
    with pytest.raises(ValueError):
        small_dag("nope", 1.0)


@pytest.mark.parametrize("graph, eps, rho, rho_weak, t_star", [
    ("chain3", 0.3, 0.75, 0.63, 0.37), ("chain3", 1.0, 1.45, 1.25, 0.37), ("collider", 1.5, 2.83, 1.83, 0.17),
    ("diamond", 0.5, 1.52, 1.47, 0.40), ("diamond_neg", 0.5, 1.40, 0.68, 0.36), ("chain3_rev", 0.5, None, 2.04, -0.94)])
def test_constants_of_the_pilot_note(graph, eps, rho, rho_weak, t_star):
    m, c = small_dag(graph, eps), 2.0 * np.eye(len(SMALL_DAGS[graph][0]))
    irr = irrepresentability(m, c)
    if rho is not None:
        assert irr["rho"] == pytest.approx(rho, abs=0.005)
    assert irr["rho_weak"] == pytest.approx(rho_weak, abs=0.005)
    assert certificate(m, c) == pytest.approx(t_star, abs=0.005)


def test_local_minimiser_at_the_population():
    """Corollary N.3: for the wrong-ordered chain (t* < 0) a correct MCP / SCAD minimiser exists; none at lambda far
    above the entries of M* (every entry would sit in the l1 part with the wrong stationarity)."""
    m, c = small_dag("chain3_rev", 0.5), 2.0 * np.eye(3)
    sigma = solve_lyapunov(m, c)
    lams = np.geomspace(10.0, 1e-4, 200)
    assert local_minimiser_exists(sigma, c, m, lams, "MCP") and local_minimiser_exists(sigma, c, m, lams, "SCAD")
    assert not local_minimiser_exists(sigma, c, m, [1e3], "MCP")


@needs_pilot
def test_same_graphs_and_constants_as_the_pilot(fsp):
    info = json.load(open(PILOT / "expected" / "finite_sample_pilot_results.json"))
    tstar = json.load(open(PILOT / "expected" / "finite_sample_pilot_l1_start.json"))
    for (graph, eps), (name, *spec) in zip(CASES, fsp.GRAPHS):
        m, c = small_dag(graph, eps), 2.0 * np.eye(len(spec[0]))
        assert np.array_equal(m, fsp.model(*spec))
        irr = irrepresentability(m, c)
        assert irr["rho"] == pytest.approx(info[name]["info"]["rho"], rel=1e-8)
        assert irr["rho_weak"] == pytest.approx(info[name]["info"]["rho_weak"], rel=1e-8)
        assert certificate(m, c) == pytest.approx(tstar[name]["info"]["t_star"], abs=1e-7)


@needs_pilot
@pytest.mark.parametrize("gi", range(6))
def test_local_minimiser_as_the_pilot_on_its_samples(fsp, gi):
    """The pilot's exists_concave, on its own samples and lambda grid: the same answer in every sample."""
    m = fsp.model(*fsp.GRAPHS[gi][1:])
    c = 2.0 * np.eye(m.shape[0])
    mv = m.flatten(order="F")
    supp = mv != 0
    for n, _, gg_all, g_all, lams, sigmas in fsp.samples(gi, 6, 99, sigma=True):
        if n > 1000:
            break
        for pen, levels in (("mcp", 2), ("scad", 3)):
            pats = np.array(np.meshgrid(*[range(levels)] * int(supp.sum()), indexing="ij")).reshape(int(supp.sum()), -1).T
            for gg, g, sigma in zip(gg_all, g_all, sigmas):
                ref = fsp.exists_concave(gg, g, supp, np.sign(mv[supp]), lams, pen, pats)
                assert local_minimiser_exists(sigma, c, m, lams, pen) == ref
