"""simulations/run_small_graphs.py: the data, the methods at n = inf, the samples gclm cannot compute, the summary."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulations"))

import run_small_graphs as rsg  # noqa: E402
from gclm.lyapunov import lyapunov_residual, solve_lyapunov  # noqa: E402


def test_data_is_reproducible_and_inf_is_the_population():
    s1, c1 = rsg.data("collider:1.5", "1000", 3, "cov")
    s2, _ = rsg.data("collider:1.5", "1000", 3, "cov")
    assert np.array_equal(s1, s2) and not np.array_equal(s1, rsg.data("collider:1.5", "1000", 4, "cov")[0])
    m, c = rsg.truth("collider:1.5", "cov")
    assert np.array_equal(rsg.data("collider:1.5", "inf", 0, "cov")[0], solve_lyapunov(m, c))


def test_corr_scale_standardises_with_the_rescaled_c():
    r, c = rsg.data("diamond:0.5", "inf", 0, "corr")
    m, c_model = rsg.truth("diamond:0.5", "corr")
    assert np.allclose(np.diag(r), 1.0) and np.allclose(c, c_model)
    assert np.abs(lyapunov_residual(m, r, c)).max() < 1e-12      # the standardised truth fits exactly
    assert np.array_equal(np.sign(m), np.sign(rsg.truth("diamond:0.5", "cov")[0]))


@pytest.mark.parametrize("case, expected", [
    ("chain3:0.3", dict(lasso=True, adaptive=True, MCP_down=True, MCP_up=True, MCP_exists=True)),
    ("collider:1.5", dict(lasso=False, adaptive=True, MCP_down=False, MCP_up=True, MCP_exists=True)),
    ("chain3_rev:0.5", dict(lasso=False, adaptive=False, MCP_down=False, MCP_up=False, MCP_exists=True))])
def test_methods_at_the_population(case, expected):
    """The n = inf counterparts of the pilot note's table (section 0)."""
    m, _ = rsg.truth(case, "cov")
    row = rsg.one_sample(m, *rsg.data(case, "inf", 0, "cov"))
    assert {k: row[k] for k in expected} == expected


def test_paths_gclm_cannot_compute_are_left_empty_and_summarised():
    """Sigma and C scaled by 0.3 is the same model with small variances: the diagonal-only solve of lambda_max would
    take coordinate steps beyond gamma, so the MCP / SCAD paths are skipped; the rest is computed."""
    m, c = rsg.truth("chain3:0.3", "cov")
    row = rsg.one_sample(m, 0.3 * solve_lyapunov(m, c), 0.3 * c)
    assert row["MCP_down"] is None and row["SCAD_up"] is None and row["lasso"] and row["MCP_exists"]
    full = rsg.one_sample(m, *rsg.data("chain3:0.3", "inf", 0, "cov"))
    rows = [{"case": "chain3:0.3", "n": "inf", "rep": 0, **row}, {"case": "chain3:0.3", "n": "inf", "rep": 1, **full}]
    (s,) = rsg.summarise(rows, "cov")
    assert s["MCP_skipped"] == 1 and s["MCP_down"] == 100.0 and s["lasso"] == 100.0 and s["samples"] == 2


def test_random_starts_at_the_population():
    """chain3:0.3 at n = inf: the true orientation fits best; with gclm unable to compute MCP only that is reported."""
    m, _ = rsg.truth("chain3:0.3", "cov")
    sigma, c = rsg.data("chain3:0.3", "inf", 0, "cov")
    lams = rsg.lasso_path(sigma, c, n_lambda=20, ratio=1e-3, penalize_diagonal=True).lambdas
    row = rsg.random_starts(m, sigma, c, lams, 3, np.random.default_rng(0))
    assert set(row) == {"starts_single", "starts_any_of_3", "starts_lowest_of_3", "starts_fit_true_orientation"}
    assert row["starts_fit_true_orientation"] and 0.0 <= row["starts_single"] <= 1.0
    assert row["starts_any_of_3"] == (row["starts_single"] > 0) and row["starts_any_of_3"] >= row["starts_lowest_of_3"]
    skipped = rsg.random_starts(m, sigma, c, lams, 3, np.random.default_rng(0), mcp_ok=False)
    assert skipped["starts_single"] is None and skipped["starts_fit_true_orientation"]
    assert len(rsg.orientations(m)) == 4 and np.array_equal(rsg.orientations(m)[0], (m != 0))


def test_main_writes_tables_and_figures(tmp_path):
    pytest.importorskip("matplotlib")
    rsg.main(["--cases", "chain3:0.3", "--ns", "inf", "--starts", "2", "--n-lambda", "20", "--workers", "1",
              "--out", str(tmp_path)])
    files = {f.name for f in (tmp_path / "cov").iterdir()}
    assert {"samples.csv", "summary.csv", "tables.md", "figure_recovery.png", "figure_random_starts.png"} <= files
    assert "| `starts_any_of_2` |" in (tmp_path / "cov" / "tables.md").read_text()


def test_samples_csv_round_trip(tmp_path):
    rows = [rsg.run_task(("chain3:0.3", "inf", 0, "cov", 20, 1e-3, 0))]
    rsg.write_csv(tmp_path / "samples.csv", rows)
    back = rsg.read_samples(tmp_path / "samples.csv")
    assert back[0]["case"] == "chain3:0.3" and back[0]["n"] == "inf"
    assert {k: back[0][k] for k in rsg.SHARES} == {k: rows[0][k] for k in rsg.SHARES}
