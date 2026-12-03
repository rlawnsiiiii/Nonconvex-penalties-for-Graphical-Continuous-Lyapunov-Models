# S5: small graphs at finite n, run with the thesis pipeline

*Port of the finite-sample pilot of 1 December 2026 (`../next_steps/Dec2026/gclm_theory_pilot_011226`). Written 2 December 2026.*

**Status (3 December):** implemented, tested (24 tests), validated. Figures 3 and 4 are in `../runs/small_graphs/cov` and `../runs/small_graphs_starts/cov`. On new samples, 96 % of the 324 Figure 3 cells lie within two standard errors of the pilot.

## What was added

```
src/gclm/data/examples.py   SMALL_DAGS (the 11 graphs of part 1 + chain3_rev), small_dag(name, eps)
src/gclm/conditions.py      irrepresentability (rho, rho_weak), certificate (t*), local_minimiser_exists (Lemma N.0)
simulations/run_small_graphs.py   driver: lasso, adaptive, MCP/SCAD down + up, *_exists, pilot_keeps_S,
                                  random_starts (--starts k); writes tables.md, figure_recovery.png (pilot's
                                  Figure 3), figure_random_starts.png (its Figure 4)
tests/test_conditions.py, tests/test_run_small_graphs.py
```

Everything else is existing gclm code: `lasso_path`, `adaptive_lasso_path`, `sample_data`, `sample_covariance`, `exact_fits`, `DirectRefit`. The pilot is the lasso's dense end at $\lambda_{\min} = 10^{-4} \lambda_{\max}$. A path recovers $M^\ast$ if every sign is correct at some $\lambda$ where the solver converged.

```
python simulations/run_small_graphs.py                    # pilot's six cases, n = 1e2..1e5, 200 samples, cov
python simulations/run_small_graphs.py --scale corr       # standardised data, C = 2 D^-2
python simulations/run_small_graphs.py --summarise-only                    # tables and figures again
python simulations/run_small_graphs.py --cases chain3_rev:0.5 --ns 100 300 1000 3000 10000 100000 1000000 \
    --starts 50 --out runs/small_graphs_starts                              # Figure 4
```

## Validation against the pilot

`../next_steps/Dec2026/021226/validate_against_pilot.py` uses the pilot's own Wishart draws (reproduced bit for bit): 6 graphs × 6 n × 200 samples. A cell is (graph, n, method). The table counts the 284 cells where every sample was computed.

| method | cells | identical | max abs diff (pp) | below pilot | above pilot |
|---|---|---|---|---|---|
| `lasso` | 36 | 19 | 5.5 | 17 | 0 |
| `adaptive` | 36 | 28 | 1.0 | 7 | 1 |
| `MCP_exists` | 36 | 25 | 4.0 | 11 | 0 |
| `SCAD_exists` | 36 | 20 | 3.0 | 16 | 0 |
| `pilot_keeps_S` | 36 | 36 | 0 | 0 | 0 |
| `MCP_down` | 28 | 21 | 3.5 | 1 | 6 |
| `MCP_up` | 28 | 20 | 3.5 | 0 | 8 |
| `SCAD_down` | 24 | 15 | 5.0 | 2 | 7 |
| `SCAD_up` | 24 | 18 | 2.5 | 0 | 6 |

202 of 284 cells are identical. The differences have two causes:

1. **The grid.** The lasso and the `*_exists` checks are never above the pilot. gclm's 100 values miss narrow sign-correct windows that the pilot's 400-value grid catches. On the pilot's own grid, `local_minimiser_exists` gives the same answer as the pilot's `exists_concave` in every tested sample: 6 per graph and n, for n up to 1000 (`test_local_minimiser_as_the_pilot_on_its_samples`). `--n-lambda 400` should narrow the gap (not run).
2. **Solver and start.** The MCP / SCAD paths are mostly above the pilot. gclm's FISTA path and the lasso-end start reach the correct branch slightly more often than the pilot's proximal gradient and its minimum-l1 start.

The largest gap is the lasso on the collider at n = 300: 33.5 vs 39.0, which is 11 of 200 samples.

**Random starts.** On the same samples, starts and grid (3-2-1 chain, 20 samples × 20 starts, n = 1000 and $10^4$), `random_starts` reproduces the pilot's `multi_start` exactly.

## Limitation: MCP / SCAD paths on the raw scale

With the diagonal penalised, `lambda_max` runs a diagonal-only solve with steps $1/H_{ii}$. These steps must stay below $\gamma$ for MCP and below $\gamma - 1$ for SCAD. Small-variance samples break this; their paths are left empty and counted in `MCP_skipped` / `SCAD_skipped`. On the corr scale $H \succeq 2I$, so nothing is skipped.

Skipped samples out of 200 (40 cells):

| graph | MCP 100 | MCP 300 | MCP 1000 | SCAD 100 | SCAD 300 | SCAD 1000 |
|---|---|---|---|---|---|---|
| `chain3:0.3` | 27 | 10 | 0 | 44 | 28 | 2 |
| `chain3_rev:0.5` | 34 | 5 | 0 | 55 | 17 | 1 |
| `chain3:1` | 1 | 0 | 0 | 5 | 0 | 0 |
| `collider:1.5` | 0 | 0 | 0 | 0 | 0 | 0 |
| `diamond:0.5` | 11 | 0 | 0 | 18 | 2 | 0 |
| `diamond_neg:0.5` | 14 | 1 | 0 | 22 | 6 | 1 |

From n = 3000 on, nothing is skipped. Affected shares stay within 3 points of the pilot's.

## Open

- **Scale.** The default is `cov`, which is the pilot's setting. The campaign standard is `corr` (`--scale corr`).
- **`lambda_max` on the raw scale.** Fixing it, for example with a smaller step in the diagonal solve, is a library change and Joon's call.
