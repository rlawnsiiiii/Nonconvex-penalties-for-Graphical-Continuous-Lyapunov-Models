#!/usr/bin/env python3
"""Small graphs at finite n: do the lasso, the adaptive lasso, MCP and SCAD recover the signs of M*?

The finite-sample pilot of next_steps/Dec2026/gclm_theory_pilot_011226 with the thesis pipeline.  Per case
(graph:eps of gclm.data.examples.SMALL_DAGS, true C = 2I), sample size n and sample r (seed [20261202,
crc32(case), n, r]; n = inf is one sample with Sigma_hat = Sigma*), every entry of M penalised:

    lasso                lasso_path, n_lambda values down to ratio * lam_max; its dense end is the pilot
    adaptive             adaptive_lasso_path(pilot=pilot)
    MCP_down, SCAD_down  lasso_path(penalty=...): sparse -> dense
    MCP_up, SCAD_up      lasso_path(penalty=..., direction="up", start=pilot): dense -> sparse
    MCP_exists, ...      gclm.conditions.local_minimiser_exists on the lasso's grid (no solver)
    starts_*             with --starts k: MCP dense -> sparse paths from k random exact fits (random_starts)

A path recovers M* if sign(M_hat) = sign(M*) in every entry at some lambda where the solver converged (best lambda
per sample).  ``--scale cov``: Sigma_hat and C = 2I (the pilot's setting); ``corr``: the data standardised with the
sample sd and the rescaled C = 2 D_hat^-2 (the campaign's).

On the cov scale gclm cannot compute MCP / SCAD paths for a sample with a small variance: lambda_max with the
diagonal penalised takes coordinate steps 1 / H_ii, which must stay below gamma (MCP) or gamma - 1 (SCAD); on the
corr scale H >= 2I.  Such paths are left empty and counted in MCP_skipped / SCAD_skipped.

    python simulations/run_small_graphs.py                                   # the pilot's six cases, 200 samples
    python simulations/run_small_graphs.py --cases fork:1 chain4:0.5 --ns 1000 inf --reps 50 --scale corr
    python simulations/run_small_graphs.py --summarise-only
    python simulations/run_small_graphs.py --cases chain3_rev:0.5 --ns 100 300 1000 3000 10000 100000 1000000 \
        --starts 50 --out runs/small_graphs_starts                           # the pilot's random starts

Writes to runs/small_graphs/<scale>/: samples.csv (one row per sample), summary.csv and tables.md (shares in percent
per case and n), figure_recovery.png (the pilot's Figure 3) and, with --starts, figure_random_starts.png (its Figure 4).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")                     # one BLAS thread per worker: the problems are tiny

import argparse
import csv
import itertools
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gclm.conditions import certificate, irrepresentability, local_minimiser_exists  # noqa: E402
from gclm.data.examples import small_dag  # noqa: E402
from gclm.data.simulate import estimation_volatility, sample_covariance, sample_data, standardized_drift  # noqa: E402
from gclm.lyapunov import design_column_sq_norms, solve_lyapunov  # noqa: E402
from gclm.objective.covariance import dense_fit  # noqa: E402
from gclm.objective.direct import direct_loss, objective  # noqa: E402
from gclm.objective.exact_fits import skew_from_coordinates  # noqa: E402
from gclm.objective.penalties import DEFAULT_GAMMA, penalty_weights  # noqa: E402
from gclm.solvers.path import adaptive_lasso_path, lasso_path  # noqa: E402
from gclm.solvers.search import DirectRefit  # noqa: E402

#: the pilot's six graphs, in its order
PILOT_CASES = ("chain3:0.3", "chain3_rev:0.5", "chain3:1", "collider:1.5", "diamond:0.5", "diamond_neg:0.5")
NS = ("100", "300", "1000", "3000", "10000", "100000")
SEED = 20261202
PATHS = ("lasso", "adaptive", "MCP_down", "MCP_up", "SCAD_down", "SCAD_up")
SHARES = PATHS + ("MCP_exists", "SCAD_exists", "pilot_keeps_S")
INFO = ("case", "samples", "rho", "rho_weak", "t_star", "pilot_bound")    # summary columns that are not per-n results


def truth(case: str, scale: str) -> tuple[np.ndarray, np.ndarray]:
    """``(M, C)`` of the case on the estimator's scale: ``(M*, 2I)``, or on ``corr`` ``(D^-1 M* D, 2 D^-2)``."""
    graph, eps = case.split(":")
    m = small_dag(graph, float(eps))
    c = 2.0 * np.eye(m.shape[0])
    if scale == "cov":
        return m, c
    sd = np.sqrt(np.diag(solve_lyapunov(m, c)))
    return standardized_drift(m, sd), estimation_volatility(sd, "variance")


def data(case: str, n: str, rep: int, scale: str) -> tuple[np.ndarray, np.ndarray]:
    """``(Sigma_hat, C)`` the estimator is given."""
    m, c = truth(case, "cov")
    sigma = solve_lyapunov(m, c)
    if n != "inf":
        rng = np.random.default_rng([SEED, zlib.crc32(case.encode()), int(n), rep])
        sigma = sample_covariance(sample_data(int(n), sigma, rng))
    if scale == "cov":
        return sigma, c
    sd = np.sqrt(np.diag(sigma))
    return sigma / np.outer(sd, sd), estimation_volatility(sd, "variance")


def recovered(path, m_true: np.ndarray) -> bool:
    return any(ok and np.array_equal(np.sign(m), np.sign(m_true)) for m, ok in zip(path.estimates, path.converged))


def orientations(m_true: np.ndarray) -> list[np.ndarray]:
    """The supports of every orientation of the skeleton of ``M*`` (each edge either way, diagonal kept); ``M*``'s first."""
    edges = np.argwhere((m_true != 0) & ~np.eye(len(m_true), dtype=bool))
    out = []
    for flips in itertools.product((False, True), repeat=len(edges)):
        s = np.eye(len(m_true), dtype=bool)
        for (i, j), flip in zip(edges, flips):
            s[(j, i) if flip else (i, j)] = True
        out.append(s)
    return out


def random_starts(m_true, sigma, c, lambdas, k: int, rng, mcp_ok: bool = True, sd: float = 0.2) -> dict:
    """The pilot's random starts (its Figure 4): MCP dense -> sparse paths on one grid from ``k`` random exact fits
    ``M0 + W Sigma_hat^-1`` (``M0 = -C Sigma_hat^-1 / 2``, ``W`` skew with entries ``N(0, sd^2)``).

    starts_single              share of the starts whose path recovers M*
    starts_any_of_<j>          one of the first j starts recovers M*            (j = 20 and k)
    starts_lowest_of_<j>       at some lambda the one of the first j starts with the lowest objective is M*
    starts_fit_true_orientation  the least-squares fit of M*'s orientation beats every other orientation of its skeleton

    Without ``mcp_ok`` (gclm cannot compute the MCP path of this sample) only the last is computed."""
    js = sorted({min(20, k), k})
    refit = DirectRefit(sigma, c)
    losses = [direct_loss(refit.fit(s), sigma, c) for s in orientations(m_true)]
    row = {"starts_single": None, **{f"starts_{x}_of_{j}": None for j in js for x in ("any", "lowest")},
           "starts_fit_true_orientation": bool(np.argmin(losses) == 0)}
    if not mcp_ok:
        return row
    p, w = len(sigma), penalty_weights(len(sigma), penalize_diagonal=True)
    hit, obj = [], []                                     # (start, lambda): M* recovered (converged), objective
    for _ in range(k):
        m0 = dense_fit(sigma, c) + skew_from_coordinates(sd * rng.standard_normal(p * (p - 1) // 2), p) @ np.linalg.inv(sigma)
        path = lasso_path(sigma, c, lambdas, penalize_diagonal=True, penalty="MCP", direction="up", start=m0)
        hit.append([ok and np.array_equal(np.sign(m), np.sign(m_true)) for m, ok in zip(path.estimates, path.converged)])
        obj.append([objective(m, sigma, c, lam, w, "MCP") for m, lam in zip(path.estimates, path.lambdas)])
    hit, obj = np.array(hit), np.array(obj)
    row["starts_single"] = float(hit.any(axis=1).mean())
    for j in js:
        row[f"starts_any_of_{j}"] = bool(hit[:j].any())
        row[f"starts_lowest_of_{j}"] = bool(hit[obj[:j].argmin(axis=0), np.arange(hit.shape[1])].any())
    return row


def one_sample(m_true: np.ndarray, sigma: np.ndarray, c: np.ndarray, n_lambda: int = 100, ratio: float = 1e-4,
               starts: int = 0, rng=None) -> dict:
    """Every method on one ``(Sigma_hat, C)`` (module docstring); with ``starts`` also :func:`random_starts`."""
    kw = dict(n_lambda=n_lambda, ratio=ratio, penalize_diagonal=True)
    paths = {"lasso": lasso_path(sigma, c, **kw)}
    pilot = paths["lasso"].estimates[int(np.argmin(paths["lasso"].lambdas))]
    paths["adaptive"] = adaptive_lasso_path(sigma, c, pilot=pilot, **kw)
    row = {"pilot_keeps_S": bool(np.all(pilot[m_true != 0] != 0)), "pilot_sup_err": float(np.abs(pilot - m_true).max())}
    step = 1.0 / np.diag(design_column_sq_norms(sigma))   # the coordinate steps of the diagonal-only solve
    for pen, room in (("MCP", DEFAULT_GAMMA["MCP"]), ("SCAD", DEFAULT_GAMMA["SCAD"] - 1.0)):
        row[f"{pen}_exists"] = local_minimiser_exists(sigma, c, m_true, paths["lasso"].lambdas, pen)
        if np.all(step < room):
            paths[f"{pen}_down"] = lasso_path(sigma, c, penalty=pen, **kw)
            paths[f"{pen}_up"] = lasso_path(sigma, c, penalty=pen, direction="up", start=pilot, **kw)
        else:
            row.update({f"{pen}_{d}{x}": None for d in ("down", "up") for x in ("", "_not_converged")})
    for key, path in paths.items():
        row[key] = recovered(path, m_true)
        row[f"{key}_not_converged"] = int((~path.converged).sum())
    if starts:
        row.update(random_starts(m_true, sigma, c, paths["lasso"].lambdas, starts, rng, mcp_ok="MCP_down" in paths))
    return row


def run_task(task) -> dict:
    case, n, rep, scale, n_lambda, ratio, starts = task
    t0 = time.perf_counter()
    rng = np.random.default_rng([SEED + 1, zlib.crc32(case.encode()), zlib.crc32(n.encode()), rep])   # the starts
    row = one_sample(truth(case, scale)[0], *data(case, n, rep, scale), n_lambda=n_lambda, ratio=ratio, starts=starts,
                     rng=rng)
    return {"case": case, "n": n, "rep": rep, **row, "seconds": round(time.perf_counter() - t0, 3)}


def summarise(rows: list[dict], scale: str) -> list[dict]:
    """Per (case, n): the population constants, and shares in percent of the samples where the method was computed."""
    out, keys = [], SHARES + tuple(k for k in rows[0] if k.startswith("starts_"))
    for case in dict.fromkeys(r["case"] for r in rows):
        m, c = truth(case, scale)
        irr = irrepresentability(m, c)
        info = {"rho": irr["rho"], "rho_weak": irr["rho_weak"], "t_star": certificate(m, c),
                "pilot_bound": np.abs(m[m != 0]).min() / (1.0 + irr["rho"])}
        for n in sorted({r["n"] for r in rows if r["case"] == case}, key=float):
            sel = [r for r in rows if r["case"] == case and r["n"] == n]
            row = {"case": case, "n": n, "samples": len(sel), **{k: round(float(v), 3) for k, v in info.items()}}
            for key in keys:
                vals = [r[key] for r in sel if r[key] is not None]
                row[key] = round(100.0 * np.mean(vals), 1) if vals else None
            row.update({f"{pen}_skipped": sum(r[f"{pen}_down"] is None for r in sel) for pen in ("MCP", "SCAD")})
            row["pilot_within_bound"] = round(100.0 * np.mean([r["pilot_sup_err"] < info["pilot_bound"] for r in sel]), 1)
            row["max_not_converged"] = max(r[f"{k}_not_converged"] or 0 for r in sel for k in PATHS)
            out.append(row)
    return out


def write_tables(summary: list[dict], path: Path) -> str:
    """The summary as one Markdown table per case, methods down and n across (the pilot's layout); returns the text."""
    lines = []
    for case in dict.fromkeys(r["case"] for r in summary):
        sel = [r for r in summary if r["case"] == case]
        lines += [f"**{case}**  rho = {sel[0]['rho']}, rho_weak = {sel[0]['rho_weak']}, t* = {sel[0]['t_star']}", "",
                  "| n | " + " | ".join(r["n"] for r in sel) + " |", "|---" * (len(sel) + 1) + "|"]
        lines += [f"| `{k}` | " + " | ".join("-" if r[k] is None else str(r[k]) for r in sel) + " |"
                  for k in sel[0] if k not in INFO + ("n",)] + [""]
    path.write_text("\n".join(lines))
    return "\n".join(lines)


def plot(summary: list[dict], out: Path) -> None:
    """The pilot's Figure 3 (recovery against n, one panel per case) and, with random starts, its Figure 4."""
    import matplotlib.pyplot as plt
    from plot_figures import AQUA, BLUE, INK, INK_2, ORANGE, style_axes
    figures = {"figure_recovery": {"lasso": (BLUE, "o", "-", "lasso"),
                                   "MCP_exists": (AQUA, "^", "-", "MCP: a correct local minimiser exists"),
                                   "MCP_down": (ORANGE, "s", "-", "MCP path sparse -> dense"),
                                   "MCP_up": (ORANGE, "D", "--", "MCP path dense -> sparse, from the pilot")}}
    j = min((int(k.rsplit("_", 1)[1]) for k in summary[0] if k.startswith("starts_any_of_")), default=None)
    if j:
        figures["figure_random_starts"] = {f"starts_any_of_{j}": (AQUA, "^", "-", f"one of {j} starts reaches M*"),
                                           "starts_single": (AQUA, "^", "--", "share of single starts that reach it"),
                                           f"starts_lowest_of_{j}": (ORANGE, "s", "-", "the start with the lowest objective is M*")}
    cases = list(dict.fromkeys(r["case"] for r in summary))
    ncol = min(3, len(cases))
    for name, series in figures.items():
        fig, axes = plt.subplots(-(-len(cases) // ncol), ncol, figsize=(max(7.0, 4.2 * ncol), 3.3 * -(-len(cases) // ncol)),
                                 squeeze=False, sharey=True, facecolor="white")
        for ax, case in zip(axes.ravel(), cases):
            sel = [r for r in summary if r["case"] == case]
            style_axes(ax)
            for key, (colour, marker, ls, label) in series.items():
                ax.plot(range(len(sel)), [np.nan if r[key] is None else r[key] for r in sel], color=colour, marker=marker,
                        linestyle=ls, markerfacecolor="white" if ls == "--" else colour, label=label, zorder=3)
            ax.set_xticks(range(len(sel)), ["$\\infty$" if r["n"] == "inf" else f"$10^{{{np.log10(float(r['n'])):g}}}$"
                                            if float(r["n"]) >= 1e4 else r["n"] for r in sel])
            ax.set_ylim(-3, 103)
            ax.set_title(f"{case}   $\\rho_w$ = {sel[0]['rho_weak']}, $t^*$ = {sel[0]['t_star']}", color=INK, fontsize=9,
                         loc="left")
        for ax in axes.ravel()[len(cases):]:
            ax.set_visible(False)
        for ax in axes[:, 0]:
            ax.set_ylabel("% of samples", color=INK_2)
        for ax in axes[-1]:
            ax.set_xlabel("sample size n", color=INK_2)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9,
                   labelcolor=INK_2)
        fig.tight_layout(rect=(0, 0.1 if len(cases) > 3 else 0.22, 1, 1))
        fig.savefig(out / f"{name}.png", dpi=200, facecolor="white")
        plt.close(fig)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_samples(path: Path) -> list[dict]:
    cast = lambda v: None if v == "" else v == "True" if v in ("True", "False") else float(v)  # noqa: E731
    with path.open() as f:
        return [{k: v if k in ("case", "n") else cast(v) for k, v in r.items()} for r in csv.DictReader(f)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cases", nargs="+", default=list(PILOT_CASES), help="graph:eps, graph from SMALL_DAGS")
    ap.add_argument("--ns", nargs="+", default=list(NS), help="sample sizes; inf for Sigma_hat = Sigma*")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--scale", choices=("cov", "corr"), default="cov")
    ap.add_argument("--n-lambda", type=int, default=100)
    ap.add_argument("--ratio", type=float, default=1e-4)
    ap.add_argument("--starts", type=int, default=0, help="random exact-fit starts per sample (MCP), 0 for none")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, default=Path("runs/small_graphs"))
    ap.add_argument("--summarise-only", action="store_true", help="read samples.csv instead of computing")
    args = ap.parse_args(argv)
    out = args.out / args.scale
    out.mkdir(parents=True, exist_ok=True)
    if args.summarise_only:
        rows = read_samples(out / "samples.csv")
    else:
        tasks = [(case, n, rep, args.scale, args.n_lambda, args.ratio, args.starts) for case in args.cases
                 for n in args.ns for rep in range(1 if n == "inf" else args.reps)]
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(run_task, tasks, chunksize=4))
        write_csv(out / "samples.csv", rows)
        print(f"{len(tasks)} samples in {time.perf_counter() - t0:.0f} s")
    summary = summarise(rows, args.scale)
    write_csv(out / "summary.csv", summary)
    print(write_tables(summary, out / "tables.md"))
    plot(summary, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
