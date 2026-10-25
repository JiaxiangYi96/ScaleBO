"""Offline true mean-variance regret and Table 1 aggregation.

This module reads observations/recommendations, never fits a surrogate, and
never selects a recommendation using ground truth. Despite the historical
filename, it measures optimization quality, not classification accuracy.
"""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
import torch

from .common import ExperimentConfig, METHODS, configure_console, make_problem, write_json

LABELS = {"gp_ucb": "GP-UCB", "rahbo": "RAHBO", "red_bts_mean_var": "MV-BTS-RED",
          "vebnn": "VeBNN", "vegp": "VeGP"}


def mean_variance(mean, noise_variance, alpha=1.0):
    """MV = expected objective - alpha * observation-noise variance."""
    return mean - alpha * noise_variance


def true_properties(problem, X, alpha=1.0):
    objective = make_problem(problem)
    X = torch.as_tensor(np.asarray(X), dtype=torch.double).reshape(-1, objective.domain.shape[1])
    with torch.no_grad():
        mean = objective.true_function(X).squeeze(-1).numpy()
        variance = objective.noise_std(X).square().squeeze(-1).numpy()
    return {"f": mean, "rho2": variance, "mv": mean_variance(mean, variance, alpha)}


@lru_cache(maxsize=32)
def reference_optimum(problem, alpha=1.0):
    """Cross-check a continuous numerical MV reference with two fixed searches.

    This is a high-accuracy numerical reference, not a proof of global
    optimality. It is independent of BO seeds and is used only after runs.
    """
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative.")
    bounds = make_problem(problem).domain.double().T.tolist()

    def loss(x):
        return -float(true_properties(problem, [x], alpha)["mv"][0])

    fits = [differential_evolution(loss, bounds, seed=s, popsize=20,
                                  maxiter=1000, tol=1e-11, atol=1e-12, polish=True)
            for s in (919, 920)]
    values = [-float(fit.fun) for fit in fits]
    if not all(fit.success for fit in fits) or np.ptp(values) > 1e-7:
        raise RuntimeError("Independent MV reference searches did not agree or converge.")
    best = fits[int(np.argmax(values))]
    return {"mv_star": -float(best.fun), "x_star": best.x.tolist(),
            "search_values": values, "kind": "continuous numerical reference"}


def validate_run(run):
    """Check budget accounting and that every report was already observed."""
    if run.get("schema") != "scalebo.mv_run.v1":
        raise ValueError("Unsupported run schema.")
    method = run["method"]
    config = ExperimentConfig(**run["config"])
    config.validate(method)
    queries, reports = run["queries"], run["reports"]
    if not queries or not reports:
        raise ValueError("Missing queries or reports.")
    bounds = make_problem(config.problem).domain.double().numpy()
    counts, cumulative = [], 0
    for query in queries:
        n, y, x = query["repeats"], np.asarray(query["y"]), np.asarray(query["x"])
        if (not isinstance(n, int) or n < 1 or y.shape != (n,)
                or not np.isfinite(y).all() or x.shape != (bounds.shape[1],)
                or not np.isfinite(x).all() or not ((x >= bounds[0]) & (x <= bounds[1])).all()):
            raise ValueError("Invalid raw observation record.")
        cumulative += n
        counts.append(cumulative)
    if cumulative != run["evals_spent"] or cumulative != config.budget:
        raise ValueError("Run is incomplete or its raw evaluation budget is inconsistent.")
    expected = list(range(config.initial_evals, config.budget + 1, config.round_evals))
    if expected[-1] != config.budget:
        expected.append(config.budget)
    if [r["evals"] for r in reports] != expected:
        raise ValueError("Recommendation checkpoints do not match the round budget.")
    query_X = np.asarray([q["x"] for q in queries])
    for report in reports:
        available = query_X[np.asarray(counts) <= report["evals"]]
        x = np.asarray(report["x"])
        if x.shape != (bounds.shape[1],) or not np.isfinite(x).all():
            raise ValueError("Invalid recommendation.")
        if not np.any(np.all(np.isclose(available, x, atol=1e-10, rtol=0), axis=1)):
            raise ValueError("A recommendation was not observed before its checkpoint.")
        if not np.isfinite(report["estimated_score"]):
            raise ValueError("Non-finite estimated recommendation score.")
    return config


def evaluate_run(run):
    """Score each saved recommendation, including the final one (not an oracle best)."""
    config = validate_run(run)
    truth = true_properties(config.problem, [r["x"] for r in run["reports"]], config.alpha)
    reference = reference_optimum(config.problem, config.alpha)
    regret = reference["mv_star"] - truth["mv"]
    if np.min(regret) < -1e-7:
        raise RuntimeError("A recommendation exceeds the numerical MV reference; inspect the reference search.")
    # Only remove roundoff-scale negatives; preserve genuine small regrets.
    regret = np.maximum(regret, 0)
    return {"method": run["method"], "config": run["config"], "reference": reference,
            "evals": [r["evals"] for r in run["reports"]],
            "f": truth["f"].tolist(), "rho2": truth["rho2"].tolist(),
            "mv": truth["mv"].tolist(), "regret": regret.tolist()}


def _statistics(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else None


def summarize(runs, expected_seeds=5, expected_methods=METHODS):
    """Aggregate seeds with sample SD; reject duplicate seeds or mixed protocols.

    A single seed has no estimable sample SD (stored as null, displayed NA).
    Missing methods/seeds are explicitly listed instead of silently fabricated.
    """
    if expected_seeds < 1:
        raise ValueError("expected_seeds must be positive.")
    groups, protocols, seen = {}, {}, set()
    evaluated = []
    for run in runs:
        data = evaluate_run(run)
        c, method = data["config"], data["method"]
        key = (c["profile"], c["problem"], c["alpha"])
        identity = (*key, method, c["seed"])
        if identity in seen:
            raise ValueError(f"Duplicate seed: {identity}")
        seen.add(identity)
        protocol = (c["budget"], c["initial_evals"], c["round_evals"])
        if key in protocols and protocols[key] != protocol:
            raise ValueError("Cannot pool runs with different raw evaluation budgets/checkpoints.")
        protocols[key] = protocol
        group_key = (*key, method)
        if group_key in groups:
            first = groups[group_key][0]["config"].copy()
            current = c.copy()
            first.pop("seed"); current.pop("seed")
            if first != current:
                raise ValueError("Cannot pool seeds with different algorithm/training settings.")
        groups.setdefault(group_key, []).append(data)
        evaluated.append(data)

    rows = []
    for (profile, problem, alpha, method), data in sorted(groups.items()):
        row = {"profile": profile, "problem": problem, "alpha": alpha,
               "method": method, "n_seeds": len(data), "expected_seeds": expected_seeds,
               "seeds": sorted(d["config"]["seed"] for d in data),
               "complete": len(data) == expected_seeds,
               "budget": data[0]["config"]["budget"], "mv_star": data[0]["reference"]["mv_star"]}
        for metric in ("f", "rho2", "mv", "regret"):
            row[f"{metric}_mean"], row[f"{metric}_std"] = _statistics([d[metric][-1] for d in data])
        rows.append(row)
    missing = []
    for key in sorted(protocols):
        for method in expected_methods:
            if (*key, method) not in groups:
                missing.append({"profile": key[0], "problem": key[1], "alpha": key[2], "method": method})
    return {"schema": "scalebo.mv_summary.v1", "expected_seeds": expected_seeds,
            "rows": rows, "missing_methods": missing, "curves": evaluated}


def load_runs(root):
    paths = [Path(root)] if Path(root).is_file() else sorted(Path(root).rglob("*.json"))
    runs = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") == "scalebo.mv_run.v1":
            runs.append(data)
    if not runs:
        raise ValueError(f"No completed ScaleBO MV run records found under {root}")
    return runs


def write_summary(summary, output_dir):
    output_dir = Path(output_dir)
    write_json(output_dir / "summary.json", summary)
    rows = summary["rows"]
    with (output_dir / "table1.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Synthetic mean-variance comparison", "",
             "True properties of the final reported input; mean ± sample standard deviation.",
             "NA means SD cannot be estimated from one seed. Smoke runs are implementation checks.", "",
             "| Profile | Problem | Method | α | Raw budget | Seeds | f(x̂) | ρ²(x̂) | MV regret | Complete |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]

    def display(row, metric):
        std = row[f"{metric}_std"]
        return f"{row[f'{metric}_mean']:.6f} ± {std:.6f}" if std is not None else f"{row[f'{metric}_mean']:.6f} ± NA"

    for row in rows:
        lines.append(f"| {row['profile']} | {row['problem']} | {LABELS[row['method']]} | {row['alpha']:g} "
                     f"| {row['budget']} | {row['n_seeds']}/{row['expected_seeds']} "
                     f"| {display(row, 'f')} | {display(row, 'rho2')} | {display(row, 'regret')} "
                     f"| {'yes' if row['complete'] else 'no'} |")
    if summary["missing_methods"]:
        lines += ["", "Missing method groups:"]
        lines += [f"- {m['profile']}/{m['problem']}/alpha={m['alpha']:g}: {m['method']}"
                  for m in summary["missing_methods"]]
    text = "\n".join(lines) + "\n"
    (output_dir / "table1.md").write_text(text, encoding="utf-8")
    return text


def plot_summary(summary, output_dir):
    """Plot mean regret ± 2 standard errors; no surrogate retraining."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = {}
    for curve in summary["curves"]:
        c = curve["config"]
        key = (c["profile"], c["problem"], c["alpha"])
        groups.setdefault(key, {}).setdefault(curve["method"], []).append(curve)
    for (profile, problem, alpha), methods in groups.items():
        fig, axis = plt.subplots(figsize=(8, 4))
        for method, curves in methods.items():
            E = np.asarray(curves[0]["evals"])
            R = np.asarray([c["regret"] for c in curves])
            mean = R.mean(0)
            error = 2 * R.std(0, ddof=1) / np.sqrt(len(R)) if len(R) > 1 else np.zeros_like(mean)
            axis.plot(E, mean, label=f"{LABELS[method]} (n={len(R)})")
            axis.fill_between(E, np.maximum(0, mean - error), mean + error, alpha=0.15)
        axis.set(xlabel="Raw function evaluations (including replication)", ylabel="True MV simple regret",
                 title=f"{problem.title()} · {profile} · alpha={alpha:g}")
        axis.grid(alpha=0.2)
        axis.legend()
        fig.tight_layout()
        fig.savefig(Path(output_dir) / f"regret_{profile}_{problem}_a{alpha:g}.png", dpi=160)
        plt.close(fig)


def main():
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-seeds", type=int, default=5)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    summary = summarize(load_runs(args.results_root), expected_seeds=args.expected_seeds)
    print(write_summary(summary, args.output_dir))
    if args.plots:
        plot_summary(summary, args.output_dir)


if __name__ == "__main__":
    main()
