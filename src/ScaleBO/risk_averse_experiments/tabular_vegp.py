"""VeGP on the original finite RF/XGBoost Table 2 candidate domains.

Select the top q pointwise mean-variance UCB scores, as the tabular coauthor
experiments do. This differs deliberately from continuous joint MC selection
on Sine/Branin. True benchmark statistics are only used by offline evaluation.
"""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from botorch.models.transforms import Normalize

from ScaleBO.models.vegp import SingleTaskVeGP
from ScaleBO.problems import RandomForestHPO, XGBoostHPO
from .common import write_json

GROUPS = (("rf", 20), ("rf", 100), ("xgb", 200), ("xgb", 1000))
SEEDS = tuple(range(15))
SCHEMA = "scalebo.tabular_vegp.v1"


@dataclass(frozen=True)
class TabularVeGPConfig:
    problem: str = "rf"
    alpha: float = 20
    seed: int = 0
    profile: str = "formal"
    budget: int = 600
    initial_evals: int = 100
    q: int = 10
    beta_mean: float = 1.96
    variance_ddof: int = 1
    gp_maxiter: int = 100
    var_epochs: int = 10000
    var_batch_size: int = 64
    var_lr: float = 1e-2
    prediction_batch_size: int = 256

    def validate(self):
        if (self.problem, self.alpha) not in GROUPS:
            raise ValueError("Choose RF alpha=20/100 or XGBoost alpha=200/1000.")
        if self.profile not in ("formal", "smoke"):
            raise ValueError("profile must be formal or smoke.")
        if not isinstance(self.seed, int) or self.seed < 0 or self.seed >= 2**32:
            raise ValueError("seed must be an integer in [0, 2**32).")
        for key in ("budget", "initial_evals", "q", "gp_maxiter", "var_epochs",
                    "var_batch_size", "prediction_batch_size"):
            if not isinstance(getattr(self, key), int) or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer.")
        if self.initial_evals < 2 or self.initial_evals > self.budget or (self.budget - self.initial_evals) % self.q:
            raise ValueError("Budget must include >=2 initial points and complete q-point rounds.")
        if self.variance_ddof != 1:
            raise ValueError("This Table 2 experiment uses variance_ddof=1.")
        if not np.isfinite(self.beta_mean) or self.beta_mean < 0 or not np.isfinite(self.var_lr) or self.var_lr <= 0:
            raise ValueError("beta_mean must be nonnegative and var_lr positive, both finite.")


def make_config(problem, alpha, seed=0, profile="formal"):
    config = TabularVeGPConfig(problem=problem, alpha=alpha, seed=seed, profile=profile,
                              budget=600 if problem == "rf" else 500)
    if profile == "smoke":
        config = replace(config, budget=20, initial_evals=10, gp_maxiter=5, var_epochs=5)
    config.validate()
    return config


def make_problem(config):
    cls = RandomForestHPO if config.problem == "rf" else XGBoostHPO
    return cls(seed=config.seed, variance_ddof=config.variance_ddof)


def tasks(profile="formal"):
    seeds = SEEDS if profile == "formal" else (0,)
    return [make_config(problem, alpha, seed, profile) for problem, alpha in GROUPS for seed in seeds]


def result_path(output_root, config):
    return Path(output_root) / config.profile / config.problem / f"vegp_a{config.alpha:g}_s{config.seed}.json"


def initial_data_hash(indices, columns, values):
    digest = hashlib.sha256()
    for array, dtype in ((indices, np.int64), (columns, np.int64), (values, np.float64)):
        digest.update(np.ascontiguousarray(array, dtype=dtype).tobytes())
    return digest.hexdigest()


def _draw(problem, indices, rng):
    # Same stream order as the original Table.draw() after rng.choice().
    # The optimizer receives sampled labels; all other table values stay here.
    columns = rng.integers(problem.num_realizations, size=len(indices))
    Y = problem.scores[torch.as_tensor(indices), torch.as_tensor(columns)].reshape(-1, 1)
    return Y.detach(), columns


def fit_model(X, Y, bounds, config):
    return SingleTaskVeGP(
        X, Y, seed=config.seed, input_transform=Normalize(d=X.shape[1], bounds=bounds),
    ).fit(
        init_config={"maxiter": config.gp_maxiter},
        var_config={"num_epochs": config.var_epochs, "batch_size": config.var_batch_size,
                    "lr": config.var_lr, "optimizer_name": "Adam", "verbose": False},
        gp_config={"maxiter": config.gp_maxiter},
    )


def predict_candidates(model, candidates, batch_size):
    """Bound GP query memory while retaining every original candidate."""
    mean, epistemic, noise_variance = [], [], []
    with torch.no_grad():
        for X in candidates.split(batch_size):
            mu, sigma = model.epistemic_distribution(X)
            mean.append(mu.reshape(-1))
            epistemic.append(sigma.reshape(-1))
            noise_variance.append(model.aleatoric_std(X).reshape(-1).square())
    return tuple(torch.cat(parts) for parts in (mean, epistemic, noise_variance))


def select_batch(mean, epistemic, noise_variance, q, alpha, beta_mean):
    """Top-q unique indices per batch; revisits across rounds remain allowed."""
    acquisition = mean + beta_mean * epistemic - alpha * noise_variance
    if not torch.isfinite(acquisition).all():
        raise RuntimeError("VeGP acquisition contains non-finite values.")
    return np.argsort(-acquisition.detach().cpu().numpy(), kind="stable")[:q]


def run_experiment(config):
    config.validate()
    start = time.perf_counter()
    problem = make_problem(config)
    if config.initial_evals > problem.num_candidates or config.q > problem.num_candidates:
        raise ValueError("Initialization and q cannot exceed the finite candidate count.")
    rng = np.random.default_rng(config.seed)
    initial = rng.choice(problem.num_candidates, config.initial_evals, replace=False)
    Y, columns = _draw(problem, initial, rng)
    indices, table_columns = initial.tolist(), columns.tolist()
    labels = Y.reshape(-1).tolist()
    initial_hash = initial_data_hash(initial, columns, labels)
    report_idx, evals_at_report, estimated_mv = [], [], []
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.double)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            while True:
                X = problem.candidates[indices]
                Y = torch.tensor(labels, dtype=torch.double).reshape(-1, 1)
                model = fit_model(X, Y, problem.domain, config)
                mean, epistemic, noise_variance = predict_candidates(
                    model, problem.candidates, config.prediction_batch_size,
                )
                evaluated = np.unique(indices)
                scores = mean - config.alpha * noise_variance
                if not torch.isfinite(scores).all():
                    raise RuntimeError("VeGP reporting score contains non-finite values.")
                recommended = int(evaluated[int(scores[evaluated].argmax())])
                report_idx.append(recommended)
                evals_at_report.append(len(indices))
                estimated_mv.append(float(scores[recommended]))
                print(f"VeGP/{config.problem}/alpha={config.alpha:g}/seed={config.seed}: "
                      f"{len(indices)}/{config.budget}, report_idx={recommended}", flush=True)
                if len(indices) == config.budget:
                    break
                chosen = select_batch(mean, epistemic, noise_variance, config.q,
                                      config.alpha, config.beta_mean)
                new_Y, columns = _draw(problem, chosen, rng)
                indices.extend(chosen.tolist())
                table_columns.extend(columns.tolist())
                labels.extend(new_Y.reshape(-1).tolist())
    finally:
        torch.set_default_dtype(previous_dtype)
    import botorch
    import gpytorch

    return {"schema": SCHEMA, "method": "vegp", "config": asdict(config),
            "evals_spent": len(indices), "queried_idx": indices, "queried_n": [1] * len(indices),
            "table_columns": table_columns, "observed_y": labels, "report_idx": report_idx,
            "evals_at_report": evals_at_report, "estimated_mv_at_report": estimated_mv,
            "initial_data_hash": initial_hash, "benchmark": problem.provenance,
            "candidate_count": problem.num_candidates, "wall_seconds": time.perf_counter() - start,
            "selection": "top-q pointwise mu + beta_mean*sigma_ep - alpha*sigma_al^2; revisits allowed",
            "reporting": "best predicted MV among evaluated candidates after refitting",
            "versions": {"torch": torch.__version__, "botorch": botorch.__version__,
                         "gpytorch": gpytorch.__version__, "numpy": np.__version__}}


def _integer_vector(values, name):
    result = np.asarray(values)
    if result.ndim != 1 or result.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer vector.")
    return result.astype(np.int64)


def validate_run(run):
    if run.get("schema") != SCHEMA or run.get("method") != "vegp":
        raise ValueError("Unsupported tabular VeGP run record.")
    config = TabularVeGPConfig(**run["config"])
    config.validate()
    problem = make_problem(config)
    if run["benchmark"] != problem.provenance or run["candidate_count"] != problem.num_candidates:
        raise ValueError("Benchmark data hashes or variance convention differ from the saved run.")
    indices = _integer_vector(run["queried_idx"], "queried_idx")
    columns = _integer_vector(run["table_columns"], "table_columns")
    counts = _integer_vector(run["queried_n"], "queried_n")
    labels = np.asarray(run["observed_y"], dtype=float)
    if (run["evals_spent"] != config.budget or len(indices) != config.budget
            or len(columns) != len(indices) or len(counts) != len(indices)
            or labels.shape != indices.shape or not (counts == 1).all()):
        raise ValueError("Incomplete or inconsistent raw observation budget.")
    if ((indices < 0).any() or (indices >= problem.num_candidates).any()
            or (columns < 0).any() or (columns >= problem.num_realizations).any()):
        raise ValueError("Invalid candidate or realization column index.")
    actual = problem.scores[indices, columns].numpy()
    if not np.isfinite(labels).all() or not np.allclose(labels, actual, rtol=0, atol=1e-14):
        raise ValueError("Saved observations do not match their benchmark realization columns.")
    n0 = config.initial_evals
    if len(np.unique(indices[:n0])) != n0:
        raise ValueError("Initial candidates must be sampled without replacement.")
    if initial_data_hash(indices[:n0], columns[:n0], labels[:n0]) != run["initial_data_hash"]:
        raise ValueError("Initial observation hash mismatch.")
    expected = list(range(n0, config.budget + 1, config.q))
    if run["evals_at_report"] != expected:
        raise ValueError("Report checkpoints do not match raw evaluation budgets.")
    reports = _integer_vector(run["report_idx"], "report_idx")
    estimates = np.asarray(run["estimated_mv_at_report"], dtype=float)
    if len(reports) != len(expected) or estimates.shape != reports.shape or not np.isfinite(estimates).all():
        raise ValueError("Invalid recommendation history.")
    for index, spent in zip(reports, expected):
        if index not in indices[:spent]:
            raise ValueError("A reported configuration had not been evaluated at its checkpoint.")
    for start in range(n0, config.budget, config.q):
        if len(np.unique(indices[start:start + config.q])) != config.q:
            raise ValueError("A selected q-batch contains duplicate candidates.")
    return config, problem


def evaluate_run(run):
    """Score saved reports against the Table 2 reference; no model fitting."""
    config, problem = validate_run(run)
    indices = np.asarray(run["report_idx"], dtype=int)
    mean = problem.f[indices, 0].numpy()
    variance = problem.rho2[indices, 0].numpy()
    mv_star, optimum_index = problem.mv_star(config.alpha)
    mv = mean - config.alpha * variance
    return {"config": asdict(config), "initial_data_hash": run["initial_data_hash"],
            "benchmark": run["benchmark"], "evals": run["evals_at_report"],
            "report_idx": run["report_idx"], "f": mean.tolist(), "rho2": variance.tolist(),
            "mv": mv.tolist(), "regret": (mv_star - mv).tolist(),
            "mv_star": mv_star, "optimal_index": optimum_index}


def run_and_save(config, path, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("config") != asdict(config):
            raise ValueError(f"Existing run settings differ: {path}; use a new directory or --overwrite.")
        validate_run(saved)
        print(f"Reusing completed run: {path}")
        return saved
    result = run_experiment(config)
    write_json(path, result)
    print(f"Saved {path}")
    return result
