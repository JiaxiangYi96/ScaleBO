"""Configuration, observation accounting and portable JSON run records."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import sys

import torch

from ScaleBO.problems.noisy_functions import HeteroBranin, HeteroSine

METHODS = ("vebnn", "vegp", "red_bts_mean_var", "rahbo", "gp_ucb")


def make_problem(name):
    if name == "sine":
        return HeteroSine()
    if name == "branin":
        return HeteroBranin()
    raise ValueError(f"Unknown problem: {name!r}; use sine or branin.")


@dataclass(frozen=True)
class ExperimentConfig:
    problem: str = "sine"
    seed: int = 0
    profile: str = "formal"
    budget: int = 300
    initial_evals: int = 100
    round_evals: int = 10
    repeats: int = 10
    red_initial_repeats: int = 5
    alpha: float = 1.0
    beta: float = 1.96
    # Table 1's historical RAHBO report; evaluation always uses true MV.
    rahbo_reporting: str = "legacy_std"
    gp_maxiter: int = 100
    acq_maxiter: int = 1000
    num_restarts: int = 5
    raw_samples: int = 512
    neural_raw_samples: int = 2048
    mc_samples: int = 128
    mean_epochs: int = 2000
    var_epochs: int = 10000
    sampler_epochs: int = 5000
    burn_in: int = 1000
    thinning: int = 100
    red_grid_side: int = 41
    red_sine_points: int = 401
    red_context_cap: int = 300
    red_kappa: float = 0.3
    red_n_min: int = 2
    red_n_max: int = 10

    @classmethod
    def for_problem(cls, problem="sine", profile="formal", **overrides):
        make_problem(problem)
        if profile not in ("formal", "smoke"):
            raise ValueError("profile must be formal or smoke.")
        config = cls(problem=problem, profile=profile,
                     budget=300 if problem == "sine" else 1600)
        if profile == "smoke":
            config = replace(
                config, budget=20, initial_evals=10, round_evals=10, repeats=5,
                gp_maxiter=5, acq_maxiter=5, num_restarts=2,
                raw_samples=8, neural_raw_samples=8, mc_samples=8,
                mean_epochs=4, var_epochs=4, sampler_epochs=6,
                burn_in=2, thinning=1, red_grid_side=7, red_sine_points=21,
            )
        return replace(config, **overrides)

    def validate(self, method):
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")
        make_problem(self.problem)
        if self.profile not in ("formal", "smoke"):
            raise ValueError("Unknown experiment profile.")
        if not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32).")
        positive = ("budget", "initial_evals", "round_evals", "repeats",
                    "red_initial_repeats", "gp_maxiter", "acq_maxiter", "num_restarts",
                    "raw_samples", "neural_raw_samples", "mc_samples", "mean_epochs",
                    "var_epochs", "sampler_epochs", "thinning", "red_grid_side",
                    "red_sine_points", "red_context_cap", "red_n_min", "red_n_max")
        for key in positive:
            value = getattr(self, key)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer.")
        if self.initial_evals > self.budget:
            raise ValueError("initial_evals cannot exceed the total budget.")
        if method not in ("vebnn", "vegp") and (self.budget - self.initial_evals) % self.round_evals:
            raise ValueError("Replicated methods require budget - initial_evals to be a multiple of round_evals.")
        if not math.isfinite(self.alpha) or self.alpha < 0 or not math.isfinite(self.beta) or self.beta < 0:
            raise ValueError("alpha and beta must be finite and nonnegative.")
        if (not isinstance(self.burn_in, int) or not 0 <= self.burn_in < self.sampler_epochs
                or self.sampler_epochs - self.burn_in <= self.thinning):
            raise ValueError("The sampler must retain at least two posterior particles.")
        if self.rahbo_reporting not in ("mv", "legacy_std"):
            raise ValueError("rahbo_reporting must be mv or legacy_std.")
        k = (self.repeats if method in ("rahbo", "gp_ucb")
             else self.red_initial_repeats if method == "red_bts_mean_var" else 1)
        if self.initial_evals % k or self.initial_evals // k < 2:
            raise ValueError("Initialization must contain at least two sites and spend exactly initial_evals.")
        if method in ("rahbo", "gp_ucb") and (k < 2 or self.round_evals % k):
            raise ValueError("Replicated GP methods need k>=2 and round_evals divisible by k.")
        if method == "red_bts_mean_var":
            if not 2 <= self.red_n_min <= self.red_n_max or self.round_evals < self.red_n_min:
                raise ValueError("RED requires 2 <= n_min <= n_max and a sufficient round budget.")
            if k < 2 or self.red_context_cap < 2 or self.red_grid_side < 2 or self.red_sine_points < 2:
                raise ValueError("RED initialization, context and grid must have size >=2.")
            if not math.isfinite(self.red_kappa) or self.red_kappa <= 0:
                raise ValueError("red_kappa must be positive.")
            if math.ceil(self.round_evals / self.red_n_max) > self.round_evals // self.red_n_min:
                raise ValueError("RED cannot exactly spend round_evals within its replication bounds.")


class Observations:
    """Record raw observations; only observe() exposes the objective to BO."""

    def __init__(self, problem, seed):
        self.problem = problem
        self.bounds = problem.domain.to(dtype=torch.double)
        self.generator = torch.Generator().manual_seed(seed)
        self.queries = []

    @property
    def spent(self):
        return sum(q["repeats"] for q in self.queries)

    def observe(self, X, repeats=1):
        X = X.detach().to(self.bounds)
        if X.ndim != 2 or X.shape[1] != self.bounds.shape[1] or repeats < 1:
            raise ValueError("Expected X of shape (q,d) and positive repeats.")
        if not torch.isfinite(X).all() or not ((X >= self.bounds[0]) & (X <= self.bounds[1])).all():
            raise ValueError("Candidates must be finite and inside bounds.")
        # Equivalent Gaussian observation model to problem.observe(), with a
        # dedicated RNG so surrogate training cannot change observation noise.
        Y = self.problem.true_function(X) + self.problem.noise_std(X) * torch.randn(
            len(X), repeats, dtype=X.dtype, generator=self.generator,
        )
        for x, y in zip(X, Y):
            self.queries.append({"x": x.tolist(), "y": y.tolist(), "repeats": repeats})
        return Y.detach()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def configure_console():
    # Windows redirected stdout can otherwise default to a legacy encoding.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def run_path(root, method, config):
    return Path(root) / config.profile / config.problem / f"{method}_a{config.alpha:g}_s{config.seed}.json"


def run_and_save(method, config, path, overwrite=False):
    from .engine import run_experiment

    config.validate(method)
    path = Path(path)
    if path.exists() and not overwrite:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (saved.get("schema") != "scalebo.mv_run.v1" or saved.get("method") != method
                or saved.get("config") != asdict(config)):
            raise ValueError(f"Existing run has different settings: {path}. Use a new output path or --overwrite.")
        if saved.get("evals_spent") != config.budget:
            raise ValueError(f"Existing run is incomplete: {path}")
        from .accuracy import validate_run
        validate_run(saved)
        print(f"Reusing completed run: {path}")
        return saved
    result = run_experiment(method, config)
    write_json(path, result)
    print(f"Saved {path}")
    return result


def algorithm_cli(method):
    configure_console()
    parser = argparse.ArgumentParser(description=f"{method}: synthetic mean-variance BO")
    parser.add_argument("--problem", choices=("sine", "branin"), default="sine")
    parser.add_argument("--profile", choices=("formal", "smoke"), default="smoke")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--initial-evals", type=int)
    parser.add_argument("--round-evals", type=int)
    parser.add_argument("--rahbo-reporting", choices=("legacy_std", "mv"), default="legacy_std")
    parser.add_argument("--output-root", type=Path, default=Path("results/table1"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    overrides = {key: getattr(args, key) for key in ("budget", "initial_evals", "round_evals")
                 if getattr(args, key) is not None}
    config = ExperimentConfig.for_problem(args.problem, args.profile, seed=args.seed,
                                          alpha=args.alpha, rahbo_reporting=args.rahbo_reporting, **overrides)
    run_and_save(method, config, run_path(args.output_root, method, config), args.overwrite)
