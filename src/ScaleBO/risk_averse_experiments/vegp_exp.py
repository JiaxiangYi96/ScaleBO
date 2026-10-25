"""Three-stage VeGP, q candidates per round, variance-penalized MC UCB."""

from .common import ExperimentConfig, algorithm_cli
from .engine import run_experiment


def run(config: ExperimentConfig):
    return run_experiment("vegp", config)


if __name__ == "__main__":
    algorithm_cli("vegp")
