"""Risk-neutral replicated GP-UCB; evaluated with the same true MV metric."""

from .common import ExperimentConfig, algorithm_cli
from .engine import run_experiment


def run(config: ExperimentConfig):
    return run_experiment("gp_ucb", config)


if __name__ == "__main__":
    algorithm_cli("gp_ucb")
