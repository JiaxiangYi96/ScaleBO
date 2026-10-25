"""Replicated mean GP plus variance GP, with explicit recommendation rules."""

from .common import ExperimentConfig, algorithm_cli
from .engine import run_experiment


def run(config: ExperimentConfig):
    return run_experiment("rahbo", config)


if __name__ == "__main__":
    algorithm_cli("rahbo")
