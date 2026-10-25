"""Grid-based MV-BTS-RED with adaptive replication and exact raw budgets."""

from .common import ExperimentConfig, algorithm_cli
from .engine import run_experiment


def run(config: ExperimentConfig):
    return run_experiment("red_bts_mean_var", config)


if __name__ == "__main__":
    algorithm_cli("red_bts_mean_var")
