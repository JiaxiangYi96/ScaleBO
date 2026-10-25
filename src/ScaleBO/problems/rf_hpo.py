"""Random Forest HPO on the frozen credit-card-fraud benchmark (1260 x 30).

Original definitions: hpo_pack/hpo_common.py, evaluate_config() and Table.
One stored realization is balanced accuracy after training an RF on a random
half of a time-ordered training pool and scoring a fixed future validation set.
"""

import numpy as np
import torch

from .tabular_hpo import DATA_DIR, TabularHPO, load_table


class RandomForestHPO(TabularHPO):
    """Three normalized inputs: n_estimators, max_depth, max_features.

    Default variance_ddof=1 reproduces Table 2; use 0 for the revision protocol.
    The finite search space must be selected through ``candidates``/indices.
    """

    recommended_alphas = (20, 100)

    def __init__(self, benchmark_path=None, *, seed=0, variance_ddof=1,
                 dtype=torch.double, device="cpu"):
        path = DATA_DIR / "rf_benchmark.npz" if benchmark_path is None else benchmark_path
        scores, configs = load_table(path)
        low, high = np.array([1., 1., 5.]), np.array([100., 15., 28.])
        if configs.ndim != 2 or configs.shape[1] != 3:
            raise ValueError("RF configurations must have shape (n_candidates, 3).")
        if not np.isfinite(configs).all() or not np.array_equal(configs, np.round(configs)):
            raise ValueError("RF parameters must be finite integers.")
        if not ((configs >= low) & (configs <= high)).all():
            raise ValueError("RF configuration outside the original search bounds.")
        super().__init__(scores, configs, (configs - low) / (high - low),
                         ("n_estimators", "max_depth", "max_features"),
                         seed=seed, variance_ddof=variance_ddof, dtype=dtype, device=device, sources=(path,))
        self.name = "rf"

    def parameters(self, index):
        return {key: int(value) for key, value in super().parameters(index).items()}
