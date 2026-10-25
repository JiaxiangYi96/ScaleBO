"""XGBoost HPO on the frozen Adult-income benchmark (2000 x 30).

Original definitions: xgb_pack/xgb_common.py, evaluate_config() and Table.
The dataset split is fixed; training seed and row/column subsampling generate
the noisy balanced-accuracy realizations. No XGBoost installation is needed
to sample this already-built table.
"""

from pathlib import Path

import numpy as np
import torch

from .tabular_hpo import DATA_DIR, TabularHPO, load_table


class XGBoostHPO(TabularHPO):
    """Eight-dimensional finite LHC candidate set, with its original ordering.

    The shipped normalized points are loaded rather than regenerated from raw
    parameters: integer rounding makes that inverse mapping non-unique.
    Default variance_ddof=1 matches original Table 2.
    """

    recommended_alphas = (200, 1000)
    PARAMETER_NAMES = ("n_estimators", "max_depth", "learning_rate", "subsample",
                       "colsample_bytree", "min_child_weight", "reg_lambda", "gamma")

    def __init__(self, benchmark_path=None, configs_path=None, *, seed=0,
                 variance_ddof=1, dtype=torch.double, device="cpu"):
        if benchmark_path is not None and configs_path is None:
            raise ValueError("A custom XGBoost benchmark_path also requires its matching configs_path.")
        path = DATA_DIR / "xgb_benchmark.npz" if benchmark_path is None else Path(benchmark_path)
        cfg_path = DATA_DIR / "xgb_configs.npz" if configs_path is None else Path(configs_path)
        scores, configs = load_table(path)
        with np.load(cfg_path, allow_pickle=False) as data:
            normalized = np.array(data["U"], dtype=float)
            params = np.array(data["params"], dtype=float)
            names = tuple(str(name) for name in data["names"])
        if names != self.PARAMETER_NAMES:
            raise ValueError("XGBoost parameter names/order do not match the benchmark definition.")
        if params.shape != configs.shape or not np.allclose(params, configs, rtol=0, atol=1e-12):
            raise ValueError("XGBoost candidate parameters do not match benchmark score rows.")
        super().__init__(scores, configs, normalized, self.PARAMETER_NAMES,
                         seed=seed, variance_ddof=variance_ddof, dtype=dtype, device=device,
                         sources=(path, cfg_path))
        self.name = "xgb"

    def parameters(self, index):
        result = super().parameters(index)
        for key in ("n_estimators", "max_depth"):
            result[key] = int(round(result[key]))
        return result
