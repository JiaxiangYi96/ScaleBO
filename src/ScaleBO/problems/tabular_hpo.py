"""Finite-candidate HPO objectives sampled from frozen classifier score tables.

The original Table 2 protocol defines its variance reference with ddof=1.
Uniform sampling from a frozen table actually has population variance ddof=0;
both conventions are exposed explicitly instead of silently interchanging them.
"""

import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch


DATA_DIR = Path(__file__).resolve().parent / "data"


def load_table(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        return np.array(data["scores"], dtype=float), np.array(data["configs"], dtype=float)


class TabularHPO:
    """Single-output maximization on a fixed set of normalized candidates.

    ``observe(X, repeats)`` returns ``n x repeats`` stored score draws, with
    replacement. X must consist of actual rows of ``candidates``. Optimizers
    should enumerate that finite domain, rather than optimize its bounding box
    continuously. ``nearest_indices`` is available for an *explicit* projection.

    ``true_function`` and ``noise_std`` expose the benchmark references. Default
    ``variance_ddof=1`` matches original Table 2; choose 0 for the exact variance
    of the empirical observation environment, as the revision package does.
    All target values are balanced accuracies in their original units.
    """

    def __init__(self, scores, configs, candidates, parameter_names, *, seed=0,
                 variance_ddof=1, dtype=torch.double, device="cpu", sources=()):
        if variance_ddof not in (0, 1) or isinstance(variance_ddof, bool):
            raise ValueError("variance_ddof must be 0 (population) or 1 (Table 2 sample variance).")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64.")
        scores, configs, candidates = (np.asarray(a, dtype=float) for a in (scores, configs, candidates))
        if scores.ndim != 2 or scores.shape[0] < 1 or scores.shape[1] < 2:
            raise ValueError("scores must have shape (n_candidates, repeats), with at least two repeats.")
        expected = (scores.shape[0], len(parameter_names))
        if configs.shape != expected or candidates.shape != expected:
            raise ValueError("Score rows, configurations and normalized candidates must align.")
        if not all(np.isfinite(a).all() for a in (scores, configs, candidates)):
            raise ValueError("Benchmark arrays must be finite.")
        if (scores < 0).any() or (scores > 1).any():
            raise ValueError("Balanced accuracy scores must lie in [0, 1].")
        if (candidates < 0).any() or (candidates > 1).any():
            raise ValueError("Normalized candidates must lie in [0, 1].")
        if len(np.unique(candidates, axis=0)) != len(candidates):
            raise ValueError("Normalized candidate rows must be unique.")
        self.dtype, self.device = dtype, torch.device(device)
        self.parameter_names = tuple(parameter_names)
        self.variance_ddof = variance_ddof
        self.num_candidates, self.num_realizations = scores.shape
        self.dim = len(parameter_names)
        self._scores = scores.copy()
        self._tree = cKDTree(candidates.copy())
        self.scores = torch.tensor(scores, dtype=dtype, device=self.device)
        self.configs = torch.tensor(configs, dtype=dtype, device=self.device)
        self.candidates = torch.tensor(candidates, dtype=dtype, device=self.device)
        self.domain = torch.stack([torch.zeros(self.dim), torch.ones(self.dim)]).to(self.candidates)
        self.bounds = self.domain
        self.f = torch.tensor(scores.mean(1, keepdims=True), dtype=dtype, device=self.device)
        self.rho2 = torch.tensor(scores.var(1, ddof=variance_ddof, keepdims=True), dtype=dtype, device=self.device)
        self.sampling_variance = torch.tensor(scores.var(1, ddof=0, keepdims=True), dtype=dtype, device=self.device)
        mean_index = int(self.f.argmax())
        self.optimum = float(self.f[mean_index, 0])
        self.optimal_scheme = self.candidates[mean_index:mean_index + 1].clone()
        self.provenance = {
            "variance_ddof": variance_ddof,
            "reference_definition": "stored score mean and variance; finite candidate domain",
            "observation_definition": "uniform stored realization sampled with replacement",
            "sources": {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources},
        }
        self.reset_seed(seed)

    def reset_seed(self, seed=0):
        """Reset only this objective's NumPy RNG; global Torch/NumPy RNGs are untouched."""
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a nonnegative integer.")
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

    def _indices(self, indices):
        if torch.is_tensor(indices):
            indices = indices.detach().cpu().numpy()
        values = np.asarray(indices)
        if values.dtype.kind not in "iu" or values.dtype.kind == "b":
            raise ValueError("Candidate indices must be integers.")
        values = values.reshape(-1).astype(np.int64)
        if (values < 0).any() or (values >= self.num_candidates).any():
            raise ValueError("Candidate index out of range.")
        return values

    def _queries(self, X):
        if not torch.is_tensor(X) or X.ndim != 2 or X.shape[1] != self.dim:
            raise ValueError(f"X must be a floating-point tensor of shape (n, {self.dim}).")
        if X.dtype not in (torch.float32, torch.float64) or not torch.isfinite(X).all():
            raise ValueError("X must contain finite float32/float64 values.")
        return X.detach().cpu().double().numpy()

    def nearest_indices(self, X):
        """Explicit nearest-candidate projection in normalized space (infinity norm)."""
        _, indices = self._tree.query(self._queries(X), p=np.inf)
        return torch.as_tensor(indices, dtype=torch.long, device=X.device)

    def indices_from_X(self, X):
        """Match actual candidates, allowing only floating-point representation error."""
        distance, indices = self._tree.query(self._queries(X), p=np.inf)
        if (distance > 1e-7).any():
            raise ValueError("X contains points outside the finite candidate set. Enumerate problem.candidates, "
                             "or explicitly project using problem.nearest_indices(X).")
        return torch.as_tensor(indices, dtype=torch.long, device=X.device)

    def observe_indices(self, indices, repeats=1, *, return_columns=False):
        """Draw stored realizations; optionally return their table column IDs."""
        indices = self._indices(indices)
        if not isinstance(repeats, (int, np.integer)) or isinstance(repeats, bool) or repeats < 1:
            raise ValueError("repeats must be a positive integer.")
        columns = self._rng.integers(self.num_realizations, size=(len(indices), repeats))
        Y = torch.tensor(self._scores[indices[:, None], columns], dtype=self.dtype, device=self.device)
        if return_columns:
            return Y, torch.tensor(columns, dtype=torch.long, device=self.device)
        return Y

    def observe(self, X, repeats=1):
        """Observe actual normalized candidate rows; shape (n, repeats), with replacement."""
        return self.observe_indices(self.indices_from_X(X), repeats).to(X)

    def draw(self, index, rng=None):
        """One draw, matching the original Table.draw(index, numpy_generator) API."""
        index = self._indices([index])[0]
        rng = self._rng if rng is None else rng
        return float(self._scores[index, rng.integers(self.num_realizations)])

    def true_function(self, X):
        """Offline benchmark mean at actual candidate inputs; shape (n, 1)."""
        indices = self.indices_from_X(X).to(self.device)
        return self.f[indices].to(X)

    def noise_variance(self, X):
        """Offline reference variance under the declared variance_ddof convention."""
        indices = self.indices_from_X(X).to(self.device)
        return self.rho2[indices].to(X)

    def noise_std(self, X):
        return self.noise_variance(X).sqrt()

    def mv(self, alpha):
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and nonnegative.")
        return self.f - float(alpha) * self.rho2

    def mv_star(self, alpha):
        """Return (reference MV maximum, candidate index), as the original Table does."""
        values = self.mv(alpha)
        index = int(values.argmax())
        return float(values[index, 0]), index

    def regret(self, X, alpha):
        best, _ = self.mv_star(alpha)
        return best - (self.true_function(X) - float(alpha) * self.noise_variance(X))

    def parameters(self, index):
        """Return the raw classifier hyperparameters for a candidate index."""
        index = self._indices([index])[0]
        row = self.configs[index].detach().cpu().tolist()
        return dict(zip(self.parameter_names, row))
