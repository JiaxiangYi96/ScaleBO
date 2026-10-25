"""Batch risk-averse BO using a GP and a Gamma variance network.

Like VeBNNBayesOpt, this optimizer observes each candidate once and estimates
heteroscedastic noise with the surrogate rather than repeated measurements.
"""

from copy import deepcopy
import time
from typing import Callable, Dict, List, Tuple

import torch
from botorch.models.transforms import Normalize
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from torch import nn
from torch.quasirandom import SobolEngine

from ScaleBO.acquisitions.vebnn_ucb import VeBNNUCB
from ScaleBO.models.vegp import SingleTaskVeGP


class VeGPBayesOpt:
    """Maximize a single-output objective under input-dependent noise.

    The interface follows ``VeBNNBayesOpt``. ``n_suggestions`` is the joint
    batch size q, not the number of repeated measurements. ``init_config``
    and ``gp_config`` are GP optimizer options; ``var_config`` configures
    the Gamma network (see ``SingleTaskVeGP.fit``).

    Acquisition uses the existing MC VeBNNUCB, with utility
    ``mu + beta_mean * sigma_epistemic - beta_variance * sigma_aleatoric``.
    For q > 1 it averages the sample-wise maximum over the candidate set.
    Recommendations maximize ``mu - risk_weight * sigma_aleatoric`` over
    all evaluated inputs, matching VeBNN's default risk weight of 1.96.
    """

    def __init__(
        self,
        bounds: torch.Tensor,
        num_initial_points: int = 5,
        objective: Callable = None,
        device: torch.device = torch.device("cpu"),
        initial_sampling: str = "sobol",
        var_net: nn.Module = None,
        seed: int = 42,
        min_noise: float = 1e-6,
    ):
        self.device = torch.device(device)
        if bounds.ndim != 2 or bounds.shape[0] != 2 or bounds.shape[1] < 1:
            raise ValueError("bounds must have shape (2, d).")
        if not bounds.is_floating_point() or not torch.isfinite(bounds).all():
            raise ValueError("bounds must be finite floating-point values.")
        if not (bounds[1] > bounds[0]).all():
            raise ValueError("Each upper bound must exceed its lower bound.")
        if num_initial_points < 2:
            raise ValueError("VeGP requires at least two initial observations.")
        if objective is None or not callable(getattr(objective, "observe", None)):
            raise ValueError("objective must provide observe(X, repeats=1).")
        if not 0 < min_noise < float("inf"):
            raise ValueError("min_noise must be finite and positive.")
        self.bounds = bounds.detach().to(self.device).clone()
        self.objective = objective
        self.num_initial_points = num_initial_points
        self.var_net = var_net
        self.seed = seed
        self.min_noise = min_noise
        self.train_X = None
        self.train_Y = None
        self.last_model = None
        self.last_acq = None
        self._model = None
        self._fit_configs = None
        self.best: Tuple[torch.Tensor, torch.Tensor] = None
        self.history_best_y: List[torch.Tensor] = []
        self.history_best_x: List[torch.Tensor] = []
        self._initialize(initial_sampling)

    def fit_models(self, init_config: Dict = None, var_config: Dict = None,
                   gp_config: Dict = None):
        """Fit all three VeGP stages on the current observations.

        Keep a private cache until observations or training options change.
        ``last_model`` and ``last_acq`` are controlled by ``keep_model``.
        """
        model = SingleTaskVeGP(
            train_X=self.train_X,
            train_Y=self.train_Y,
            input_transform=Normalize(d=self.bounds.shape[1], bounds=self.bounds),
            var_net=self.var_net,
            device=self.device,
            seed=self.seed,
            min_noise=self.min_noise,
        ).fit(init_config=init_config, var_config=var_config, gp_config=gp_config)
        self._model = model
        self._fit_configs = deepcopy((init_config, var_config, gp_config))
        # An acquisition associated with an earlier fit is no longer current.
        self.last_model = None
        self.last_acq = None
        return model

    def _get_model(self, init_config=None, var_config=None, gp_config=None):
        if self._model is None or self._fit_configs != (init_config, var_config, gp_config):
            return self.fit_models(init_config, var_config, gp_config)
        return self._model

    def suggest(
        self,
        n_suggestions: int = 10,
        keep_model: bool = False,
        beta_mean: float = 1.0,
        beta_variance: float = 1.0,
        init_config: Dict = None,
        var_config: Dict = None,
        gp_config: Dict = None,
        num_restarts: int = 5,
        raw_samples: int = 2048,
        mc_samples: int = 128,
        options: Dict = None,
    ) -> torch.Tensor:
        """Jointly optimize q candidates; return a detached ``q x d`` tensor."""
        if not isinstance(n_suggestions, int) or n_suggestions < 1:
            raise ValueError("n_suggestions (q) must be a positive integer.")
        if mc_samples < 1:
            raise ValueError("mc_samples must be positive.")
        start = time.perf_counter()
        model = self._get_model(init_config, var_config, gp_config)
        fit_time = time.perf_counter() - start
        acquisition = VeBNNUCB(
            model=model,
            beta_mean=beta_mean,
            beta_variance=beta_variance,
            sampler=SobolQMCNormalSampler(
                sample_shape=torch.Size([mc_samples]),
                seed=self.seed + self.train_X.shape[0],
            ),
        ).to(self.bounds)
        optimizer_options = {"batch_limit": 5, "maxiter": 1000, "init_batch_limit": 128}
        optimizer_options.update(options or {})
        start = time.perf_counter()
        candidates, _ = optimize_acqf(
            acq_function=acquisition,
            bounds=self.bounds,
            q=n_suggestions,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            options=optimizer_options,
        )
        print(f"Time fit: {fit_time:.2f}s, time optimize: {time.perf_counter() - start:.2f}s")
        self.last_model = model if keep_model else None
        self.last_acq = acquisition if keep_model else None
        return candidates.detach()

    def run(
        self,
        n_iterations: int = 10,
        n_suggestions: int = 10,
        keep_model: bool = True,
        beta_mean: float = 1.0,
        beta_variance: float = 1.0,
        init_config: Dict = None,
        var_config: Dict = None,
        gp_config: Dict = None,
        risk_weight: float = 1.96,
        num_restarts: int = 5,
        raw_samples: int = 2048,
        mc_samples: int = 128,
        options: Dict = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append q single observations per iteration and update the recommendation.

        Fit after each observation batch so the best record includes its data.
        Reuse that fit for the next suggestion. History records one entry per
        iteration; scores can decrease as predictions are revised with new data.
        ``keep_model=True`` retains the final updated model and its acquisition.
        """
        if not isinstance(n_iterations, int) or n_iterations < 0:
            raise ValueError("n_iterations must be a nonnegative integer.")
        for iteration in range(n_iterations):
            candidates = self.suggest(
                n_suggestions=n_suggestions, keep_model=keep_model,
                beta_mean=beta_mean, beta_variance=beta_variance,
                init_config=init_config, var_config=var_config, gp_config=gp_config,
                num_restarts=num_restarts, raw_samples=raw_samples,
                mc_samples=mc_samples, options=options,
            )
            new_Y = self.objective.observe(candidates, repeats=1)
            self.observe(candidates, new_Y)
            model = self._get_model(init_config, var_config, gp_config)
            self.best = self._best_scheme_by_prediction(model, risk_weight)
            self.history_best_x.append(self.best[0].clone())
            self.history_best_y.append(self.best[1].clone())
            print(f"[Iter]: {iteration + 1}/{n_iterations}, best y: {self.best[1].item():.4f}")

        model = self._get_model(init_config, var_config, gp_config)
        self.best = self._best_scheme_by_prediction(model, risk_weight)
        self.all_evaluated_X = self.train_X
        self.all_evaluated_Y = self.train_Y
        self.last_model = model if keep_model else None
        self.last_acq = VeBNNUCB(
            model=model, beta_mean=beta_mean, beta_variance=beta_variance,
            sampler=SobolQMCNormalSampler(
                sample_shape=torch.Size([mc_samples]), seed=self.seed + self.train_X.shape[0],
            ),
        ).to(self.bounds) if keep_model else None
        if not keep_model:
            self._model = None
            self._fit_configs = None
        return self.best

    def observe(self, new_X: torch.Tensor, new_Y: torch.Tensor):
        """Append finite observations and invalidate the fitted surrogate."""
        new_X = new_X.detach().to(self.bounds)
        new_Y = new_Y.detach().to(self.bounds)
        if new_X.ndim != 2 or new_X.shape[1] != self.bounds.shape[1]:
            raise ValueError("new_X must have shape (q, d).")
        if new_Y.shape != (new_X.shape[0], 1):
            raise ValueError("new_Y must have shape (q, 1); observe each candidate once.")
        if not torch.isfinite(new_X).all() or not torch.isfinite(new_Y).all():
            raise ValueError("Observations must be finite.")
        if not ((new_X >= self.bounds[0]) & (new_X <= self.bounds[1])).all():
            raise ValueError("Observed inputs must lie inside bounds.")
        self.train_X = new_X.clone() if self.train_X is None else torch.cat([self.train_X, new_X])
        self.train_Y = new_Y.clone() if self.train_Y is None else torch.cat([self.train_Y, new_Y])
        self._model = None
        self._fit_configs = None
        self.last_model = None
        self.last_acq = None

    def _initialize(self, sampling_cls: str = "sobol"):
        if sampling_cls != "sobol":
            raise NotImplementedError(f"{sampling_cls!r} is not implemented; use 'sobol'.")
        unit_X = SobolEngine(
            dimension=self.bounds.shape[1], scramble=True, seed=self.seed,
        ).draw(self.num_initial_points, dtype=self.bounds.dtype).to(self.bounds)
        X = self.bounds[0] + (self.bounds[1] - self.bounds[0]) * unit_X
        self.observe(X, self.objective.observe(X, repeats=1))

    def _best_scheme_by_prediction(self, model=None, risk_weight: float = 1.96):
        """Recommend an evaluated input using mean minus predicted noise std."""
        model = model if model is not None else self._model
        if model is None:
            raise RuntimeError("Fit a surrogate before computing the best point.")
        with torch.no_grad():
            mean, _ = model.epistemic_distribution(self.train_X)
            score = (mean - risk_weight * model.aleatoric_std(self.train_X)).squeeze(-1)
            index = score.argmax()
            return self.train_X[index].clone(), score[index].clone()
