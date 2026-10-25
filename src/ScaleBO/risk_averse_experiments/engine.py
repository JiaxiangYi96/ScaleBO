"""Shared experiment loops; algorithms never consult evaluation references."""

from contextlib import redirect_stdout
from dataclasses import asdict
import io
import math
import os
from pathlib import Path
import random
import shutil
import time
from uuid import uuid4

import numpy as np
import torch
from botorch.acquisition.analytic import AnalyticAcquisitionFunction
from botorch.acquisition.monte_carlo import MCAcquisitionFunction
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize, Standardize
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.transforms import t_batch_mode_transform
from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood

from .common import ExperimentConfig, Observations, make_problem


class MeanVarianceUCB(MCAcquisitionFunction):
    """Joint MC UCB with an aleatoric *variance* penalty, in original units."""

    def __init__(self, model, alpha=1.0, beta=1.96, sampler=None):
        super().__init__(model=model, sampler=sampler)
        self.alpha, self.beta = alpha, beta

    @t_batch_mode_transform()
    def forward(self, X):
        posterior = self.model.posterior(X)
        if self.sampler is None and hasattr(posterior, "values"):
            samples = posterior.values.movedim(-3, 0)
        else:
            samples = self.get_posterior_samples(posterior)
        samples = samples.squeeze(-1)
        mean = samples.mean(0)
        optimism = self.beta * math.sqrt(math.pi / 2) * (samples - mean).abs()
        noise_variance = self.model.aleatoric_std(X).squeeze(-1).square()
        return (mean + optimism - self.alpha * noise_variance).max(-1).values.mean(0)


class ReplicatedUCB(AnalyticAcquisitionFunction):
    """Mean UCB minus alpha times variance LCB (or risk-neutral mean UCB)."""

    def __init__(self, mean_model, variance_model=None, alpha=1.0, beta=1.96):
        super().__init__(model=mean_model)
        self.variance_model = variance_model
        self.alpha, self.beta = alpha, beta

    @t_batch_mode_transform(expected_q=1)
    def forward(self, X):
        post = self.model.posterior(X)
        value = post.mean.squeeze(-1).squeeze(-1)
        value = value + (self.beta * post.variance.clamp_min(0)).sqrt().squeeze(-1).squeeze(-1)
        if self.variance_model is not None:
            noise = self.variance_model.posterior(X)
            lcb = noise.mean - (self.beta * noise.variance.clamp_min(0)).sqrt()
            value = value - self.alpha * lcb.squeeze(-1).squeeze(-1)
        return value


def _sobol(bounds, n, seed):
    U = torch.quasirandom.SobolEngine(bounds.shape[1], scramble=True, seed=seed).draw(n, dtype=bounds.dtype)
    return bounds[0] + (bounds[1] - bounds[0]) * U


def _fit_gp(X, Y, bounds, config, noise=None, rbf=False):
    kernel = RBFKernel(ard_num_dims=X.shape[1]) if rbf else MaternKernel(nu=2.5, ard_num_dims=X.shape[1])
    model = SingleTaskGP(
        X, Y, train_Yvar=noise.clamp_min(1e-6) if noise is not None else None,
        covar_module=ScaleKernel(kernel).to(X),
        input_transform=Normalize(d=X.shape[1], bounds=bounds),
        outcome_transform=Standardize(m=1),
    )
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model),
                     optimizer_kwargs={"options": {"maxiter": config.gp_maxiter}})
    model.eval()
    return model


def _optimize(acquisition, bounds, q, config, neural=False):
    candidates, _ = optimize_acqf(
        acquisition, bounds, q=q, num_restarts=config.num_restarts,
        raw_samples=config.neural_raw_samples if neural else config.raw_samples,
        options={"maxiter": config.acq_maxiter, "batch_limit": 5, "init_batch_limit": 128},
    )
    return candidates.detach()


def _report(reports, observations, X, scores):
    scores = scores.detach().reshape(-1)
    if not torch.isfinite(scores).all():
        raise RuntimeError("The reporting rule produced non-finite scores.")
    index = int(scores.argmax())
    reports.append({"evals": observations.spent, "x": X[index].detach().tolist(),
                    "estimated_score": float(scores[index])})


def _neural_model(method, X, Y, bounds, config):
    from VeBNN.networks import GammaVarNet, MeanNet
    from torch import nn

    var_net = GammaVarNet(nn.Sequential(nn.Linear(X.shape[1], 5), nn.Tanh(), nn.Linear(5, 2)),
                          prior_mu=0.0, prior_sigma=1.0).to(X)
    if method == "vegp":
        from ScaleBO.models.vegp import SingleTaskVeGP

        return SingleTaskVeGP(X, Y, var_net=var_net, seed=config.seed,
                              input_transform=Normalize(d=X.shape[1], bounds=bounds)).fit(
            init_config={"maxiter": config.gp_maxiter},
            var_config={"num_epochs": config.var_epochs, "batch_size": 64, "lr": 1e-2},
            gp_config={"maxiter": config.gp_maxiter},
        )

    from ScaleBO.models.vebnn import SingleTaskVeBNN

    mean_net = MeanNet(nn.Sequential(nn.Linear(X.shape[1], 50), nn.Tanh(), nn.Linear(50, 50),
                                     nn.Tanh(), nn.Linear(50, 1)),
                       prior_mu=0.0, prior_sigma=1.0).to(X)
    model = SingleTaskVeBNN(
        X, Y, mean_net=mean_net, var_net=var_net, seed=config.seed,
        input_transform=Normalize(d=X.shape[1], bounds=bounds),
    )
    # The external trainer writes model_data_<seed> relative to cwd and then
    # deletes it. Isolate each fit so it cannot collide with another run's data.
    previous_cwd = Path.cwd()
    work = previous_cwd / f".scalebo-vebnn-{uuid4().hex}"
    work.mkdir()
    try:
        os.chdir(work)
        with redirect_stdout(io.StringIO()):
            model.fit(
                init_config={"loss_name": "MSE", "optimizer_name": "Adam", "lr": 1e-3,
                             "weight_decay": 1e-6, "num_epochs": config.mean_epochs,
                             "batch_size": 64, "verbose": False, "print_iter": 50, "split_ratio": 0.8},
                var_config={"optimizer_name": "Adam", "lr": 1e-2, "num_epochs": config.var_epochs,
                            "batch_size": 64, "verbose": False, "print_iter": 50,
                            "early_stopping": False, "early_stopping_iter": 100, "early_stopping_tol": 1e-4},
                sampler_config={"sampler": "pSGLD", "lr": 1e-3, "gamma": 0.9999,
                                "num_epochs": config.sampler_epochs, "mix_epochs": config.thinning,
                                "burn_in_epochs": config.burn_in, "batch_size": 64,
                                "verbose": False, "print_iter": 100},
            )
    finally:
        os.chdir(previous_cwd)
        if work.resolve().parent != previous_cwd.resolve() or not work.name.startswith(".scalebo-vebnn-"):
            raise RuntimeError("Unexpected VeBNN working directory; refusing cleanup.")
        shutil.rmtree(work)
    # The wrapper transforms inputs itself and has no ExactGP train_inputs.
    # Avoid BoTorch's ExactGP-only transformed-training-input hook.
    torch.nn.Module.train(model, False)
    model.input_transform.eval()
    model.outcome_transform.eval()
    return model


def _run_neural(method, config, obs):
    X = _sobol(obs.bounds, config.initial_evals, config.seed)
    Y = obs.observe(X)
    reports = []
    while True:
        model = _neural_model(method, X, Y, obs.bounds, config)
        with torch.no_grad():
            mean, _ = model.epistemic_distribution(X)
            scores = mean - config.alpha * model.aleatoric_std(X).square()
        _report(reports, obs, X, scores)
        print(f"{method}/{config.problem}/seed={config.seed}: {obs.spent}/{config.budget}", flush=True)
        if obs.spent == config.budget:
            return reports
        sampler = (SobolQMCNormalSampler(torch.Size([config.mc_samples]), seed=config.seed + obs.spent)
                   if method == "vegp" else None)
        acquisition = MeanVarianceUCB(model, alpha=config.alpha, beta=config.beta, sampler=sampler)
        q = min(config.round_evals, config.budget - obs.spent)
        candidates = _optimize(acquisition, obs.bounds, q, config, neural=True)
        new_Y = obs.observe(candidates)
        X, Y = torch.cat([X, candidates]), torch.cat([Y, new_Y])


def _run_replicated(method, config, obs):
    k = config.repeats
    X = _sobol(obs.bounds, config.initial_evals // k, config.seed)
    Y = obs.observe(X, k)
    means, variances = Y.mean(-1, keepdim=True), Y.var(-1, keepdim=True)
    reports = []
    while True:
        if method == "gp_ucb":
            scores = means
        elif config.rahbo_reporting == "legacy_std":
            scores = means - 2 * variances.sqrt()
        else:
            scores = means - config.alpha * variances
        _report(reports, obs, X, scores)
        print(f"{method}/{config.problem}/seed={config.seed}: {obs.spent}/{config.budget}", flush=True)
        if obs.spent == config.budget:
            return reports
        for _ in range(config.round_evals // k):
            # Historical Table 1 puts sample variance (not variance/k) on the
            # mean GP diagonal. Preserve that convention explicitly here.
            mean_model = _fit_gp(X, means, obs.bounds, config, noise=variances)
            variance_model = (_fit_gp(X, variances, obs.bounds, config) if method == "rahbo" else None)
            acquisition = ReplicatedUCB(mean_model, variance_model, config.alpha, config.beta)
            candidate = _optimize(acquisition, obs.bounds, 1, config)
            new_Y = obs.observe(candidate, k)
            X = torch.cat([X, candidate])
            means = torch.cat([means, new_Y.mean(-1, keepdim=True)])
            variances = torch.cat([variances, new_Y.var(-1, keepdim=True)])


def _red_grid(bounds, config):
    n = config.red_sine_points if bounds.shape[1] == 1 else config.red_grid_side
    axes = [torch.linspace(float(low), float(high), n, dtype=bounds.dtype)
            for low, high in zip(*bounds)]
    return axes[0].unsqueeze(-1) if len(axes) == 1 else torch.cartesian_prod(*axes)


def _replication_count(target, remaining, n_min, n_max):
    """Choose the closest legal n that leaves a spendable remainder.

    Unlike the historical runner, do not silently leave one raw evaluation
    unused. This keeps all new runs exactly budget matched.
    """
    def spendable(n):
        return n == 0 or math.ceil(n / n_max) <= n // n_min
    legal = [n for n in range(n_min, min(n_max, remaining) + 1) if spendable(remaining - n)]
    if not legal:
        raise ValueError("RED cannot spend this round budget with the configured replication bounds.")
    return min(legal, key=lambda n: (abs(n - target), n))


def _run_red(config, obs):
    k = config.red_initial_repeats
    X = _sobol(obs.bounds, config.initial_evals // k, config.seed)
    Y = obs.observe(X, k)
    means, neg_variances = Y.mean(-1, keepdim=True), -Y.var(-1, keepdim=True)
    domain = _red_grid(obs.bounds, config)
    reports = []
    while True:
        cap = config.red_context_cap if config.problem == "branin" else len(X)
        gp_f = _fit_gp(X[-cap:], means[-cap:], obs.bounds, config, rbf=True)
        gp_g = _fit_gp(X[-cap:], neg_variances[-cap:], obs.bounds, config, rbf=True)
        with torch.no_grad():
            score = gp_f.posterior(X).mean - config.alpha * (-gp_g.posterior(X).mean).clamp_min(0)
        _report(reports, obs, X, score)
        print(f"red_bts_mean_var/{config.problem}/seed={config.seed}: {obs.spent}/{config.budget}", flush=True)
        if obs.spent == config.budget:
            return reports
        B = config.round_evals
        scale = (math.sqrt(B) + 1) / (B - 1) if B > 4 else 1.0
        R2 = config.red_kappa * max(float((-neg_variances).max()), 1e-6) * scale
        # Each draw has the full joint covariance over the grid; independent
        # marginal normal draws would not be GP Thompson sampling.
        with torch.no_grad():
            draws = B // config.red_n_min
            post_f, post_g = gp_f.posterior(domain), gp_g.posterior(domain)
            sample_f = post_f.rsample(torch.Size([draws])).squeeze(-1)
            sample_g = post_g.rsample(torch.Size([draws])).squeeze(-1)
        chosen, remaining = [], B
        for f_sample, g_sample in zip(sample_f, sample_g):
            # omega=1/(1+alpha), equivalent up to a positive scalar.
            index = int((f_sample + config.alpha * g_sample).argmax())
            candidate = domain[index:index + 1]
            with torch.no_grad():
                post = gp_g.posterior(candidate)
                ub = max(float(-post.mean + 2 * post.variance.clamp_min(0).sqrt()), 1e-8)
            n = _replication_count(math.ceil(ub / R2), remaining, config.red_n_min, config.red_n_max)
            chosen.append((candidate, n))
            remaining -= n
            if remaining == 0:
                break
        if remaining:
            raise RuntimeError("RED failed to allocate the complete round budget.")
        for candidate, n in chosen:
            new_Y = obs.observe(candidate, n)
            X = torch.cat([X, candidate])
            means = torch.cat([means, new_Y.mean(-1, keepdim=True)])
            neg_variances = torch.cat([neg_variances, -new_Y.var(-1, keepdim=True)])


def run_experiment(method: str, config: ExperimentConfig):
    """Run one CPU seed; return raw data and recommendations, without true regret.

    Thread-level concurrent runs are unsupported because the external VeBNN
    trainer uses cwd/global RNG state. Independent processes are safe.
    """
    config.validate(method)
    start = time.perf_counter()
    numpy_state, python_state = np.random.get_state(), random.getstate()
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.double)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            np.random.seed(config.seed)
            random.seed(config.seed)
            obs = Observations(make_problem(config.problem), config.seed)
            if method in ("vebnn", "vegp"):
                reports = _run_neural(method, config, obs)
                reporting = "predicted_mean - alpha * predicted_aleatoric_variance"
            elif method in ("gp_ucb", "rahbo"):
                reports = _run_replicated(method, config, obs)
                reporting = ("observed_mean" if method == "gp_ucb" else
                             "observed_mean - 2 * observed_std" if config.rahbo_reporting == "legacy_std"
                             else "observed_mean - alpha * observed_variance")
            else:
                reports = _run_red(config, obs)
                reporting = "posterior_mean_f - alpha * max(-posterior_mean_g, 0)"
    finally:
        torch.set_default_dtype(previous_dtype)
        np.random.set_state(numpy_state)
        random.setstate(python_state)
    if obs.spent != config.budget:
        raise RuntimeError("Raw evaluation budget mismatch.")
    import botorch

    return {"schema": "scalebo.mv_run.v1", "method": method, "config": asdict(config),
            "reporting_rule": reporting, "evals_spent": obs.spent,
            "queries": obs.queries, "reports": reports,
            "wall_seconds": time.perf_counter() - start,
            "implementation": "ScaleBO risk_averse_experiments v1; neural models use single-pass variance estimation",
            "versions": {"torch": torch.__version__, "botorch": botorch.__version__, "numpy": np.__version__}}
