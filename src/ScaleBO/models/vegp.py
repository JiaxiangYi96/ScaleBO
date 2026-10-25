"""Three-stage variance estimation GP for single-output regression.

Fit a homoscedastic GP, fit a Gamma variance network to its squared residuals,
then fit a GP with the estimated input-dependent noise on the training diagonal.
Like SingleTaskVeBNN, posterior() describes the latent function by default and
aleatoric_std() exposes observation noise separately.
"""

from copy import deepcopy

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.model import Model
from botorch.models.transforms import Normalize, Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from VeBNN.methods.loss import GammaNLLLoss
from VeBNN.networks import GammaVarNet


class SingleTaskVeGP(Model):
    """GP mean models cooperating with a Gamma variance estimation network.

    Inputs are ``n x d`` and targets are ``n x 1``. Noise estimates and
    ``min_noise`` are variances in standardized target units during training;
    all public predictions are returned in original target units. Each fit
    performs one complete three-stage pass, as SingleTaskVeBNN does.
    """

    def __init__(
        self,
        train_X: torch.Tensor,
        train_Y: torch.Tensor,
        device: torch.device = torch.device("cpu"),
        outcome_transform: Standardize | None = None,
        input_transform: Normalize | None = None,
        var_net: nn.Module | None = None,
        seed: int = 42,
        min_noise: float = 1e-6,
    ):
        super().__init__()
        if train_X.ndim != 2 or train_Y.shape != (train_X.shape[0], 1):
            raise ValueError("Expected train_X of shape (n, d) and train_Y of shape (n, 1).")
        if train_X.shape[0] < 2 or train_X.shape[1] < 1:
            raise ValueError("At least two observations and one input dimension are required.")
        if not train_X.is_floating_point() or train_X.dtype != train_Y.dtype:
            raise ValueError("Inputs and targets must have the same floating-point dtype.")
        if not torch.isfinite(train_X).all() or not torch.isfinite(train_Y).all():
            raise ValueError("Training data must be finite.")
        if not 0 < min_noise < float("inf"):
            raise ValueError("min_noise must be finite and positive.")
        self.device = torch.device(device)
        self.seed = seed
        self.min_noise = min_noise
        self.register_buffer("train_X", train_X.detach().to(self.device).clone())
        self.register_buffer("train_Y", train_Y.detach().to(self.device).clone())
        self.input_transform = deepcopy(input_transform) if input_transform is not None else Normalize(d=train_X.shape[-1])
        self.outcome_transform = deepcopy(outcome_transform) if outcome_transform is not None else Standardize(m=1)
        self.input_transform.to(self.train_X)
        self.outcome_transform.to(self.train_Y)
        if var_net is None:
            # Local RNG context avoids resetting the caller's random stream.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                var_net = GammaVarNet(
                    net=nn.Sequential(
                        nn.Linear(train_X.shape[-1], 5),
                        nn.Tanh(),
                        nn.Linear(5, 2),
                    ),
                    prior_mu=0.0,
                    prior_sigma=1.0,
                )
        self.var_net = deepcopy(var_net).to(self.train_X)
        self.homo_gp = None
        self.gp = None
        self.register_buffer("estimated_noise", None)
        self.variance_loss_history = []

    @staticmethod
    def _fit_gp(model, config):
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll, optimizer_kwargs={"options": dict(config or {})})
        model.eval()
        return model

    def fit(self, init_config=None, var_config=None, gp_config=None):
        """Fit homogeneous GP -> variance network -> heterogeneous GP.

        ``init_config`` and ``gp_config`` contain SciPy GP optimizer options
        (e.g. ``{"maxiter": 100}``). ``var_config`` supports ``num_epochs``,
        ``batch_size``, ``lr``, ``optimizer_name`` (Adam/SGD), ``verbose`` and
        ``print_iter``. The variance loss matches VeBNN: Gamma NLL plus prior.
        """
        config = dict(num_epochs=10000, batch_size=64, lr=1e-2,
                      optimizer_name="Adam", verbose=False, print_iter=50)
        if var_config is not None:
            unknown = set(var_config) - set(config)
            if unknown:
                raise ValueError(f"Unsupported variance training options: {sorted(unknown)}")
            config.update(var_config)
        if config["num_epochs"] < 1 or config["batch_size"] < 1 or config["print_iter"] < 1:
            raise ValueError("num_epochs, batch_size and print_iter must be positive.")
        optimizers = {"Adam": torch.optim.Adam, "SGD": torch.optim.SGD}
        if config["optimizer_name"] not in optimizers:
            raise ValueError("optimizer_name must be Adam or SGD.")

        self.input_transform.train()
        self.outcome_transform.train()
        X = self.input_transform(self.train_X).detach()
        Y = self.outcome_transform(self.train_Y)[0].detach()
        # Keep normalization statistics fixed for every subsequent prediction.
        self.input_transform.eval()
        self.outcome_transform.eval()

        # Stage 1: a learned, constant observation-noise variance.
        self.homo_gp = self._fit_gp(
            SingleTaskGP(X, Y, outcome_transform=None), init_config
        )
        with torch.no_grad():
            residuals = (Y - self.homo_gp.posterior(X).mean).square()

        # Stage 2: Gamma(alpha, rate=beta) fitted to squared residuals.
        generator = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(TensorDataset(X, residuals),
                            batch_size=min(config["batch_size"], X.shape[0]),
                            shuffle=True, generator=generator)
        optimizer = optimizers[config["optimizer_name"]](self.var_net.parameters(), lr=config["lr"])
        loss_fn = GammaNLLLoss(reduction="sum")
        self.variance_loss_history = []
        self.var_net.train()
        for epoch in range(config["num_epochs"]):
            epoch_loss = 0.0
            for inputs, squared_residuals in loader:
                optimizer.zero_grad()
                alpha, beta = self.var_net(inputs)
                loss = loss_fn(squared_residuals, alpha, beta, num_scale=len(loader))
                loss = loss + self.var_net.neg_log_prior()
                if not torch.isfinite(loss):
                    raise RuntimeError("Variance network training produced a non-finite loss.")
                loss.backward()
                optimizer.step()
                epoch_loss += loss.detach().item()
            self.variance_loss_history.append(epoch_loss / len(loader))
            if config["verbose"] and (epoch + 1) % config["print_iter"] == 0:
                print(f"[VeGP variance] Epoch {epoch + 1}: loss={self.variance_loss_history[-1]:.6g}")
        self.var_net.eval()
        with torch.no_grad():
            self.estimated_noise = self._noise_variance(X).detach()

        # Stage 3: K_train + diag(estimated_noise), with no learned extra noise.
        self.gp = self._fit_gp(
            SingleTaskGP(X, Y, train_Yvar=self.estimated_noise, outcome_transform=None),
            gp_config,
        )
        return self

    def _noise_variance(self, normalized_X):
        alpha, beta = self.var_net(normalized_X)
        return (alpha / beta.clamp_min(torch.finfo(beta.dtype).tiny)).clamp_min(self.min_noise)

    def _check_fitted(self):
        if self.gp is None:
            raise RuntimeError("Call fit() before making predictions.")

    def posterior(self, X, output_indices=None, observation_noise=False,
                  posterior_transform=None, **kwargs):
        """Latent GP posterior; optionally include predicted observation noise.

        An explicit observation_noise tensor, when supplied, must contain
        variances in original target units, as the returned posterior does.
        """
        self._check_fitted()
        if output_indices is not None and list(output_indices) != [0]:
            raise ValueError("SingleTaskVeGP has only output 0.")
        normalized_X = self.input_transform(X.to(self.train_X))
        if torch.is_tensor(observation_noise):
            noise = observation_noise.to(self.train_Y) / self.outcome_transform.stdvs.square()
        elif observation_noise:
            noise = self._noise_variance(normalized_X)
        else:
            noise = False
        posterior = self.gp.posterior(normalized_X, observation_noise=noise, **kwargs)
        posterior = self.outcome_transform.untransform_posterior(posterior)
        return posterior_transform(posterior) if posterior_transform is not None else posterior

    def aleatoric_std(self, X):
        """Predicted noise std in original units, differentiable with respect to X."""
        self._check_fitted()
        normalized_X = self.input_transform(X.to(self.train_X))
        return self._noise_variance(normalized_X).sqrt() * self.outcome_transform.stdvs

    def epistemic_distribution(self, X):
        """Return latent predictive mean and epistemic standard deviation."""
        posterior = self.posterior(X)
        return posterior.mean, posterior.variance.clamp_min(0).sqrt()

    @property
    def num_outputs(self):
        return 1
