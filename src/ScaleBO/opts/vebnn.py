import torch
import torch.nn as nn
from botorch.models.model import Model
from botorch.posteriors import Posterior
from botorch.posteriors.ensemble import EnsemblePosterior
from botorch.models.transforms import Normalize, Standardize

from torch.func import functional_call
from VeBNN.networks import MeanNet, GammaVarNet
from VeBNN.methods.sgmcmc_trainer import SGMCMCTrainer as VeBNNTrainer

# ==============================================================
# Posterior container (BoTorch-compatible)
# ==============================================================
class VeBNNEpistemicPosterior(EnsemblePosterior):
    def __init__(self, samples: torch.Tensor):
        """
        samples: `(batch_shape) x S x q x D`, where `S` is the number of
        stored BNN posterior particles.
        """
        super().__init__(values=samples)


# ==============================================================
# SingleTaskVeBNN Model
# ==============================================================
class SingleTaskVeBNN(Model):
    """BoTorch-style wrapper for Bayesian neural network with pSGLD/SGHMC sampling."""

    def __init__(
        self,
        train_X: torch.Tensor,
        train_Y: torch.Tensor,
        device: torch.device = torch.device("cpu"),
        outcome_transform: Standardize | None = None,
        input_transform: Normalize | None = None,
        mean_net: nn.Module | None = None,
        var_net: nn.Module | None = None,
        seed: int = 42,
    ):
        super().__init__()
        self.seed = seed
        self.device = device
        self.train_X = train_X.to(device)
        self.train_Y = train_Y.to(device)

        # store transforms (if provided)
        if input_transform is not None:
            self.input_transform = input_transform
        else:
            # use default normalization
            self.input_transform = Normalize(d=train_X.shape[-1],
                                             bounds=None,)

        if outcome_transform is not None:
            self.outcome_transform = outcome_transform
        else:
            self.outcome_transform = Standardize(m=train_Y.shape[-1],)

        in_dim = train_X.shape[-1]
        out_dim = train_Y.shape[-1]

        if mean_net is None:
            self.mean_net = MeanNet(
                net=nn.Sequential(
                    nn.Linear(in_dim, 50),
                    nn.ReLU(),
                    nn.Linear(50, 50),
                    nn.ReLU(),
                    nn.Linear(50, out_dim),
                ),
                prior_mu=0.0,
                prior_sigma=1.0,
            )
        else:
            self.mean_net = mean_net
        if var_net is None:
            self.var_net = GammaVarNet(
                net=nn.Sequential(
                    nn.Linear(1, 5),
                    nn.Tanh(),
                    nn.Linear(5, 2 * 1),
                ),
                prior_mu=0.0,
                prior_sigma=1.0,
            )
        else:
            self.var_net = var_net
        self.vebnn: VeBNNTrainer = VeBNNTrainer(
            mean_net=self.mean_net,
            var_net=self.var_net,
            device=device,
            job_id=seed,
        )

    def fit(
        self,
        init_config = {
            "loss_name": "MSE",
            "optimizer_name": "Adam",
            "lr": 1e-3,
            "weight_decay": 1e-6,
            "num_epochs": 2000,      # warm-up epochs
            "batch_size": 64,
            "verbose": True,
            "print_iter": 50,
            "split_ratio": 0.8,
        },
        var_config = {
            "optimizer_name": "Adam",
            "lr": 1e-2,
            "num_epochs": 10000,
            "batch_size": 64,
            "verbose": True,
            "print_iter": 50,
            "early_stopping": False,
            "early_stopping_iter": 100,
            "early_stopping_tol": 1e-4,
        },
        sampler_config = {
            "sampler": "pSGLD",   # must match your VeBNN.samplers names
            "lr": 1e-3,
            "gamma": 0.9999,
            "num_epochs": 5000,    # SGMCMC epochs
            "mix_epochs": 100,     # thinning interval
            "burn_in_epochs": 1000,
            "batch_size": 64,
            "verbose": True,
            "print_iter": 100,
        },
    ):

        self.vebnn.cooperative_train(
            x_train=self.input_transform(self.train_X),
            y_train=self.outcome_transform(self.train_Y)[0],
            iteration=1,
            init_config=init_config,
            var_config=var_config,
            sampler_config=sampler_config,
            delete_model_raw_data=True,
        )
        return self

    def posterior(self, X: torch.Tensor, **kwargs) -> Posterior:
        X = X.to(self.device)
        X = self.input_transform(X)
        preds = []
        for sd in self.vebnn.mean_nets:
            params_and_buffers = dict(sd)
            y = functional_call(self.mean_net, params_and_buffers, (X,), kwargs=None)
            preds.append(y)

        samples = torch.stack(preds, dim=-3)

        samples = self.outcome_transform.untransform(samples)[0]

        return VeBNNEpistemicPosterior(samples)

    def aleatoric_std(self, X: torch.Tensor) -> torch.Tensor:
        X = X.to(self.device)
        X = self.input_transform(X)
        variance = self.vebnn.aleatoric_variance_predict(X)
        # scale it back
        variance = variance * (self.outcome_transform.stdvs ** 2)
        std = torch.sqrt(variance)
        return std

    def epistemic_distribution(self, X: torch.Tensor) -> torch.Tensor:
        X = X.to(self.device)
        # X = self.input_transform(X)
        mean, epist_var = self.vebnn.bayes_predict(X)
        mean = self.outcome_transform.untransform(mean)[0]
        epist_var = epist_var * (self.outcome_transform.stdvs ** 2)
        epist_std = torch.sqrt(epist_var)
        return mean, epist_std

    @property
    def num_outputs(self) -> int:
        return self.train_Y.shape[-1]

