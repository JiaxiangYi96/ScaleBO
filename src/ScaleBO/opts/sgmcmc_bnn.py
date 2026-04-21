import torch
import torch.nn as nn
from botorch.models.model import Model
from botorch.posteriors import Posterior
from botorch.models.transforms import Normalize, Standardize

# import your sampler class
from CoBayesUQ.inference import pSGLD
from CoBayesUQ.loss import NLLLoss
from torch.func import functional_call
from typing import Tuple
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import TensorDataset, DataLoader
import copy

# ==============================================================
# Posterior container (BoTorch-compatible)
# ==============================================================
class BNNPosterior(Posterior):
    def __init__(self, samples: torch.Tensor):
        """
        samples: (S, N, D)
        """
        self._samples = samples
        self._mean = samples.mean(dim=0)      # (N, D)
        self._variance = samples.var(dim=0)   # (N, D)

        # optional: cache event shape
        self._event_shape = self._mean.shape[1:]  # (D,)

    # ---- BoTorch Posterior required properties ----
    @property
    def mean(self) -> torch.Tensor:
        return self._mean

    @property
    def variance(self) -> torch.Tensor:
        return self._variance

    @property
    def device(self) -> torch.device:
        return self._samples.device

    @property
    def dtype(self) -> torch.dtype:
        return self._samples.dtype

    @property
    def event_shape(self):
        return self._event_shape

    # ---- Sampling from posterior predictive ----
    def rsample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:

        S, N, D = self._samples.shape
        if len(sample_shape) == 0:
            # get a single sample
            idx = torch.randint(0, S, (1,), device=self.device)
            return self._samples[idx].squeeze(0)  # (N, D)
        else:
            # get multiple samples
            idx = torch.randint(0, S, sample_shape, device=self.device)  # sample_shape
            # expand idx to match N and D
            # idx: (sample_shape..., N, D)
            return self._samples[idx, ...]


# ==============================================================
# SingleTaskBNN Model
# ==============================================================
class SingleTaskBNN(Model):
    """BoTorch-style wrapper for Bayesian neural network with pSGLD/SGHMC sampling."""

    def __init__(
        self,
        train_X: torch.Tensor,
        train_Y: torch.Tensor,
        inference_method: str = "pSGLD",
        lr: float = 1e-3,
        noise_level: float = 1e-6,
        device: torch.device = torch.device("cpu"),
        outcome_transform: Standardize | None = None,
        input_transform: Normalize | None = None,
        net: nn.Module | None = None,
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

        if net is None:
            self.net = MeanNet(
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
            self.net = net
        self.sampler: BayesSampler = BayesSampler(
            net=self.net,
            noise_var=torch.tensor(noise_level, dtype=torch.double),
            seed=self.seed,
            device=device
        )
        self.sampler.configure_sampler_info(inference_method=inference_method,
                                            lr=lr)
    def fit(
        self,
        num_epochs: int = 2000,
        burn_in_epochs: int = 500,
        mix_epochs: int = 10,
        batch_size: int | None = None,
        verbose: bool = False,
    ):

        if batch_size is None:
            batch_size = self.train_X.size(0)

        self.sampler.sample_posterior(
            x=self.input_transform(self.train_X),
            y=self.outcome_transform(self.train_Y)[0],
            num_epochs=num_epochs,
            burn_in_epochs=burn_in_epochs,
            mix_epochs=mix_epochs,
            batch_size=batch_size,
            verbose=verbose,
        )
        return self

    def posterior(self, X: torch.Tensor, **kwargs) -> Posterior:
        X = X.to(self.device)
        X = self.input_transform(X)
        preds = []
        for sd in self.sampler.nets:
            params_and_buffers = dict(sd)
            y = functional_call(self.net, params_and_buffers, (X,), kwargs=None)
            preds.append(y)

        samples = torch.stack(preds, dim=0)

        samples = self.outcome_transform.untransform(samples)[0]

        return BNNPosterior(samples)

    @property
    def num_outputs(self) -> int:
        return self.train_Y.shape[-1]


class BayesSampler:
    """A approximate Bayesian inference class for sampling the posterior of the
    Bayesian neural network. This class is design for homoscedastic aleatoric
    uncertainty: the aleatoric uncertainty is the same for every dimension of
    the output.
    """

    def __init__(
        self,
        net: nn.Module,
        seed: int = 0,
        noise_var: torch.Tensor = None,
        device: torch.device = torch.device("cpu"),

    ) -> None:
        """Initialize the BayesSampler class.

        Parameters
        ----------
        net : nn.Module
            Bayesian neural network model, which can be MLP, RNN, etc.
        seed : int, optional
            Random seed for reproducibility, by default 0.
        noise_var : torch.Tensor, optional
            Noise variance of the homoscedastic aleatoric uncertainty,
            by default torch.tensor([0.01]).
        """
        # set random seed for reproducibility
        torch.manual_seed(seed)

        # set device of the model
        self.device = device
        # set the net to the device
        self.net = net.to(self.device)
        # get the noise level (data noise)
        self.noise_var = noise_var.to(self.device) \
            if noise_var is not None else None


    def configure_sampler_info(
        self,
        inference_method: str = "pSGLD",
        lr: float = 1e-3,
        gamma: float = 0.9999,
        mdecay: float = 0.9999,
    ) -> None:
        """define optimizer and learning rate scheduler

        Parameters
        ----------
        inference_method : str, optional
            inference method, by default "pSGLD"
        lr : float
            learning rate, by default 1e-3
        gamma : float, optional
            learning rate decay, by default 0.9999
        mdecay : float, optional
            momentum decay for sg-hmc, by default 0.9999
        """

        # define optimizer
        if inference_method == "pSGLD":
            self.sampler = pSGLD(self.net.parameters(),
                                 lr=lr)
        else:
            raise ValueError("Undefined inference method")

        # define learning rate scheduler
        self.scheduler = ExponentialLR(self.sampler, gamma=gamma)

    def sample_posterior(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        num_epochs: int,
        mix_epochs: int,
        burn_in_epochs: int,
        batch_size: int = None,
        verbose: bool = True,
        print_iter: int = 10,
    ) -> None:

        if batch_size is None:
            batch_size = x.size(0)

        dataset = TensorDataset(x, y)
        dataloader = DataLoader(dataset,
                                batch_size=batch_size,
                                shuffle=True)
        # initialize the storage for posterior samples
        self.nets = []
        self.log_likelihood = []
        self.log_prior = []
        # set the mean network to training mode
        self.net.train()
        for epoch in range(num_epochs):
            nll_loss_collection = 0.0
            neg_log_prior_collection = 0.0
            for X_batch, y_batch in dataloader:

                X_batch, y_batch = (
                    X_batch.to(self.device),
                    y_batch.to(self.device),
                )
                self.sampler.zero_grad()
                pred = self.net(X_batch)
                nll_loss = NLLLoss()(pred=pred,
                                     var=self.noise_var,
                                     real=y_batch,
                                     num_scale=len(dataloader))
                prior_loss = self.net.neg_log_prior()
                loss = nll_loss + prior_loss
                loss.backward()
                self.sampler.step()
                nll_loss_collection += nll_loss.detach()
                neg_log_prior_collection += prior_loss.detach()

            self.scheduler.step()

            if verbose and (epoch + 1) % print_iter == 0:
                print(
                    f"Epoch {epoch+1}/{num_epochs}, "
                    f"NLL: {nll_loss_collection.item():.3e}, "
                    f"Neg log prior: {neg_log_prior_collection.item():.3e}"
                )

            if epoch >= burn_in_epochs and (epoch % mix_epochs == 0):
                self.nets.append(
                    copy.deepcopy(self.net.state_dict()))
                self.log_likelihood.append(-nll_loss_collection)
                self.log_prior.append(-neg_log_prior_collection)


    def predict(
        self,
        x: torch.Tensor,
        save_ppd: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict the output of the Bayesian neural network.
        Parameters
        ----------

        x : torch.Tensor
            Input data points.
        save_ppd : bool, optional
            Whether to save the posterior predictive distribution, by default
            False.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            Predicted mean and epistemic uncertainty.
        """


        self.net.eval()
        responses = []

        for state_dict in self.nets:
            # Create a fresh model instance
            temp_model = copy.deepcopy(self.net)
            temp_model.load_state_dict(state_dict)
            temp_model.to(self.device)
            temp_model.eval()
            # Disable gradient computation
            with torch.no_grad():
                y_pred = temp_model.forward(x.to(self.device), bayes_train=False)
                responses.append(y_pred)

        # Shape: (num_samples, batch_size, output_dim)
        responses = torch.stack(responses)
        # Mean across samples
        y_pred_mean = torch.mean(responses, dim=0)
        # Variance across samples
        y_pred_epistemic = torch.var(responses, dim=0)

        if save_ppd:
            self.responses = responses

        return y_pred_mean.detach(), y_pred_epistemic.detach()


class MeanNet(nn.Module):
    """an abstract class for mean networks, which can be extended to create
    various mean network architectures.
    """

    def __init__(self,
                 net: nn.Module,
                 prior_mu: float,
                 prior_sigma: float) -> None:
        super(MeanNet, self).__init__()
        """
        initialize the mean network.
        Parameters
        ----------
        net : nn.Module
            the backbone network for the mean network.
        prior_mu : torch.Tensor
            the prior mean of the weights.
        prior_sigma : torch.Tensor
            the prior standard deviation of the weights.
        """
        # network architecture
        self.net = net
        # prior parameters for the neural network parameters
        self.prior_mu = prior_mu
        self.prior_sigma = prior_sigma

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """forward pass of the mean network.

        Parameters
        ----------
        x : torch.Tensor
            input tensor.

        Returns
        -------
        torch.Tensor
            output of the mean network.
        """
        self.net.forward(x)

        return self.net.forward(x)

    def neg_log_prior(self) -> torch.Tensor:
        """
        Compute the log prior of all parameters of the backbone network.

        Returns
        -------
        torch.Tensor
            Scalar tensor containing the log prior.
        """
        # get device from network parameters
        params = list(self.net.parameters())
        if len(params) == 0:
            return torch.tensor(0.0)

        device = params[0].device
        dist = torch.distributions.Normal(
            loc=torch.tensor(self.prior_mu, device=device),
            scale=torch.tensor(self.prior_sigma, device=device),
        )

        log_prior = torch.tensor(0.0, device=device)
        for param in params:
            log_prior += dist.log_prob(param).sum()

        return -log_prior