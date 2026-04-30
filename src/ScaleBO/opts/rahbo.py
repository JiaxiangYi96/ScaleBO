import torch
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from botorch.optim import optimize_acqf
from torch.quasirandom import SobolEngine
from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood
from gpytorch.likelihoods import FixedNoiseGaussianLikelihood
import time
from ScaleBO.acquisitions.risk_averse_ucb import RiskAverseUCB
from botorch.models.transforms import Normalize
import warnings
warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.double)
from typing import Tuple, Callable, List

class RiskAverseBayesOpt:
    def __init__(self,
                 bounds: torch.Tensor,
                 num_initial_points: int = 5,
                 objective: Callable = None,
                 device: torch.device = torch.device("cpu"),
                 initial_sampling: str = 'lhs',
                 sample_repeats: int = 5,
                 seed: int = 0,
                 ):
        # device
        self.device = device
        self.seed = seed
        # training data
        self.train_X: torch.Tensor = None
        self.train_Y_mean: torch.Tensor = None
        self.train_Y_var: torch.Tensor = None
        # save the final models
        self.last_mean_model = None
        self.last_variance_model = None
        self.last_acq = None
        # information of the optimization problem
        self.sample_repeats = sample_repeats
        self.bounds = bounds.to(device) # shape: (2, d)
        self.objective = objective # callable objective function
        # configuration of initial points
        self.num_initial_points = num_initial_points
        # initial dataset
        self._initialize(initial_sampling)
        self.best: Tuple[torch.Tensor, torch.Tensor] \
            = (self.train_X[torch.argmax(self.train_Y_mean - 2 * torch.sqrt(self.train_Y_var))],
               (self.train_Y_mean - 2 * torch.sqrt(self.train_Y_var)).max())
        self.history_best_y : List[torch.Tensor] = \
            [(self.train_Y_mean - 2 * torch.sqrt(self.train_Y_var)).max()]
        self.history_best_x : List[torch.Tensor] = \
            [self.train_X[torch.argmax(self.train_Y_mean - 2 * torch.sqrt(self.train_Y_var))]]


    def run(self,n_iterations: int = 10,
                keep_model: bool = False,
                beta_mean: float = 1.0,
                beta_variance: float = 1.0,
                gamma: float = 1.0
            ) -> Tuple[torch.Tensor, torch.Tensor]:
        """ run the Bayesian Optimization loop
        """
        for ii in range(n_iterations):
            # suggest new points
            candidates = self.suggest(keep_model=keep_model,
                                      beta_mean=beta_mean,
                                      beta_variance = beta_variance,
                                      gamma=gamma,
                                      )
            # evaluate the objective function
            new_Y = self.objective.observe(candidates,
                                            repeats=self.sample_repeats).to(self.device)
            new_Y_mean = new_Y.mean(dim=1, keepdim=True)
            new_Y_var = new_Y.var(dim=1, keepdim=True)
            # observe new data
            self.observe(candidates, new_Y_mean, new_Y_var)
            # update the best record
            current_best_y = (self.train_Y_mean - 2 * torch.sqrt(self.train_Y_var)).max()
            current_best_x = self.train_X[torch.argmax(self.train_Y_mean - 2 * torch.sqrt(self.train_Y_var))]
            self.history_best_y.append(current_best_y)
            self.history_best_x.append(current_best_x)
            # update best
            if current_best_y > self.best[1]:
                self.best = (current_best_x, current_best_y)
            # print progress
            print(f"[Iter]: {ii}, best y: {self.best[1].item():.4f}, current best y: {current_best_y.item():.4f}")

        #save all the evaluated points and their function values
        self.all_evaluated_X = self.train_X
        self.all_evaluated_Y_mean = self.train_Y_mean
        self.all_evaluated_Y_var = self.train_Y_var

        return self.best

    def fit_models(self,):
        """Fit and return the surrogate model on the current observations."""
        # Fit the mean model
        mean_model = SingleTaskGP(
            train_X=self.train_X, # shape: (n, d)
            train_Y=self.train_Y_mean, # shape: (n, 1)
            likelihood= FixedNoiseGaussianLikelihood(
                noise=self.train_Y_var, # variance of the noise, shape: (n, 1)
            ),
            input_transform=Normalize(d=self.bounds.shape[1],
                                        bounds=self.bounds) # input normalization
        )
        mll_mean = ExactMarginalLogLikelihood(mean_model.likelihood, mean_model)
        fit_gpytorch_mll(mll_mean)

        # fit for the variance proxy model.
        variance_model = SingleTaskGP(
            train_X=self.train_X, # shape: (n, d)
            train_Y=self.train_Y_var, # shape: (n, 1)
            input_transform=Normalize(d=self.bounds.shape[1],
                                        bounds=self.bounds) # input normalization
        )
        mll_variance = ExactMarginalLogLikelihood(variance_model.likelihood, variance_model)
        fit_gpytorch_mll(mll_variance)

        return mean_model, variance_model


    def suggest(self,
                keep_model: bool = False,
                beta_mean: float = 1.0,
                beta_variance: float = 1.0,
                gamma: float = 1.0) -> torch.Tensor:
        start_time =  time.time()
        mean_model, variance_model = self.fit_models()
        # record the time taken to fit the model
        fit_time = time.time() - start_time
        # get the current best function value
        start_time = time.time()
        acq_function = RiskAverseUCB(model_mean=mean_model,
                                     model_variance=variance_model,
                                     beta=beta_mean,
                                     beta_variance=beta_variance,
                                     gamma=gamma)
        candidates, _ = optimize_acqf(
            acq_function=acq_function,
            bounds=self.bounds,
            q=1,
            num_restarts=5,
            raw_samples=2048,
            options={"batch_limit": 5,
                     "maxiter": 1000,
                     "init_batch_limit": 128},
        )
        # record the time taken to optimize the acquisition function
        optimize_time = time.time() - start_time
        print("===========================================================")
        print(f"Time fit: {fit_time:.2f}s, time optimize: {optimize_time:.2f}s")
        if keep_model:
            self.last_mean_model = mean_model
            self.last_variance_model = variance_model
            self.last_acq = acq_function
        else:
            self.last_mean_model = None
            self.last_variance_model = None
            self.last_acq = None
            # delete model to save memory
            del mean_model, variance_model
        # clear the cuda cache if using GPU
        if self.device.type != "cpu":
            torch.cuda.empty_cache()
        return candidates

    def observe(self,
                new_X: torch.Tensor,
                new_Y_mean: torch.Tensor,
                new_Y_var: torch.Tensor):
        self.train_X = torch.cat([self.train_X, new_X], dim=0)
        self.train_Y_mean = torch.cat([self.train_Y_mean, new_Y_mean], dim=0)
        self.train_Y_var = torch.cat([self.train_Y_var, new_Y_var], dim=0)



    def _initialize(self, sampling_cls: str = 'sobol'):
        """ initialize the Bayesian Optimization

        Parameters
        ----------
        sampling_cls : str, optional
            initial sampling method by default 'sobol'

        Raises
        ------
        NotImplementedError
            If the specified sampling_cls is not implemented
        """

        if sampling_cls == 'sobol':
            sobol = SobolEngine(dimension=self.bounds.shape[1],
                                scramble=True,
                                seed=self.seed)
            self.train_X = sobol.draw(self.num_initial_points).to(self.device)
            self.train_X = self.bounds[0] + (self.bounds[1] - self.bounds[0]) * self.train_X
        else:
            raise NotImplementedError(f"{sampling_cls}' is not implemented.")

        train_Y = self.objective.observe(self.train_X,repeats=self.sample_repeats).to(self.device)
        self.train_Y_mean = train_Y.mean(dim=1, keepdim=True)
        self.train_Y_var = train_Y.var(dim=1, keepdim=True)
