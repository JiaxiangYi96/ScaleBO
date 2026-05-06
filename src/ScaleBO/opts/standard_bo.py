import torch
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition import (LogExpectedImprovement,
                                 ExpectedImprovement,
                                 ProbabilityOfImprovement,
                                 UpperConfidenceBound)
from botorch.acquisition.monte_carlo import (qExpectedImprovement,
                                             qProbabilityOfImprovement,
                                             qUpperConfidenceBound)

from botorch.acquisition import qLogExpectedImprovement
from botorch.optim import optimize_acqf
from torch.quasirandom import SobolEngine
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.models.transforms import Standardize, Normalize
from gpytorch.likelihoods import FixedNoiseGaussianLikelihood
from ScaleBO.models.standard_bnn import SingleTaskBNN
import time
from torch import nn

import warnings
warnings.filterwarnings("ignore")
# set the precision
torch.set_default_dtype(torch.double)
from typing import Tuple, Callable, List, Dict
from VeBNN.networks import MeanNet

class BayesOpt:
    """Bayesian optimization is implemented through this class. The default
    optimization loop is based on a maximization noiseless problem in order to
    adapt to the Monte Carlo acquisition functions in BoTorch.
    If you are dealing with a minimization problem, you can simply negate
    the objective function by yourself.
    """
    def __init__(self,
                 bounds: torch.Tensor,
                 num_initial_points: int = 5,
                 objective: Callable = None,
                 device: torch.device = torch.device("cpu"),
                 initial_sampling: str = 'sobol',
                 seed: int = 42,
                 network: MeanNet = None,
                 bnn_kwargs: Dict[str, int] = {"inference_method": "pSGLD",
                                      "lr": 0.01,
                                      "num_epochs": 2000,
                                      "burn_in_epochs": 1000,
                                      "mix_epochs": 100,
                                      "batch_size": 256,}
                 ):
        # device
        self.device = device
        self.seed = seed # mainly for the initial sampling
        self.train_X: torch.Tensor = None
        self.train_Y: torch.Tensor = None
        ## setting of BNN in case bnn is used as the surrogate model
        self.network = network
        self.bnn_kwargs = bnn_kwargs
        # for visualization and debugging purpose
        self.last_model = None
        self.last_acq = None
        # information of the optimization problem
        self.bounds = bounds.to(device) # shape: (2, d)
        self.objective = objective # callable objective function
        # configuration of initial points
        self.num_initial_points = num_initial_points
        # initial dataset
        self._initialize(initial_sampling)
        # log info for Bayesian Optimization
        self.best: Tuple[torch.Tensor, torch.Tensor] \
            = (self.train_X[torch.argmax(self.train_Y)],
               self.train_Y.max())
        self.history_best_y : List[torch.Tensor] = \
            [self.train_Y.max()]
        self.history_best_x : List[torch.Tensor] = \
            [self.train_X[torch.argmax(self.train_Y)]]

    def run(self,
            n_suggestions: int = 1,
            n_iterations: int = 10,
            noise_level: float = 1e-6,
            acq_type: str = 'ucb',
            model: str = 'GP',
            ) -> Tuple[torch.Tensor, torch.Tensor]:
        """ run the Bayesian Optimization loop
        """
        for ii in range(n_iterations):
            # suggest new points
            candidates = self.suggest(n_suggestions=n_suggestions,
                                      noise_level=noise_level,
                                      acq_type=acq_type,
                                      model=model)
            # evaluate the objective function
            new_Y = self.objective(candidates).to(self.device)
            # observe new data
            self.observe(candidates, new_Y)
            # update the best record
            current_best_y = self.train_Y.max()
            current_best_x = self.train_X[torch.argmax(self.train_Y)]
            self.history_best_y.append(current_best_y)
            self.history_best_x.append(current_best_x)
            # update best
            if current_best_y > self.best[1]:
                self.best = (current_best_x, current_best_y)
            # print progress
            print(f"[Iter]: {ii}, best y: {self.best[1].item():.4f}, "
                  f"new best y: {new_Y.max().item():.4f}")

        #save all the evaluated points and their function values
        self.all_evaluated_X = self.train_X
        self.all_evaluated_Y = self.train_Y

        return self.best

    def fit_model(self,
                  noise_level: float = 1e-6,
                  model: str = 'GP',
                  ):
        """Fit and return the surrogate model on the current observations."""
        if model == 'GP':
            fitted_model = SingleTaskGP(
                train_X=self.train_X, # shape: (n, d)
                train_Y=self.train_Y, # shape: (n, 1)
                likelihood= FixedNoiseGaussianLikelihood(
                    noise=noise_level*torch.ones_like(self.train_Y).squeeze(-1),
                ),
                outcome_transform=Standardize(m=1),
                input_transform=Normalize(d=self.bounds.shape[1],
                                          bounds=self.bounds),
            )
            mll = ExactMarginalLogLikelihood(fitted_model.likelihood, fitted_model)
            fit_gpytorch_mll(mll)
        elif model == 'BNN':
            # try to fit the BNN model
            # track whether the self.network is None, if it is None, we will initialize a new MeanNet with a simple MLP backbone
            if self.network is None:
                raise ValueError("The network for BNN is not provided.Please provide a MeanNet instance when initializing the BayesOpt class.")
            else:
                fitted_model = SingleTaskBNN(
                    train_X=self.train_X,
                    train_Y=self.train_Y,
                    net=self.network,
                    inference_method=self.bnn_kwargs["inference_method"],
                    noise_level=noise_level,
                    lr=self.bnn_kwargs["lr"],
                    input_transform=Normalize(d=self.bounds.shape[1],
                                            bounds=self.bounds),
                    outcome_transform=Standardize(m=1),
                    device=self.device,
                    seed=self.seed,
                )
            fitted_model = fitted_model.fit(
                num_epochs=self.bnn_kwargs["num_epochs"],
                burn_in_epochs=self.bnn_kwargs["burn_in_epochs"],
                mix_epochs=self.bnn_kwargs["mix_epochs"],
                batch_size=self.bnn_kwargs["batch_size"],
            )
        else:
            raise NotImplementedError(f"{model} is not implemented.")

        return fitted_model


    def suggest(self,
                n_suggestions: int = 1,
                noise_level: float = 1e-6,
                acq_type: str = 'ucb',
                model: str = 'GP',
                keep_model: bool = False) -> torch.Tensor:
        start_time =  time.time()
        model = self.fit_model(noise_level=noise_level,
                               model=model)
        # record the time taken to fit the model
        fit_time = time.time() - start_time
        # get the current best function value

        best_f = self.train_Y.max()
        start_time = time.time()
        acq = self._get_acq_function(acq_type=acq_type,
                                     model=model,
                                     best_f=best_f,
                                     q=n_suggestions)

        candidates, _ = optimize_acqf(
            acq_function=acq,
            bounds=self.bounds,
            q=n_suggestions,
            num_restarts=5,
            raw_samples=2048,
            options={"batch_limit": 5,
                     "maxiter": 500,
                     "init_batch_limit": 128},
        )
        print(f"Suggested candidates: {candidates.shape}")
        # record the time taken to optimize the acquisition function
        optimize_time = time.time() - start_time
        print("===========================================================")
        print(f"Time fit: {fit_time:.2f}s, time optimize: {optimize_time:.2f}s")
        if keep_model:
            self.last_model = model
            self.last_acq = acq
        else:
            self.last_model = None
            self.last_acq = None
            # delete model to save memory
            del model
        # clear the cuda cache if using GPU
        if self.device.type != "cpu":
            torch.cuda.empty_cache()
        return candidates

    def observe(self,
                new_X: torch.Tensor,
                new_Y: torch.Tensor):
        self.train_X = torch.cat([self.train_X, new_X], dim=0)
        self.train_Y = torch.cat([self.train_Y, new_Y], dim=0)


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
                                seed=self.seed,)
            self.train_X = sobol.draw(self.num_initial_points).to(self.device)
            self.train_X = self.bounds[0] + (self.bounds[1] - self.bounds[0]) * self.train_X
        else:
            raise NotImplementedError(f"{sampling_cls}' is not implemented.")

        self.train_Y = self.objective(self.train_X).to(self.device)

    @staticmethod
    def _get_acq_function(acq_type: str,
                          model: SingleTaskGP,
                          best_f: torch.Tensor,
                          q: int = 1):
        """ get the acquisition function

        Parameters
        ----------
        acq_type : str
            type of the acquisition function
        model : SingleTaskGP
            the GP model
        best_f : torch.Tensor
            the current best function value

        Raises
        ------
        NotImplementedError
            If the specified acq_type is not implemented

        Returns
        -------
        _type_
            the acquisition function
        """
        if q > 1:
            if acq_type == 'log_ei':
                acq = qLogExpectedImprovement(model=model,
                                             best_f=best_f)
            elif acq_type == 'ei':
                acq = qExpectedImprovement(model=model,
                                          best_f=best_f,)
            elif acq_type == 'pi':
                acq = qProbabilityOfImprovement(model=model,
                                                best_f=best_f)
            elif acq_type == 'ucb':
                acq = qUpperConfidenceBound(model=model,
                                            beta=2.0,)
            else:
                raise NotImplementedError(f"{acq_type}' is not implemented.")
            return acq
        elif q == 1:

            if acq_type == 'log_ei':
                acq = LogExpectedImprovement(model=model,
                                            best_f=best_f,)
            elif acq_type == 'ei':
                acq = ExpectedImprovement(model=model,
                                        best_f=best_f,)
            elif acq_type == 'pi':
                acq = ProbabilityOfImprovement(model=model,
                                            best_f=best_f,)
            elif acq_type == 'ucb':
                acq = UpperConfidenceBound(model=model,
                                        beta=2.0,)
            else:
                raise NotImplementedError(f"{acq_type}' is not implemented.")
        else:
            raise ValueError(f"q must be a positive integer, but got {q}.")

        return acq
