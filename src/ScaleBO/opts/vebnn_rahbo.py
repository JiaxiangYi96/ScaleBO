import torch
from botorch.optim import optimize_acqf
from torch.quasirandom import SobolEngine
import time
import torch.nn as nn

import warnings

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.double)
from typing import Tuple, Callable, List, Dict

# local imports
from ScaleBO.acquisitions.vebnn_ucb import VeBNNUCB
from ScaleBO.models.vebnn import SingleTaskVeBNN
from VeBNN.networks import MeanNet, GammaVarNet
from botorch.models.transforms import Normalize

class VeBNNBayesOpt:
    def __init__(self,
                 bounds: torch.Tensor,
                 num_initial_points: int = 5,
                 objective: Callable = None,
                 device: torch.device = torch.device("cpu"),
                 initial_sampling: str = 'lhs',
                 mean_net: MeanNet = None,
                 var_net: GammaVarNet = None,
                 seed: int = 42,
                 ):
        # device
        self.device = device
        self.seed = seed
        # define the neural network architecture for VeBNN
        if mean_net is None:
            self.mean_net = MeanNet(
                            net=nn.Sequential(
                                nn.Linear(bounds.shape[1], 50),
                                nn.Tanh(),
                                nn.Linear(50, 50),
                                nn.Tanh(),
                                nn.Linear(50, 1),
                            ),
                            prior_mu=0.0,
                            prior_sigma=1.0,
                        )
        else:
            self.mean_net = mean_net
        if var_net is None:
            self.var_net = GammaVarNet(
                            net=nn.Sequential(
                                nn.Linear(bounds.shape[1], 5),
                                nn.Tanh(),
                                nn.Linear(5, 2 * 1),
                            ),
                            prior_mu=0.0,
                            prior_sigma=1.0,
                        )
        else:
            self.var_net = var_net
        # training data
        self.train_X: torch.Tensor = None
        self.train_Y: torch.Tensor = None
        # save the final models
        self.last_model = None
        self.last_acq = None
        # information of the optimization problem
        self.bounds = bounds.to(device) # shape: (2, d)
        self.objective = objective # callable objective function
        # configuration of initial points
        self.num_initial_points = num_initial_points
        # initial dataset
        self._initialize(initial_sampling)
        # initiate the best record, which will be updated in each iteration
        self.best: Tuple[torch.Tensor, torch.Tensor] = None
        self.history_best_y : List[torch.Tensor] = []
        self.history_best_x : List[torch.Tensor] = []


    def run(self,n_iterations: int = 10,
                n_suggestions: int = 10,
                keep_model: bool = True,
                beta_mean: float = 1.0,
                beta_variance: float = 1.0,
                init_config = {
                "loss_name": "MSE",
                "optimizer_name": "Adam",
                "lr": 1e-3,
                "weight_decay": 1e-6,
                "num_epochs": 2000,      # warm-up epochs
                "batch_size": 64,
                "verbose": False,
                "print_iter": 50,
                "split_ratio": 0.8,
            },
            var_config = {
                "optimizer_name": "Adam",
                "lr": 1e-2,
                "num_epochs": 10000,
                "batch_size": 64,
                "verbose": False,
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
                "verbose": False,
                "print_iter": 100,
            }
            ) -> Tuple[torch.Tensor, torch.Tensor]:
        """ run the Bayesian Optimization loop
        """
        for ii in range(n_iterations):
            # suggest new points
            candidates = self.suggest(
                n_suggestions=n_suggestions,
                keep_model=keep_model,
                beta_mean=beta_mean,
                beta_variance = beta_variance,
                init_config=init_config,
                var_config=var_config,
                sampler_config=sampler_config,
                )
            # evaluate the objective function, repeat once for VeBNN.
            new_Y = self.objective.observe(candidates,repeats=1).to(self.device)
            print(f"Iteration {ii+1}/{n_iterations}")
            # print the shape of the new candidates and their function values
            print(f"New candidates shape: {candidates.shape}, New function values shape: {new_Y.shape}")
            # observe new data
            self.observe(candidates, new_Y)
            # update the best record
            current_best_x, current_best_y = self._best_scheme_by_prediction()
            self.history_best_y.append(current_best_y)
            self.history_best_x.append(current_best_x)
            # update best
            self.best = (current_best_x, current_best_y)
            # print progress
            print(f"[Iter]: {ii}, best y: {self.best[1].item():.4f}, current best y: {current_best_y.item():.4f}")

        #save all the evaluated points and their function values
        self.all_evaluated_X = self.train_X
        self.all_evaluated_Y = self.train_Y

        return self.best

    def fit_models(self,
                   init_config: Dict = None,
                   var_config = None,
                   sampler_config = None,
                   ):
        """Fit and return the surrogate model on the current observations."""
        model  = SingleTaskVeBNN(
                    train_X=self.train_X,
                    train_Y=self.train_Y,
                    mean_net=self.mean_net,
                    input_transform=Normalize(d=self.bounds.shape[1],
                                               bounds=self.bounds),
                    var_net=self.var_net,
                    device=torch.device("cpu"),
                    seed=self.seed,
                )
        model.fit(
                init_config=init_config,
                var_config=var_config,
                sampler_config=sampler_config,
            )
        return model


    def suggest(self,
                n_suggestions: int = 10,
                keep_model: bool = False,
                beta_mean: float = 1.0,
                beta_variance: float = 1.0,
                init_config: dict = None,
                var_config: dict = None,
                sampler_config: dict = None) -> torch.Tensor:
        start_time =  time.time()
        model = self.fit_models(init_config=init_config,
                                var_config=var_config,
                                sampler_config=sampler_config)
        # record the time taken to fit the model
        fit_time = time.time() - start_time
        # get the current best function value
        start_time = time.time()
        acq_function = VeBNNUCB(model=model,
                                beta_mean=beta_mean,
                                beta_variance=beta_variance,
                             )
        candidates, _ = optimize_acqf(
            acq_function=acq_function,
            bounds=self.bounds,
            q=n_suggestions,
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
            self.last_model = model
            self.last_acq = acq_function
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
                new_Y: torch.Tensor,):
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
                                seed=self.seed)
            self.train_X = sobol.draw(self.num_initial_points).to(self.device)
            self.train_X = self.bounds[0] + (self.bounds[1] - self.bounds[0]) * self.train_X
        else:
            raise NotImplementedError(f"{sampling_cls}' is not implemented.")

        self.train_Y = self.objective.observe(self.train_X,repeats=1).to(self.device)


    def _best_scheme_by_prediction(self):
        """ get the current best point and its function value based on the model prediction
        """
        pred_mean, _ = self.last_model.epistemic_distribution(self.train_X)
        pred_aleatoric_std = self.last_model.aleatoric_std(self.train_X)

        # UCB scheme
        pred_ucb = pred_mean - 1.96 * pred_aleatoric_std
        # maximum of UCB is the best point
        best_idx = torch.argmax(pred_ucb)
        best_x = self.train_X[best_idx]
        best_y = pred_ucb[best_idx]
        return best_x, best_y