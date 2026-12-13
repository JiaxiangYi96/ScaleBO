# ------------------ Beginning of Reference Python Module ---------------------
""" This is the implementation of the risk-averse upper confidence bound (RAUCB)
acquisition function, which is designed for risk-averse Bayesian optimization
with heteroscedastic noise.

Reference:
---------
- https://github.com/Avidereta/risk-averse-hetero-bo.git

- Makarova, A., Usmanova, I., Bogunovic, I., & Krause, A. (2021).
Risk-averse heteroscedastic bayesian optimization.
Advances in Neural Information Processing Systems, 34, 17235-17245.

"""
#
#                                                                       Modules
# =============================================================================
# import Variable
import torch

from torch import Tensor
from typing import Union
from botorch.models.model import Model
from botorch.acquisition.analytic import AnalyticAcquisitionFunction
from botorch.utils.transforms import t_batch_mode_transform


class RiskAverseUCB(AnalyticAcquisitionFunction):
    r"""Single-outcome Risk-averse Upper Confidence Bound (RAUCB).

    Analytic upper confidence bound that comprises of the posterior mean plus an
    additional term: the posterior standard deviation weighted by a trade-off
    parameter, `beta`. Only supports the case of `q=1` (i.e. greedy, non-batch
    selection of design points). The model must be single-outcome.

    `RAUCB(x) = mu(x) + sqrt(beta) * sigma(x)`, where `mu` and `sigma` are the
    posterior mean and standard deviation, respectively.

    Example:
        model = SingleTaskGP(train_X, train_Y)
        RAHBO = RiskAverseUCB(model, beta=0.2)
        rahbo = RAHBO(test_X)
    """

    def __init__(
            self,
            model_mean: Model,
            model_variance: Model,
            beta: Union[float, Tensor],
            beta_variance: Union[float, Tensor],
            gamma: Union[float, Tensor],
    ) -> None:
        """Risk averse single-outcome Upper Confidence Bound.

        Parameters
        ----------
        model : Model
            A fitted single-outcome GP model (must be in batch mode if
            candidate sets X will be).
        beta : float or Tensor
            Either a scalar or a one-dim tensor with `b` elements (batch mode)
            representing the trade-off parameter between mean and covariance.
        model_variance : Model
            A fitted single-outcome GP model (must be in batch mode if
            candidate sets X will be).
        beta_variance : float or Tensor
            Either a scalar or a one-dim tensor with `b` elements (batch mode)
            representing the trade-off parameter between mean and covariance.
        gamma : float or Tensor
            Either a scalar or a one-dim tensor with `b` elements (batch mode)
            representing the trade-off parameter between function optimization
            and variance proxy of noise.
        """
        super().__init__(model=model_mean)
        self.model_variance = model_variance
        if not torch.is_tensor(beta):
            beta = torch.tensor([beta])
        self.register_buffer("beta", beta)
        if not torch.is_tensor(beta_variance):
            beta_variance = torch.tensor([beta_variance])
        self.register_buffer("beta_variance", beta_variance)
        if not torch.is_tensor(gamma):
            gamma = torch.tensor([gamma])
        self.register_buffer("gamma", gamma)


    @t_batch_mode_transform(expected_q=1)
    def forward(self, X: Tensor) -> Tensor:
        """Evaluate the Upper Confidence Bound on the candidate set X.

        Parameters
        ----------
        X : Tensor
            A `(b) x 1 x d`-dim Tensor of `(b)` t-batches of `d`-dim design
            points each.

        Returns
        -------
        Tensor
            A `(b)`-dim Tensor of Upper Confidence Bound values at the given
            design points `X`.
        """

        # get the mean and variance of the function model
        beta = self.beta.to(X)
        mean, sigma = self._mean_and_sigma(X=X)
        batch_shape = X.shape[:-2]
        mean = mean.reshape(batch_shape)
        delta = beta.sqrt() * sigma.reshape(batch_shape)

        beta_variance = self.beta_variance.to(X)

        ## get the mean and variance of the variance proxy model
        posterior_variance = self.model_variance.posterior(X=X)
        mean_variance = posterior_variance.mean.view(batch_shape)
        variance_variance = posterior_variance.variance.view(batch_shape)
        delta_variance = (beta_variance.expand_as(variance_variance) * variance_variance).sqrt()

        # ucb = ucb_f - gamma*lcb_{rho}
        gamma = self.gamma.to(X)
        return (mean + delta - gamma.expand_as(mean_variance) * (mean_variance - delta_variance))
