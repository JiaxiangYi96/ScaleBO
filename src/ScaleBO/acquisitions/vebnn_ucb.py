"""Monte Carlo UCB acquisition for VeBNN models.

This acquisition scores candidates with

    f(x) + a * sigma_f(x) - b * sigma_a(x),

where ``f`` and ``sigma_f`` are estimated from posterior samples and
``sigma_a`` is the aleatoric standard deviation predicted by the model. When
the model returns a BoTorch ``EnsemblePosterior``, the stored ensemble values
are used directly if no sampler is supplied.
"""

import math
from typing import Optional, Union

import torch
from botorch.acquisition.monte_carlo import MCAcquisitionFunction
from botorch.acquisition.objective import MCAcquisitionObjective, PosteriorTransform
from botorch.models.model import Model
from botorch.sampling.base import MCSampler
from botorch.utils.transforms import t_batch_mode_transform
from torch import Tensor


class VeBNNUCB(MCAcquisitionFunction):
    r"""Monte Carlo UCB for VeBNN models with aleatoric risk penalty.

    This acquisition supports batch candidate optimization with ``q >= 1``.
    For a candidate set ``X`` it estimates the per-candidate utility

        ``mean_f(X) + a * std_f(X) - b * sigma_a(X)``

    from Monte Carlo posterior samples. For ``q > 1``, it uses a sample-wise
    maximum across the candidates, matching the joint batch style used by
    BoTorch's MC acquisitions. The model is expected to expose an
    ``aleatoric_std(X)`` method, as ``SingleTaskVeBNN`` does.
    """

    def __init__(
        self,
        model: Model,
        beta_mean: Union[float, Tensor] = 1.0,
        beta_variance: Union[float, Tensor] = 1.0,
        sampler: Optional[MCSampler] = None,
        objective: Optional[MCAcquisitionObjective] = None,
        posterior_transform: Optional[PosteriorTransform] = None,
    ) -> None:
        """Initialize the acquisition function.

        Parameters
        ----------
        model : Model
            A fitted BoTorch-style model. For VeBNN usage, this should provide
            posterior samples through ``posterior(X)`` and aleatoric uncertainty
            through ``aleatoric_std(X)``.
        beta_mean : float or Tensor
            Weight on epistemic posterior standard deviation ``sigma_f``.
        beta_variance : float or Tensor
            Weight on aleatoric standard deviation ``sigma_a``.
        sampler : MCSampler, optional
            BoTorch Monte Carlo sampler. If omitted for an ensemble posterior,
            the stored ensemble values are used directly; otherwise BoTorch
            creates a default sampler for the model posterior.
        objective : MCAcquisitionObjective, optional
            Objective used to scalarize posterior samples. Defaults to
            BoTorch's identity objective for single-output models.
        posterior_transform : PosteriorTransform, optional
            Optional posterior transform passed to ``model.posterior``.
        """
        super().__init__(
            model=model,
            sampler=sampler,
            objective=objective,
            posterior_transform=posterior_transform,
        )
        if not torch.is_tensor(beta_mean):
            beta_mean = torch.tensor(float(beta_mean))
        if not torch.is_tensor(beta_variance):
            beta_variance = torch.tensor(float(beta_variance))
        self.register_buffer("beta_mean", beta_mean)
        self.register_buffer("beta_variance", beta_variance)

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        """Evaluate the acquisition value for a candidate set.

        Parameters
        ----------
        X : Tensor
            A ``batch_shape x q x d`` tensor of candidate points.

        Returns
        -------
        Tensor
            A ``batch_shape`` tensor of acquisition values. When ``q > 1``, the
            value is the MC expectation of the best utility in each q-batch.
        """
        posterior = self.model.posterior(
            X=X,
            posterior_transform=self.posterior_transform,
        )
        if self.sampler is None and hasattr(posterior, "values"):
            samples = posterior.values.movedim(-3, 0)
        else:
            samples = self.get_posterior_samples(posterior)
        objective_samples = self.objective(samples, X=X)

        mean_f = objective_samples.mean(dim=0)
        sigma_a = self.model.aleatoric_std(X).squeeze(-1)

        beta_mean = self._reshape_weight(self.beta_mean.to(X), target=mean_f)
        beta_variance = self._reshape_weight(self.beta_variance.to(X), target=mean_f)
        sigma_f_samples = math.sqrt(math.pi / 2) * (objective_samples - mean_f).abs()
        utility_samples = mean_f + beta_mean * sigma_f_samples - beta_variance * sigma_a
        return utility_samples.max(dim=-1).values.mean(dim=0)

    @staticmethod
    def _reshape_weight(weight: Tensor, target: Tensor) -> Tensor:
        """Allow scalar or batch-shaped weights to broadcast over q."""
        if weight.ndim > 0 and weight.shape == target.shape[:-1]:
            return weight.unsqueeze(-1)
        return weight
