"""Acquisition for replication-free mean-variance optimization."""

import math

from botorch.acquisition.monte_carlo import MCAcquisitionFunction
from botorch.utils.transforms import t_batch_mode_transform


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
