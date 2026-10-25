"""Numerical checks for the VeGP training diagonal and uncertainty interfaces."""

import unittest

import torch
from botorch.acquisition import UpperConfidenceBound
from gpytorch.likelihoods import FixedNoiseGaussianLikelihood, GaussianLikelihood

from ScaleBO.acquisitions.vebnn_ucb import VeBNNUCB
from ScaleBO.models.vegp import SingleTaskVeGP


class VeGPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        generator = torch.Generator().manual_seed(123)
        cls.X = 2 + 3 * torch.rand(12, 2, generator=generator, dtype=torch.double)
        cls.Y = 10 + 4 * torch.sin(cls.X[:, :1]) + cls.X[:, 1:2]
        cls.model = SingleTaskVeGP(cls.X, cls.Y).fit(
            init_config={"maxiter": 25},
            var_config={"num_epochs": 15, "batch_size": 6},
            gp_config={"maxiter": 25},
        )

    def test_noise_is_on_training_covariance_diagonal(self):
        model = self.model
        self.assertIsInstance(model.homo_gp.likelihood, GaussianLikelihood)
        self.assertIsInstance(model.gp.likelihood, FixedNoiseGaussianLikelihood)
        normalized_X = model.input_transform(self.X)
        latent = model.gp(normalized_X)
        observed = model.gp.likelihood(latent)
        difference = observed.covariance_matrix - latent.covariance_matrix
        torch.testing.assert_close(difference, torch.diag(model.estimated_noise.squeeze(-1)))
        expected = (model.aleatoric_std(self.X) / model.outcome_transform.stdvs).square()
        torch.testing.assert_close(model.estimated_noise, expected)
        self.assertFalse(model.estimated_noise.requires_grad)

    def test_original_units_and_predictive_variance_decomposition(self):
        model = self.model
        X = self.X[:3].reshape(3, 1, 2)
        latent = model.posterior(X)
        observed = model.posterior(X, observation_noise=True)
        mean, epistemic_std = model.epistemic_distribution(X)
        self.assertEqual(mean.shape, (3, 1, 1))
        torch.testing.assert_close(mean, latent.mean)
        torch.testing.assert_close(epistemic_std.square(), latent.variance)
        torch.testing.assert_close(observed.mean, latent.mean)
        torch.testing.assert_close(observed.variance - latent.variance, model.aleatoric_std(X).square())
        normalized = model.input_transform(X)
        raw_posterior = model.gp.posterior(normalized)
        expected_mean = raw_posterior.mean * model.outcome_transform.stdvs + model.outcome_transform.means
        torch.testing.assert_close(latent.mean, expected_mean)
        explicit = model.posterior(X, observation_noise=torch.full((3, 1, 1), 2.0, dtype=X.dtype))
        torch.testing.assert_close(explicit.variance - latent.variance, torch.full_like(latent.variance, 2.0))

    def test_noise_and_acquisition_keep_input_gradients(self):
        X = self.X[:4].reshape(2, 2, 2).clone().requires_grad_(True)
        noise = self.model.aleatoric_std(X)
        gradient, = torch.autograd.grad(noise.sum(), X)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().max().item(), 0)
        acquisition = VeBNNUCB(self.model)
        utility = acquisition(X)
        self.assertEqual(utility.shape, (2,))
        gradient, = torch.autograd.grad(utility.sum(), X)
        self.assertTrue(torch.isfinite(gradient).all())
        analytic = UpperConfidenceBound(self.model, beta=1.0)
        self.assertEqual(analytic(X[:, :1]).shape, (2,))

    def test_queries_do_not_change_transform_statistics(self):
        bounds = self.model.input_transform.bounds.clone()
        means = self.model.outcome_transform.means.clone()
        self.model.posterior(self.X + 100)
        torch.testing.assert_close(self.model.input_transform.bounds, bounds)
        torch.testing.assert_close(self.model.outcome_transform.means, means)

    def test_unfitted_predictions_raise(self):
        model = SingleTaskVeGP(self.X, self.Y)
        with self.assertRaisesRegex(RuntimeError, "fit"):
            model.posterior(self.X)


if __name__ == "__main__":
    unittest.main()
