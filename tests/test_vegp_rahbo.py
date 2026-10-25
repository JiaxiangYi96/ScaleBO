"""Batch observation, model freshness and risk recommendations for VeGP BO."""

import unittest
from unittest.mock import patch

import torch

from ScaleBO.opts.vegp_rahbo import VeGPBayesOpt


class NoisyObjective:
    def __init__(self):
        self.calls = []

    def observe(self, X, repeats=1):
        self.calls.append((X.detach().clone(), repeats))
        # A local generator keeps the synthetic observations reproducible.
        generator = torch.Generator().manual_seed(100 + len(self.calls))
        return torch.sin(6 * X[:, :1]) + (0.05 + 0.2 * X[:, :1]) * torch.randn(
            X.shape[0], repeats, dtype=X.dtype, generator=generator,
        )


class VeGPBayesOptTests(unittest.TestCase):
    def make_optimizer(self):
        return VeGPBayesOpt(
            bounds=torch.tensor([[0.0], [1.0]], dtype=torch.double),
            num_initial_points=6, objective=NoisyObjective(), seed=17,
        )

    def test_joint_batch_loop_and_updated_recommendation(self):
        optimizer = self.make_optimizer()
        with patch.object(optimizer, "fit_models", wraps=optimizer.fit_models) as fit:
            best_x, best_y = optimizer.run(
                n_iterations=2, n_suggestions=2, beta_variance=1.7, risk_weight=1.7,
                init_config={"maxiter": 5}, gp_config={"maxiter": 5},
                var_config={"num_epochs": 3, "batch_size": 6},
                num_restarts=2, raw_samples=8, mc_samples=8,
                options={"maxiter": 5, "init_batch_limit": 8},
            )
        self.assertEqual(fit.call_count, 3)  # initial fit + one per new batch
        self.assertEqual(optimizer.train_X.shape, (10, 1))
        self.assertEqual(optimizer.train_Y.shape, (10, 1))
        self.assertEqual(len(optimizer.history_best_x), 2)
        self.assertEqual([X.shape[0] for X, _ in optimizer.objective.calls], [6, 2, 2])
        self.assertTrue(all(repeats == 1 for _, repeats in optimizer.objective.calls))
        self.assertFalse(optimizer.train_Y.requires_grad)
        self.assertTrue(((optimizer.train_X >= 0) & (optimizer.train_X <= 1)).all())
        model = optimizer.last_model
        torch.testing.assert_close(model.train_X, optimizer.train_X)
        torch.testing.assert_close(model.train_Y, optimizer.train_Y)
        self.assertIs(optimizer.last_acq.model, model)
        with torch.no_grad():
            scores = (model.posterior(optimizer.train_X).mean
                      - 1.7 * model.aleatoric_std(optimizer.train_X)).squeeze(-1)
        torch.testing.assert_close(best_y, scores.max())
        torch.testing.assert_close(best_x, optimizer.train_X[scores.argmax()])
        torch.testing.assert_close(optimizer.history_best_y[-1], best_y)
        self.assertTrue(torch.isfinite(optimizer.last_acq(optimizer.train_X[:2])).all())

    def test_observe_invalidates_fit_and_converts_dtype(self):
        optimizer = self.make_optimizer()
        optimizer._model = optimizer.last_model = object()
        optimizer.last_acq = object()
        optimizer.observe(torch.tensor([[0.4]], dtype=torch.float32),
                          torch.tensor([[0.5]], dtype=torch.float32))
        self.assertIsNone(optimizer._model)
        self.assertIsNone(optimizer.last_model)
        self.assertIsNone(optimizer.last_acq)
        self.assertEqual(optimizer.train_Y.dtype, torch.double)
        self.assertEqual(optimizer.train_X.shape, (7, 1))

    def test_invalid_batch_does_not_change_dataset(self):
        optimizer = self.make_optimizer()
        for X, Y in [(torch.tensor([[0.5]]), torch.ones(1, 2)),
                     (torch.tensor([[1.5]]), torch.ones(1, 1)),
                     (torch.tensor([[0.5]]), torch.full((1, 1), float("nan")))]:
            with self.assertRaises(ValueError):
                optimizer.observe(X, Y)
        self.assertEqual(optimizer.train_X.shape, (6, 1))
        with self.assertRaisesRegex(ValueError, "q"):
            optimizer.suggest(n_suggestions=0)

    def test_zero_iterations_and_no_retained_model(self):
        optimizer = self.make_optimizer()
        optimizer.run(
            n_iterations=0, keep_model=False,
            init_config={"maxiter": 5}, gp_config={"maxiter": 5},
            var_config={"num_epochs": 2},
        )
        self.assertIsNotNone(optimizer.best)
        self.assertEqual(len(optimizer.history_best_y), 0)
        self.assertEqual(len(optimizer.objective.calls), 1)
        self.assertIsNone(optimizer.last_model)
        self.assertIsNone(optimizer.last_acq)
        self.assertIsNone(optimizer._model)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
