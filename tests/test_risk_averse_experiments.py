"""Statistical definitions, raw budgets, reporting isolation and runnable algorithms."""

from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ScaleBO.risk_averse_experiments.accuracy import (
    evaluate_run, mean_variance, reference_optimum, summarize, true_properties, validate_run,
)
from ScaleBO.risk_averse_experiments.common import ExperimentConfig, METHODS
from ScaleBO.risk_averse_experiments.engine import (
    MeanVarianceUCB, ReplicatedUCB, _replication_count, run_experiment,
)


def synthetic_run(seed=0, x=0.25, method="vegp"):
    """A small, explicit saved run; its recommendation need not be oracle best."""
    from dataclasses import asdict

    config = ExperimentConfig.for_problem("sine", "smoke", seed=seed)
    queries = [{"x": [0.25], "y": [0.1], "repeats": 1} for _ in range(20)]
    queries[0]["x"] = [x]
    return {"schema": "scalebo.mv_run.v1", "method": method, "config": asdict(config),
            "evals_spent": 20, "queries": queries,
            "reports": [{"evals": n, "x": [x], "estimated_score": 0.0} for n in (10, 20)]}


class MetricTests(unittest.TestCase):
    def test_variance_penalty_and_continuous_references(self):
        self.assertAlmostEqual(mean_variance(1.0, 0.04, 2), 0.92)
        self.assertAlmostEqual(reference_optimum("sine")["mv_star"], 0.99, places=7)
        self.assertAlmostEqual(reference_optimum("branin")["mv_star"], -0.837903, places=5)

    def test_final_recommendation_is_not_oracle_best_queried(self):
        run = synthetic_run(x=1.25)
        result = evaluate_run(run)
        # Quiet x=0.25 was queried, but this run actually reported noisy x=1.25.
        truth = true_properties("sine", [[1.25]])
        self.assertAlmostEqual(result["regret"][-1], reference_optimum("sine")["mv_star"] - truth["mv"][0])
        self.assertGreater(result["regret"][-1], 0.34)

    def test_sample_sd_not_standard_error(self):
        runs = [synthetic_run(0, 0.25), synthetic_run(1, 1.25)]
        summary = summarize(runs, expected_seeds=2)
        values = [evaluate_run(run)["regret"][-1] for run in runs]
        self.assertAlmostEqual(summary["rows"][0]["regret_std"], np.std(values, ddof=1))
        self.assertTrue(summary["rows"][0]["complete"])
        self.assertEqual(len(summary["missing_methods"]), 4)

    def test_single_seed_has_undefined_sd_and_incomplete_label(self):
        row = summarize([synthetic_run()], expected_seeds=5)["rows"][0]
        self.assertIsNone(row["regret_std"])
        self.assertFalse(row["complete"])

    def test_duplicate_seeds_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize([synthetic_run(), synthetic_run()])

    def test_mixed_settings_rejected(self):
        a, b = synthetic_run(0), synthetic_run(1)
        b["config"]["var_epochs"] += 1
        with self.assertRaisesRegex(ValueError, "training settings"):
            summarize([a, b])

    def test_incomplete_budget_and_future_recommendation_rejected(self):
        run = synthetic_run()
        run["evals_spent"] -= 1
        with self.assertRaisesRegex(ValueError, "budget"):
            validate_run(run)
        run = synthetic_run()
        run["reports"][0]["x"] = [0.5]
        run["queries"][-1]["x"] = [0.5]
        with self.assertRaisesRegex(ValueError, "before its checkpoint"):
            validate_run(run)

    def test_raw_repeats_checked(self):
        run = synthetic_run()
        run["queries"][0]["repeats"] = 2
        with self.assertRaisesRegex(ValueError, "observation"):
            validate_run(run)

    def test_mixed_budgets_rejected(self):
        a, b = synthetic_run(0), synthetic_run(1)
        b["config"]["budget"] = 30
        b["evals_spent"] = 30
        b["queries"] += deepcopy(b["queries"][:10])
        b["reports"].append({"evals": 30, "x": [0.25], "estimated_score": 0.0})
        with self.assertRaisesRegex(ValueError, "different raw evaluation budgets"):
            summarize([a, b])


class AcquisitionTests(unittest.TestCase):
    def test_mc_penalty_is_noise_variance_and_supports_q(self):
        from ScaleBO.models.vebnn import VeBNNEpistemicPosterior

        class Model(torch.nn.Module):
            @property
            def num_outputs(self):
                return 1

            def posterior(self, X):
                # Two identical particles isolate the aleatoric penalty.
                return VeBNNEpistemicPosterior(X[..., :1].unsqueeze(-3).expand(*X.shape[:-2], 2, X.shape[-2], 1))

            def aleatoric_std(self, X):
                return 0.2 * torch.ones_like(X[..., :1])

        acquisition = MeanVarianceUCB(Model(), alpha=2, beta=0)
        X = torch.tensor([[[0.3], [0.7]], [[0.1], [0.5]]], dtype=torch.double, requires_grad=True)
        values = acquisition(X)
        torch.testing.assert_close(values, torch.tensor([0.62, 0.42], dtype=torch.double))
        gradient, = torch.autograd.grad(values.sum(), X)
        self.assertTrue(torch.isfinite(gradient).all())

    def test_analytic_ucb_uses_posterior_standard_deviation(self):
        from types import SimpleNamespace

        class Model(torch.nn.Module):
            num_outputs = 1

            def __init__(self, mean, variance):
                super().__init__()
                self.mean, self.variance = mean, variance

            def posterior(self, X):
                return SimpleNamespace(mean=torch.full_like(X[..., :1], self.mean),
                                       variance=torch.full_like(X[..., :1], self.variance))

        acq = ReplicatedUCB(Model(3, 4), Model(0.5, 0.25), alpha=2, beta=4)
        value = acq(torch.zeros(2, 1, 1, dtype=torch.double))
        torch.testing.assert_close(value, torch.full((2,), 8.0, dtype=torch.double))

    def test_red_spends_exact_budget_without_one_replica_fallback(self):
        for B in range(2, 26):
            for target in (2, 3, 7, 10, 100):
                remaining = B
                while remaining:
                    n = _replication_count(target, remaining, 2, 10)
                    self.assertGreaterEqual(n, 2)
                    self.assertLessEqual(n, 10)
                    remaining -= n
                self.assertEqual(remaining, 0)


class ExperimentIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.runs = {}
        for problem in ("sine", "branin"):
            for method in METHODS:
                config = ExperimentConfig.for_problem(problem, "smoke", seed=3)
                cls.runs[(problem, method)] = run_experiment(method, config)

    def test_all_ten_runs_use_equal_raw_budgets_and_valid_reports(self):
        for key, run in self.runs.items():
            with self.subTest(key=key):
                validate_run(run)
                self.assertEqual(run["evals_spent"], 20)
                self.assertEqual([r["evals"] for r in run["reports"]], [10, 20])
                if key[1] in ("vebnn", "vegp"):
                    self.assertEqual(len(run["queries"]), 20)
                    self.assertTrue(all(q["repeats"] == 1 for q in run["queries"]))
                if key[1] == "red_bts_mean_var":
                    self.assertTrue(all(2 <= q["repeats"] <= 10 for q in run["queries"]))

    def test_observations_can_be_recomputed_without_any_fitting(self):
        with patch("ScaleBO.risk_averse_experiments.engine._fit_gp", side_effect=AssertionError("no training")):
            summary = summarize(list(self.runs.values()), expected_seeds=1)
        self.assertEqual(len(summary["rows"]), 10)
        self.assertFalse(summary["missing_methods"])
        self.assertTrue(all(row["complete"] for row in summary["rows"]))

    def test_gp_repeatability_and_rng_restoration(self):
        config = ExperimentConfig.for_problem("sine", "smoke", seed=3)
        state = torch.get_rng_state().clone()
        dtype = torch.get_default_dtype()
        again = run_experiment("gp_ucb", config)
        torch.testing.assert_close(torch.get_rng_state(), state)
        self.assertEqual(torch.get_default_dtype(), dtype)
        np.testing.assert_allclose([r["x"] for r in again["reports"]],
                                   [r["x"] for r in self.runs[("sine", "gp_ucb")]["reports"]])
        self.assertEqual(again["queries"], self.runs[("sine", "gp_ucb")]["queries"])

    def test_empirical_baseline_recommendations(self):
        for method in ("gp_ucb", "rahbo"):
            run = self.runs[("sine", method)]
            scores = [np.mean(q["y"]) - (2 * np.std(q["y"], ddof=1) if method == "rahbo" else 0)
                      for q in run["queries"]]
            best = run["queries"][int(np.argmax(scores))]["x"]
            np.testing.assert_allclose(run["reports"][-1]["x"], best)

    def test_rahbo_mv_reporting_option(self):
        config = ExperimentConfig.for_problem("sine", "smoke", seed=3,
                                              rahbo_reporting="mv", alpha=3)
        run = run_experiment("rahbo", config)
        scores = [np.mean(q["y"]) - 3 * np.var(q["y"], ddof=1) for q in run["queries"]]
        np.testing.assert_allclose(run["reports"][-1]["x"], run["queries"][int(np.argmax(scores))]["x"])


if __name__ == "__main__":
    unittest.main()
