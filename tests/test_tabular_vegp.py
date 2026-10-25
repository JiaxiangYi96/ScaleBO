"""Table 2 VeGP protocol, discrete acquisition and auditable offline metrics."""

from copy import deepcopy
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

from ScaleBO.risk_averse_experiments import tabular_vegp as experiment

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("vegp_table2_study", ROOT / "examples/vegp_table_2_4/study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class TabularVeGPProtocolTests(unittest.TestCase):
    def test_four_by_fifteen_manifest_and_exact_budgets(self):
        configs = experiment.tasks()
        self.assertEqual(len(configs), 60)
        self.assertEqual([(c.problem, c.alpha) for c in configs],
                         [group for group in experiment.GROUPS for _ in range(15)])
        self.assertEqual([c.seed for c in configs], list(range(15)) * 4)
        for config in configs:
            self.assertEqual(config.initial_evals, 100)
            self.assertEqual(config.budget, 600 if config.problem == "rf" else 500)
            self.assertEqual(config.q, 10)
            self.assertEqual(config.var_epochs, 10000)
            self.assertEqual(config.variance_ddof, 1)
        self.assertEqual([r["task_index"] for r in study.build_manifest()], list(range(60)))
        for index, group, seed in ((14, ("rf", 20), 14), (15, ("rf", 100), 0),
                                   (30, ("xgb", 200), 0), (59, ("xgb", 1000), 14)):
            self.assertEqual((configs[index].problem, configs[index].alpha), group)
            self.assertEqual(configs[index].seed, seed)

    def test_top_q_uses_exact_pointwise_variance_penalty(self):
        mean = torch.tensor([1., 1.5, 1.2, 1.4], dtype=torch.double)
        epistemic = torch.tensor([0.1, 0., 0.3, 0.1], dtype=torch.double)
        variance = torch.tensor([0.01, 0.5, 0.02, 0.03], dtype=torch.double)
        score = mean + 1.96 * epistemic - 20 * variance
        expected = np.argsort(-score.numpy(), kind="stable")[:2]
        actual = experiment.select_batch(mean, epistemic, variance, 2, 20, 1.96)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(len(set(actual)), 2)

    def test_formal_group_requires_all_fifteen_seeds(self):
        directory = ROOT / "tests" / f".tabular_vegp-{uuid4().hex}"
        directory.mkdir()
        try:
            for seed in range(15):
                config = experiment.make_config("rf", 20, seed=seed)
                table = experiment.make_problem(config)
                rng = np.random.default_rng(seed)
                initial = rng.choice(table.num_candidates, config.initial_evals, replace=False)
                rest = np.tile(np.arange(config.q), (config.budget - config.initial_evals) // config.q)
                indices = np.concatenate([initial, rest])
                Y, columns = experiment._draw(table, indices, rng)
                labels = Y.reshape(-1).tolist()
                checkpoints = list(range(config.initial_evals, config.budget + 1, config.q))
                record = {"schema": experiment.SCHEMA, "method": "vegp", "config": asdict(config),
                          "evals_spent": config.budget, "queried_idx": indices.tolist(),
                          "queried_n": [1] * config.budget, "table_columns": columns.tolist(),
                          "observed_y": labels, "report_idx": [int(initial[0])] * len(checkpoints),
                          "evals_at_report": checkpoints, "estimated_mv_at_report": [0.] * len(checkpoints),
                          "benchmark": table.provenance, "candidate_count": table.num_candidates,
                          "initial_data_hash": experiment.initial_data_hash(
                              initial, columns[:config.initial_evals], labels[:config.initial_evals])}
                experiment.write_json(experiment.result_path(directory, config), record)
                if seed in (13, 14):
                    with patch("builtins.print"):
                        summary = study.collect_results(directory, make_plots=False)
                    row = summary["rows"][0]
                    self.assertEqual(row["expected_seeds"], 15)
                    self.assertEqual(row["n_seeds"], seed + 1)
                    self.assertEqual(row["complete"], seed == 14)
                    self.assertEqual(row["missing_seeds"], [14] if seed == 13 else [])
        finally:
            resolved = directory.resolve()
            if resolved.parent != (ROOT / "tests").resolve() or not resolved.name.startswith(".tabular_vegp-"):
                raise RuntimeError("Unexpected test directory; refusing cleanup")
            shutil.rmtree(resolved)


class TabularVeGPIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.runs = {}
        for problem, alpha in experiment.GROUPS:
            config = experiment.make_config(problem, alpha, seed=0, profile="smoke")
            cls.runs[(problem, alpha)] = experiment.run_experiment(config)

    def test_all_four_real_runs_have_valid_single_observation_budgets(self):
        for run in self.runs.values():
            experiment.validate_run(run)
            self.assertEqual(run["evals_spent"], 20)
            self.assertEqual(run["evals_at_report"], [10, 20])
            self.assertEqual(run["queried_n"], [1] * 20)
            self.assertEqual(len(set(run["queried_idx"][:10])), 10)
            self.assertEqual(len(set(run["queried_idx"][10:])), 10)

    def test_initial_data_match_across_alpha_and_original_draw_stream(self):
        for problem, first, second in (("rf", 20, 100), ("xgb", 200, 1000)):
            a, b = self.runs[(problem, first)], self.runs[(problem, second)]
            self.assertEqual(a["initial_data_hash"], b["initial_data_hash"])
            self.assertEqual(a["queried_idx"][:10], b["queried_idx"][:10])
            self.assertEqual(a["observed_y"][:10], b["observed_y"][:10])
            config = experiment.make_config(problem, first, profile="smoke")
            table = experiment.make_problem(config)
            rng = np.random.default_rng(config.seed)
            indices = rng.choice(table.num_candidates, config.initial_evals, replace=False)
            values = [table.draw(int(i), rng) for i in indices]
            self.assertEqual(a["queried_idx"][:10], indices.tolist())
            np.testing.assert_array_equal(a["observed_y"][:10], values)

    def test_offline_final_regret_uses_reported_index_and_never_fits(self):
        with patch.object(experiment, "fit_model", side_effect=AssertionError("No training during evaluation")):
            for run in self.runs.values():
                data = experiment.evaluate_run(run)
                config = experiment.TabularVeGPConfig(**run["config"])
                problem = experiment.make_problem(config)
                index = run["report_idx"][-1]
                expected = problem.mv_star(config.alpha)[0] - float(problem.mv(config.alpha)[index, 0])
                self.assertAlmostEqual(data["regret"][-1], expected, places=14)

    def test_modified_labels_and_unobserved_reports_rejected(self):
        original = self.runs[("rf", 20)]
        run = deepcopy(original)
        run["observed_y"][0] += 0.01
        with self.assertRaisesRegex(ValueError, "realization columns"):
            experiment.validate_run(run)
        run = deepcopy(original)
        run["report_idx"][0] = next(i for i in range(1260) if i not in run["queried_idx"][:10])
        with self.assertRaisesRegex(ValueError, "had not been evaluated"):
            experiment.validate_run(run)

    def test_changed_data_hash_and_incomplete_budget_rejected(self):
        run = deepcopy(self.runs[("xgb", 200)])
        run["benchmark"]["sources"]["xgb_benchmark.npz"] = "changed"
        with self.assertRaisesRegex(ValueError, "data hashes"):
            experiment.validate_run(run)
        run = deepcopy(self.runs[("xgb", 200)])
        run["evals_spent"] -= 1
        with self.assertRaisesRegex(ValueError, "observation budget"):
            experiment.validate_run(run)

    def test_chunked_predictions_equal_whole_domain_predictions(self):
        config = experiment.make_config("rf", 20, profile="smoke")
        table = experiment.make_problem(config)
        X = table.candidates[:10]
        Y = table.observe(X)
        model = experiment.fit_model(X, Y, table.domain, config)
        subset = table.candidates[:33]
        chunked = experiment.predict_candidates(model, subset, batch_size=7)
        whole = experiment.predict_candidates(model, subset, batch_size=100)
        for a, b in zip(chunked, whole):
            torch.testing.assert_close(a, b)

    def test_aggregator_missing_groups_and_cached_run_without_training(self):
        directory = ROOT / "tests" / f".tabular_vegp-{uuid4().hex}"
        directory.mkdir()
        try:
            config = experiment.make_config("rf", 20, profile="smoke")
            run = self.runs[("rf", 20)]
            path = experiment.result_path(directory, config)
            experiment.write_json(path, run)
            with patch.object(experiment, "run_experiment", side_effect=AssertionError("Reuse must not run BO")):
                loaded = experiment.run_and_save(config, path)
            self.assertEqual(loaded["initial_data_hash"], run["initial_data_hash"])
            summary = study.collect_results(directory, "smoke", make_plots=False)
            self.assertEqual(len(summary["rows"]), 4)
            self.assertFalse(summary["complete"])
            self.assertIsNone(summary["rows"][1]["regret_mean"])
            self.assertIsNone(summary["rows"][0]["regret_std"])
            self.assertIn("PREVIEW ONLY", (directory / "smoke/analysis/vegp_row.tex").read_text())
        finally:
            resolved = directory.resolve()
            if resolved.parent != (ROOT / "tests").resolve() or not resolved.name.startswith(".tabular_vegp-"):
                raise RuntimeError("Unexpected test directory; refusing cleanup")
            shutil.rmtree(resolved)


if __name__ == "__main__":
    unittest.main()
