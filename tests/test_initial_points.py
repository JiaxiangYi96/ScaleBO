"""Initial-point ablation protocol, partial batches and offline paired metrics."""

from dataclasses import asdict
import importlib.util
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

from ScaleBO.risk_averse_experiments.accuracy import validate_run
from ScaleBO.risk_averse_experiments.common import ExperimentConfig
from ScaleBO.risk_averse_experiments.engine import _sobol, run_experiment

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("initial_points_study", ROOT / "examples/initial_points/study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class InitialPointProtocolTests(unittest.TestCase):
    def test_manifest_is_exactly_the_requested_40_runs(self):
        manifest = study.build_manifest()
        self.assertEqual(len(manifest), 40)
        for problem, levels in study.INITIAL_POINTS.items():
            entries = [r for r in manifest if r["problem"] == problem]
            self.assertEqual([r["array_task_id"] for r in entries], list(range(20)))
            self.assertEqual([r["initial_points"] for r in entries], [n for n in levels for _ in range(5)])
            self.assertEqual([r["seed"] for r in entries], list(range(5)) * 4)
            self.assertTrue(all(r["budget"] == study.TOTAL_BUDGETS[problem] for r in entries))
            for r in entries:
                self.assertEqual(r["initial_points"] + (r["bo_rounds"] - 1) * 10 + r["last_batch_q"], r["budget"])
                self.assertEqual(r["config"]["mean_epochs"], 2000)
                self.assertEqual(r["config"]["var_epochs"], 10000)
                self.assertEqual(r["config"]["sampler_epochs"], 5000)

    def test_sine_75_and_25_have_last_batch_of_five(self):
        for r in study.build_manifest():
            expected = 5 if r["problem"] == "sine" and r["initial_points"] in (75, 25) else 10
            self.assertEqual(r["last_batch_q"], expected)

    def test_all_groups_share_hyperparameters_except_seed_and_initial_points(self):
        for problem in study.INITIAL_POINTS:
            configs = [asdict(c) for c in study.tasks(problem)]
            for c in configs:
                c.pop("seed")
                c.pop("initial_evals")
            self.assertTrue(all(c == configs[0] for c in configs))

    def test_sobol_initial_positions_share_prefixes(self):
        for problem, levels in study.INITIAL_POINTS.items():
            bounds = study.make_config(problem, levels[0])
            from ScaleBO.risk_averse_experiments.common import make_problem
            bounds = make_problem(bounds.problem).domain.double()
            large = _sobol(bounds, max(levels), seed=2)
            for n in levels:
                torch.testing.assert_close(_sobol(bounds, n, seed=2), large[:n])

    def test_real_neural_loop_handles_partial_final_batch(self):
        torch.set_num_threads(2)
        config = ExperimentConfig.for_problem("sine", "smoke", initial_evals=5, budget=20, seed=12)
        with patch("ScaleBO.risk_averse_experiments.engine._optimize",
                   wraps=__import__("ScaleBO.risk_averse_experiments.engine", fromlist=["_optimize"])._optimize) as optimize:
            run = run_experiment("vebnn", config)
        self.assertEqual([call.args[2] for call in optimize.call_args_list], [10, 5])
        self.assertEqual([r["evals"] for r in run["reports"]], [5, 15, 20])
        self.assertEqual(len(run["queries"]), 20)
        self.assertEqual(run["evals_spent"], 20)
        validate_run(run)


class InitialPointAggregationTests(unittest.TestCase):
    def setUp(self):
        self.directory = ROOT / "tests" / f".initial_points-{uuid4().hex}"
        self.directory.mkdir()

    def tearDown(self):
        resolved = self.directory.resolve()
        if resolved.parent != (ROOT / "tests").resolve() or not resolved.name.startswith(".initial_points-"):
            raise RuntimeError("Unexpected test directory; refusing cleanup")
        shutil.rmtree(resolved)

    def save(self, n, seed, x):
        config = study.make_config("sine", n, seed)
        checkpoints = list(range(n, 201, 10))
        if checkpoints[-1] != 200:
            checkpoints.append(200)
        data = {"schema": "scalebo.mv_run.v1", "method": "vebnn", "config": asdict(config),
                "evals_spent": 200,
                "queries": [{"x": [x], "y": [0.0], "repeats": 1} for _ in range(200)],
                "reports": [{"evals": k, "x": [x], "estimated_score": 0.0} for k in checkpoints]}
        study.write_json(study.result_path(self.directory, config), data)
        return data, config

    def test_grouping_and_paired_differences_keep_initial_levels_separate(self):
        for seed in (0, 1):
            self.save(100, seed, 0.25)
            self.save(25, seed, 1.25)
        summary = study.collect_results(self.directory, make_plots=False)
        self.assertEqual(len(summary["rows"]), 8)
        self.assertFalse(summary["complete"])
        row = next(r for r in summary["rows"] if r["problem"] == "sine" and r["initial_points"] == 25)
        self.assertEqual(row["seeds"], [0, 1])
        self.assertEqual(row["paired_seeds"], [0, 1])
        self.assertAlmostEqual(row["paired_regret_delta_mean"], 0.3496684, places=5)
        self.assertAlmostEqual(row["paired_regret_delta_std"], 0.0)
        self.assertEqual(row["missing_seeds"], [2, 3, 4])
        pending = next(r for r in summary["rows"] if r["problem"] == "branin")
        self.assertIsNone(pending["regret_mean"])

    def test_changed_training_options_are_rejected(self):
        run, config = self.save(75, 0, 0.25)
        run["config"]["var_epochs"] = 1
        study.write_json(study.result_path(self.directory, config), run)
        with self.assertRaisesRegex(ValueError, "fixed hyperparameters"):
            study.collect_results(self.directory, make_plots=False)


if __name__ == "__main__":
    unittest.main()
