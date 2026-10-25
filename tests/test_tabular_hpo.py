"""Finite-domain HPO adapters reproduce the supplied classifier tables."""

import hashlib
import json
from pathlib import Path
import shutil
import unittest
from uuid import uuid4

import numpy as np
import torch

from ScaleBO.problems import RandomForestHPO, XGBoostHPO
from ScaleBO.problems.tabular_hpo import DATA_DIR


class TabularHPOTests(unittest.TestCase):
    def test_dimensions_normalization_and_raw_parameters(self):
        rf, xgb = RandomForestHPO(), XGBoostHPO()
        self.assertEqual(rf.candidates.shape, (1260, 3))
        self.assertEqual(xgb.candidates.shape, (2000, 8))
        for p in (rf, xgb):
            self.assertEqual(p.scores.shape, (p.num_candidates, 30))
            self.assertEqual(p.domain.shape, (2, p.dim))
            self.assertTrue(((p.candidates >= 0) & (p.candidates <= 1)).all())
        expected = (rf.configs - torch.tensor([1., 1., 5.])) / torch.tensor([99., 14., 23.])
        torch.testing.assert_close(rf.candidates, expected)
        self.assertEqual(rf.parameters(0), {"n_estimators": 1, "max_depth": 1, "max_features": 5})
        self.assertIsInstance(xgb.parameters(0)["n_estimators"], int)
        self.assertIsInstance(xgb.parameters(0)["max_depth"], int)
        self.assertEqual(len(xgb.parameters(0)), 8)

    def test_original_table2_reference_optima(self):
        for problem, references in (
            (RandomForestHPO(), [(20, 0.7483293812329324, 711), (100, 0.7409949710074405, 1226)]),
            (XGBoostHPO(), [(200, 0.796122796972723, 1054), (1000, 0.7918782583032319, 869)]),
        ):
            for alpha, value, index in references:
                actual, actual_index = problem.mv_star(alpha)
                self.assertAlmostEqual(actual, value, places=14)
                self.assertEqual(actual_index, index)
                X = problem.candidates[index:index + 1]
                torch.testing.assert_close(problem.regret(X, alpha), torch.zeros(1, 1, dtype=torch.double))

    def test_both_variance_conventions_are_explicit(self):
        for cls in (RandomForestHPO, XGBoostHPO):
            sample, population = cls(variance_ddof=1), cls(variance_ddof=0)
            expected = sample.scores.numpy().var(axis=1, ddof=1, keepdims=True)
            np.testing.assert_allclose(sample.rho2.numpy(), expected, rtol=1e-12)
            torch.testing.assert_close(sample.rho2 * 29 / 30, population.rho2)
            torch.testing.assert_close(sample.sampling_variance, population.rho2)
            torch.testing.assert_close(sample.f, population.f)
            self.assertEqual(sample.provenance["variance_ddof"], 1)
            self.assertEqual(population.provenance["variance_ddof"], 0)

    def test_draws_are_real_table_values_with_replacement_and_column_trace(self):
        for cls in (RandomForestHPO, XGBoostHPO):
            p = cls(seed=17)
            indices = torch.tensor([0, 1, 0], dtype=torch.long)
            Y, columns = p.observe_indices(indices, repeats=64, return_columns=True)
            self.assertEqual(Y.shape, (3, 64))
            self.assertTrue(((columns >= 0) & (columns < 30)).all())
            torch.testing.assert_close(Y, p.scores[indices[:, None], columns])
            self.assertLess(columns[0].unique().numel(), 64)
            self.assertFalse(Y.requires_grad)

    def test_original_draw_api_and_local_seed_reproducibility(self):
        p = RandomForestHPO(seed=22)
        generator = np.random.default_rng(22)
        expected = float(p.scores[7, generator.integers(30)])
        self.assertEqual(p.draw(7), expected)
        p.reset_seed(22)
        a = p.observe(p.candidates[:3], repeats=4)
        p.reset_seed(22)
        torch.testing.assert_close(p.observe(p.candidates[:3], repeats=4), a)
        q = RandomForestHPO(seed=22)
        torch.testing.assert_close(q.observe(q.candidates[:3], repeats=4), a)

    def test_objective_does_not_change_global_rng_state(self):
        torch_state = torch.get_rng_state().clone()
        numpy_state = np.random.get_state()
        p = XGBoostHPO(seed=41)
        p.observe_indices([1, 2, 3], repeats=4)
        torch.testing.assert_close(torch.get_rng_state(), torch_state)
        after = np.random.get_state()
        self.assertEqual(numpy_state[0], after[0])
        np.testing.assert_array_equal(numpy_state[1], after[1])
        self.assertEqual(numpy_state[2:], after[2:])

    def test_predictions_and_observations_accept_float32_candidate_roundoff(self):
        p = XGBoostHPO()
        X = p.candidates[:8].float()
        torch.testing.assert_close(p.indices_from_X(X), torch.arange(8))
        self.assertEqual(p.observe(X).dtype, torch.float32)
        torch.testing.assert_close(p.true_function(X), p.f[:8].float())
        torch.testing.assert_close(p.noise_std(X).square(), p.rho2[:8].float())

    def test_arbitrary_continuous_points_are_not_silently_rounded(self):
        for p in (RandomForestHPO(), XGBoostHPO()):
            X = torch.full((2, p.dim), 0.123456789, dtype=torch.double)
            with self.assertRaisesRegex(ValueError, "finite candidate set"):
                p.observe(X)
            indices = p.nearest_indices(X)
            self.assertEqual(indices.shape, (2,))
            self.assertEqual(p.observe(p.candidates[indices]).shape, (2, 1))

    def test_invalid_indices_repeats_and_variance_are_rejected(self):
        p = RandomForestHPO()
        for indices in ([-1], [1260], [0.5], [True]):
            with self.assertRaises(ValueError):
                p.observe_indices(indices)
        for repeats in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                p.observe_indices([0], repeats=repeats)
        for ddof in (-1, 2, True):
            with self.assertRaises(ValueError):
                RandomForestHPO(variance_ddof=ddof)
        for alpha in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                p.mv_star(alpha)

    def test_packaged_data_match_provenance_hashes(self):
        provenance = json.loads((DATA_DIR / "provenance.json").read_text())
        self.assertEqual(len(provenance["files"]), 3)
        for entry in provenance["files"]:
            path = DATA_DIR / entry["file"]
            self.assertEqual(path.stat().st_size, entry["bytes"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"])


class CustomTableTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(__file__).resolve().parent / f".tabular_hpo-{uuid4().hex}"
        self.directory.mkdir()

    def tearDown(self):
        resolved = self.directory.resolve()
        if resolved.parent != Path(__file__).resolve().parent or not resolved.name.startswith(".tabular_hpo-"):
            raise RuntimeError("Unexpected test directory; refusing cleanup")
        shutil.rmtree(resolved)

    def test_rf_uses_supplied_row_order_and_rejects_nonfinite_scores(self):
        configs = np.array([[100, 15, 28], [1, 1, 5]])
        scores = np.array([[0.7, 0.8, 0.9], [0.5, 0.6, 0.7]])
        path = self.directory / "rf.npz"
        np.savez(path, scores=scores, configs=configs)
        p = RandomForestHPO(path)
        torch.testing.assert_close(p.candidates, torch.tensor([[1., 1., 1.], [0., 0., 0.]], dtype=torch.double))
        self.assertAlmostEqual(p.optimum, 0.8)
        scores[0, 0] = float("nan")
        np.savez(path, scores=scores, configs=configs)
        with self.assertRaisesRegex(ValueError, "finite"):
            RandomForestHPO(path)

    def test_xgb_requires_matching_normalized_candidate_artifact(self):
        with np.load(DATA_DIR / "xgb_benchmark.npz") as data:
            scores, configs = data["scores"][:3], data["configs"][:3]
        with np.load(DATA_DIR / "xgb_configs.npz") as data:
            U, params, names = data["U"][:3], data["params"][:3], data["names"]
        benchmark, config_file = self.directory / "xgb.npz", self.directory / "configs.npz"
        np.savez(benchmark, scores=scores, configs=configs)
        np.savez(config_file, U=U, params=params, names=names)
        p = XGBoostHPO(benchmark, config_file)
        torch.testing.assert_close(p.candidates, torch.tensor(U, dtype=torch.double))
        with self.assertRaisesRegex(ValueError, "matching configs_path"):
            XGBoostHPO(benchmark)
        np.savez(config_file, U=U, params=params[::-1], names=names)
        with self.assertRaisesRegex(ValueError, "do not match"):
            XGBoostHPO(benchmark, config_file)


if __name__ == "__main__":
    unittest.main()
