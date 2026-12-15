"""Check serial and parallel fits through the Python binding."""

import unittest
from unittest.mock import patch

import numpy as np

from shrinkage import (
    ClusteredLasso,
    CrossValidation,
    Gaussian,
    HybridCoordinateDescent,
    Lasso,
    PenalizedRegressor,
    Problem,
    ProximalGradient,
)


class ThreadBudgetTests(unittest.TestCase):
    def test_invalid_thread_budget(self) -> None:
        x = np.arange(8, dtype=np.float64).reshape(4, 2)
        y = np.arange(4, dtype=np.float64)
        with (
            patch.dict("os.environ", SHRINKAGE_NUM_THREADS="0"),
            self.assertRaisesRegex(ValueError, "SHRINKAGE_NUM_THREADS"),
        ):
            Lasso(0.1).fit(x, y)

    def test_explicit_budget_overrides_the_environment(self) -> None:
        x = np.arange(8, dtype=np.float64).reshape(4, 2)
        y = np.arange(4, dtype=np.float64)
        penalty = ClusteredLasso(0.1, 0.1)
        with patch.dict("os.environ", SHRINKAGE_NUM_THREADS="0"):
            Lasso(0.1, n_threads=1).fit(x, y)
            Lasso(0.1, n_threads=2).cross_validate_path(
                x, y, [0.1], cv=CrossValidation(n_folds=2)
            )
            problem = Problem(x, Gaussian(y), penalty)
            problem.fit_with(HybridCoordinateDescent(n_threads=1))
            problem.fit_with(ProximalGradient(n_threads=2))
            regressor = PenalizedRegressor(penalty=penalty, n_threads=2)
            regressor.set_params(n_threads=1)
            self.assertEqual(regressor.get_params()["n_threads"], 1)
            regressor.fit(x, y)

    def test_explicit_budget_must_be_positive(self) -> None:
        x = np.arange(8, dtype=np.float64).reshape(4, 2)
        y = np.arange(4, dtype=np.float64)
        for threads in (0, -1):
            with (
                self.subTest(threads=threads),
                self.assertRaisesRegex(ValueError, "n_threads"),
            ):
                Lasso(0.1, n_threads=threads).fit(x, y)

    def test_dense_thread_budget_preserves_cv_and_normalization(self) -> None:
        self.check_thread_budget(sparse=False)

    def test_sparse_thread_budget_preserves_cv_and_normalization(self) -> None:
        self.check_thread_budget(sparse=True)

    def check_thread_budget(self, *, sparse: bool) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2048, 128))
        y = x[:, 0] + 0.1 * rng.normal(size=x.shape[0])
        design: object = x
        if sparse:
            try:
                from scipy.sparse import csc_matrix
            except ImportError:
                self.skipTest("requires scipy")
            x[np.abs(x) < 1.0] = 0.0
            design = csc_matrix(x)

        model = Lasso(0.1)
        cv = CrossValidation(n_folds=3, seed=17)
        with patch.dict("os.environ", SHRINKAGE_NUM_THREADS="1"):
            serial_fit = model.fit(design, y)
            serial_cv = model.cross_validate_path(design, y, [0.2, 0.1], cv=cv)
        with patch.dict("os.environ", SHRINKAGE_NUM_THREADS="2"):
            parallel_fit = model.fit(design, y)
            parallel_cv = model.cross_validate_path(design, y, [0.2, 0.1], cv=cv)

        np.testing.assert_array_equal(
            serial_fit.coefficients, parallel_fit.coefficients
        )
        np.testing.assert_array_equal(serial_cv.mean_scores, parallel_cv.mean_scores)
        self.assertEqual(serial_cv.selected_index, parallel_cv.selected_index)
