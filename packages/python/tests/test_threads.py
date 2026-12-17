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
    PathOptions,
    PenalizedRegressor,
    Problem,
    ProximalGradient,
    StoppingCriterion,
)


class ThreadBudgetTests(unittest.TestCase):
    def test_lasso_full_correlations_preserve_fit_diagnostics(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2048, 128)) + 2.0
        y = x[:, 0] - x[:, 1] + rng.normal(0.0, 0.1, size=x.shape[0])
        for intercept in (False, True):
            with self.subTest(intercept=intercept):
                serial = Lasso(
                    0.05, fit_intercept=intercept, normalization="none", n_threads=1
                ).fit(x, y)
                threaded = Lasso(
                    0.05, fit_intercept=intercept, normalization="none", n_threads=4
                ).fit(x, y)
                self.assertEqual(serial.termination, "converged")
                self.assertEqual(threaded.termination, "converged")
                np.testing.assert_array_equal(
                    threaded.coefficients, serial.coefficients
                )
                np.testing.assert_array_equal(
                    threaded.dual_certificate, serial.dual_certificate
                )
                self.assertEqual(threaded.kkt_violation, serial.kkt_violation)

    def test_long_lasso_paths_and_cv_match_serial(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(size=(512, 256))
        y = x[:, 0] - x[:, 4] + rng.normal(0.0, 0.1, size=x.shape[0])
        options = PathOptions(nlambda=64, lambda_min_ratio=0.1, early_stopping=False)
        cv = CrossValidation(n_folds=2, seed=17)
        stopping = StoppingCriterion.kkt_violation(1e-8)
        serial = Lasso(0.1, n_threads=1, stopping=stopping)
        threaded = Lasso(0.1, n_threads=4, stopping=stopping)
        expected = serial.fit_regularization_path(x, y, options)
        actual = threaded.fit_regularization_path(x, y, options)
        np.testing.assert_array_equal(actual.lambdas, expected.lambdas)
        assert actual.lambdas is not None
        expected_cv = serial.cross_validate_path(x, y, actual.lambdas, cv=cv)
        actual_cv = threaded.cross_validate_path(x, y, actual.lambdas, cv=cv)
        np.testing.assert_allclose(
            actual_cv.fold_scores, expected_cv.fold_scores, rtol=0, atol=1e-7
        )
        self.assertEqual(actual_cv.selected_index, expected_cv.selected_index)
        for path, reference in (
            (actual, expected),
            (actual_cv.refit_path, expected_cv.refit_path),
        ):
            self.assertEqual(len(path.fits), 64)
            for fit, expected_fit in zip(path.fits, reference.fits, strict=True):
                self.assertEqual(fit.termination, "converged")
                self.assertLessEqual(fit.kkt_violation, 1e-8)
                self.assertAlmostEqual(fit.objective, expected_fit.objective, places=10)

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

    def test_proximal_products_preserve_dense_and_sparse_paths(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(size=(4096, 128))
        y = x[:, 0] + 0.1 * rng.normal(size=x.shape[0])
        penalties = [ClusteredLasso(0.1, 0.01), ClusteredLasso(0.05, 0.01)]
        designs: dict[str, object] = {"dense": x}
        try:
            from scipy.sparse import csc_matrix
        except ImportError:
            pass
        else:
            sparse = csc_matrix(np.where(np.abs(x) > 0.5, x, 0.0))
            self.assertGreater(sparse.nnz, 256 * 1024)
            designs["csc"] = sparse

        for storage, design in designs.items():
            with self.subTest(storage=storage):
                problem = Problem(design, Gaussian(y), penalties[0])
                serial = ProximalGradient(n_threads=1)
                threaded = ProximalGradient(n_threads=2)
                single = problem.fit_with(serial), problem.fit_with(threaded)
                serial_path = problem.fit_path_with(serial, penalties)
                threaded_path = problem.fit_path_with(threaded, penalties)
                for expected, actual in (
                    single,
                    *zip(serial_path.fits, threaded_path.fits, strict=True),
                ):
                    self.assertEqual(expected.termination, "converged")
                    self.assertEqual(actual.termination, "converged")
                    self.assertAlmostEqual(
                        expected.objective, actual.objective, places=10
                    )
                    np.testing.assert_allclose(
                        expected.predict(design),
                        actual.predict(design),
                        rtol=1e-8,
                        atol=1e-8,
                    )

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
