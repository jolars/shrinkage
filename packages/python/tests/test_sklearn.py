"""Exercise the composable estimator through scikit-learn's public API."""

import importlib.util
import pickle
import unittest
import warnings

import numpy as np

from shrinkage import (
    ClusteredLasso,
    Gaussian,
    GraphFusedLasso,
    HybridCoordinateDescent,
    PenalizedRegressor,
    Problem,
    ProximalGradient,
)

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


class PenalizedRegressorTests(unittest.TestCase):
    def test_solver_swap_matches_native_fit(self) -> None:
        x = np.arange(30, dtype=np.float64).reshape(10, 3) % 7
        y = x @ [1.0, -0.5, 0.1]
        penalty = GraphFusedLasso(l1=0.1, fusion=0.05, edges=[(0, 1)])
        estimator = PenalizedRegressor(
            penalty=penalty, fit_intercept=False, normalization="none"
        )
        with self.assertRaisesRegex(ValueError, "fit"):
            estimator.predict(x)

        for solver in (HybridCoordinateDescent(), ProximalGradient()):
            estimator.set_params(solver=solver)
            self.assertIs(estimator.fit(x.tolist(), y.tolist()), estimator)
            native = Problem(
                x, Gaussian(y, fit_intercept=False), penalty, normalization="none"
            ).fit_with(solver)
            np.testing.assert_array_equal(estimator.coef_, native.coefficients)
            self.assertEqual(estimator.intercept_, native.intercept)
            self.assertEqual(estimator.n_iter_, native.iterations)
            self.assertEqual(estimator.termination_, native.termination)
            np.testing.assert_allclose(estimator.predict(x), native.predict(x))

        with self.assertRaisesRegex(ValueError, "expecting 3 features"):
            estimator.predict(x[:, :2])
        restored = pickle.loads(pickle.dumps(estimator))
        np.testing.assert_array_equal(restored.predict(x), estimator.predict(x))

    @unittest.skipUnless(HAS_SKLEARN, "requires scikit-learn")
    def test_estimator_protocol(self) -> None:
        from sklearn.utils.estimator_checks import check_estimator

        model = PenalizedRegressor(penalty=ClusteredLasso(l1=0.01, fusion=0.01))
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Estimator PenalizedRegressor does not inherit from",
                category=UserWarning,
            )
            check_estimator(model, legacy=False, on_skip=None)

    @unittest.skipUnless(HAS_SKLEARN, "requires scikit-learn")
    def test_grid_search_tunes_frozen_penalty_in_pipeline(self) -> None:
        from sklearn.base import clone, is_regressor
        from sklearn.model_selection import GridSearchCV
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        x = np.random.default_rng(42).standard_normal((30, 3))
        y = x @ [2.0, 0.5, 0.0]
        penalty = ClusteredLasso(l1=0.05, fusion=0.1)
        estimator = PenalizedRegressor(penalty=penalty, normalization="none")
        pipeline = Pipeline([("scale", StandardScaler()), ("model", estimator)])
        self.assertTrue(is_regressor(pipeline))
        parameter = "model__penalty__fusion"
        search = GridSearchCV(pipeline, {parameter: [0.01, 0.4]}, cv=3).fit(x, y)

        self.assertTrue(np.isfinite(search.cv_results_["mean_test_score"]).all())
        self.assertIs(estimator.penalty, penalty)
        self.assertFalse(hasattr(estimator, "coef_"))
        best = search.best_estimator_.named_steps["model"]
        self.assertEqual(best.penalty.fusion, search.best_params_[parameter])
        self.assertFalse(hasattr(clone(best), "coef_"))

    def test_nested_options_apply_to_replacement_component(self) -> None:
        solver = ProximalGradient(max_iterations=20)
        estimator = PenalizedRegressor(penalty=ClusteredLasso(l1=0.05, fusion=0.1))
        estimator.set_params(solver=solver, solver__max_iterations=80)
        self.assertEqual(estimator.get_params()["solver__max_iterations"], 80)
        self.assertEqual(solver.max_iterations, 20)
        with self.assertRaisesRegex(ValueError, "invalid"):
            estimator.set_params(normalization="none", solver__invalid=True)
        self.assertEqual(estimator.normalization, "auto")
