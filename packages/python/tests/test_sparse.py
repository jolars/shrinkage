"""Check the CSC binding against dense solver results."""

import importlib.util
import pickle
import unittest
from itertools import product

import numpy as np

from shrinkage import (
    Binomial,
    ChainFusedLasso,
    ClusteredLasso,
    CrossValidation,
    Gaussian,
    GraphFusedLasso,
    GroupLinf,
    HybridCoordinateDescent,
    HypergraphTotalVariation,
    Lasso,
    PathOptions,
    PenalizedRegressor,
    Problem,
    ProximalGradient,
    Slope,
    StoppingCriterion,
    WorkingSetPolicy,
)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "requires SciPy")
class SparseTests(unittest.TestCase):
    def test_explicit_clustered_paths_report_original_loss_gaps(self) -> None:
        from scipy.sparse import csc_array
        from scipy.special import xlogy

        rng = np.random.default_rng(42)
        x = rng.normal(size=(30, 12))
        x[np.abs(x) < 0.8] = 0.0
        x[:, 2:] *= 0.001
        sparse = csc_array(x)
        y = 0.3 + 0.3 * x[:, 0] + 0.2 * x[:, 1]
        response = (y > 0.45).astype(np.float64)
        mean = float(response.mean())
        datafits: tuple[tuple[Gaussian | Binomial, float], ...] = (
            (Gaussian(y), float(np.var(y)) / 2),
            (Binomial(response), float(-xlogy(mean, mean) - xlogy(1 - mean, 1 - mean))),
        )
        p = x.shape[1]
        penalties = tuple(
            ClusteredLasso(l1, l1 / (p - 1)) for l1 in (0.06, 0.015, 0.015)
        )
        policy = WorkingSetPolicy.adaptive(initial_size=2)
        for (datafit, null_loss), solver_type, target in product(
            datafits, (HybridCoordinateDescent, ProximalGradient), (1e-4, 1e-5, 1e-6)
        ):
            stopping = StoppingCriterion.duality_gap(target)
            solver = solver_type(stopping=stopping, working_set_policy=policy)
            for design in (x, sparse):
                path = Problem(
                    design, datafit, penalties[0], normalization="none"
                ).fit_path_with(solver, penalties)
                self.assertEqual(path.penalties, penalties)
                self.assertEqual(path.termination, "completed")
                fits = path.fits
                self.assertGreater(fits[1].iterations, 0)
                self.assertEqual(fits[2].iterations, 0)
                np.testing.assert_array_equal(
                    fits[1].coefficients, fits[2].coefficients
                )
                self.assertEqual(fits[1].intercept, fits[2].intercept)
                for fit, penalty in zip(fits, penalties, strict=True):
                    with self.subTest(
                        datafit=type(datafit),
                        solver=solver_type,
                        target=target,
                        design=type(design),
                        penalty=penalty,
                    ):
                        self.assertEqual(fit.termination, "converged")
                        self.assertEqual(fit.stopping, stopping)
                        self.assertAlmostEqual(
                            fit.stopping_threshold,
                            stopping.relative * null_loss,
                            delta=1e-16,
                        )
                        self.assertEqual(fit.stopping_value, fit.duality_gap)
                        beta = fit.coefficients
                        theta = fit.dual_certificate
                        assert theta is not None
                        self.assertAlmostEqual(float(theta.sum()), 0.0, delta=1e-12)
                        correlations = np.sort(design.T @ theta)
                        ranks = np.arange(1, p + 1)
                        capacity = penalty.l1 * ranks + penalty.fusion * ranks * (
                            p - ranks
                        )
                        self.assertTrue(
                            np.all(np.cumsum(correlations[::-1]) <= capacity + 1e-12)
                        )
                        self.assertTrue(
                            np.all(-np.cumsum(correlations) <= capacity + 1e-12)
                        )
                        eta = fit.predict(design)
                        if isinstance(datafit, Binomial):
                            loss = np.mean(np.logaddexp(0, eta) - response * eta)
                            probabilities = response - len(y) * theta
                            dual = np.mean(
                                -xlogy(probabilities, probabilities)
                                - xlogy(1 - probabilities, 1 - probabilities)
                            )
                        else:
                            loss = np.mean((y - eta) ** 2) / 2
                            dual = y @ theta - len(y) / 2 * (theta @ theta)
                        fusion = np.abs(beta[:, None] - beta)
                        primal = (
                            loss
                            + penalty.l1 * np.abs(beta).sum()
                            + penalty.fusion * np.triu(fusion, k=1).sum()
                        )
                        self.assertAlmostEqual(fit.objective, primal, delta=1e-12)
                        self.assertAlmostEqual(
                            fit.stopping_value, primal - dual, delta=1e-10
                        )
                        self.assertLessEqual(fit.stopping_value, fit.stopping_threshold)
                        screened = fit.screening_diagnostics
                        working = fit.working_set_diagnostics
                        self.assertTrue(screened.supported)
                        self.assertGreater(screened.certificate_passes, 0)
                        self.assertEqual(
                            screened.active_dimension + screened.screened_features, p
                        )
                        self.assertEqual(working.policy, policy)
                        self.assertGreater(working.full_checks, 0)
                        self.assertLessEqual(
                            np.count_nonzero(beta), working.active_dimension
                        )
                        self.assertLessEqual(
                            working.active_dimension, screened.active_dimension
                        )

    def test_regularization_paths_match_dense(self) -> None:
        from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix

        rng = np.random.default_rng(42)
        x = rng.normal(size=(30, 5))
        x[np.abs(x) < 0.6] = 0.0
        y = x[:, 0] + x[:, 1] + rng.normal(size=30)
        options = PathOptions(nlambda=4, early_stopping=False)
        datafits: tuple[Gaussian | Binomial, ...] = (
            Gaussian(y),
            Binomial((y > 0).astype(np.float64)),
        )
        solvers: tuple[HybridCoordinateDescent | ProximalGradient, ...] = (
            HybridCoordinateDescent(),
            ProximalGradient(),
        )
        penalties: tuple[ClusteredLasso | ChainFusedLasso | Slope, ...] = (
            ClusteredLasso(l1=0.1, fusion=0.05),
            ChainFusedLasso(l1=0.1, fusion=0.05, weights=[0.8, 0.6, 1.0, 0.5]),
            Slope([0.15, 0.12, 0.1, 0.07, 0.05]),
        )
        for datafit, solver, penalty in product(datafits, solvers, penalties):
            dense = Problem(x, datafit, penalty).fit_regularization_path_with(
                solver, options
            )
            for convert in (csc_array, csc_matrix, csr_array, csr_matrix):
                with self.subTest(
                    datafit=type(datafit),
                    solver=type(solver),
                    penalty=penalty,
                    storage=convert,
                ):
                    sparse = convert(x)
                    path = Problem(
                        sparse, datafit, penalty
                    ).fit_regularization_path_with(solver, options)
                    lambdas = path.lambdas
                    expected_lambdas = dense.lambdas
                    assert lambdas is not None and expected_lambdas is not None
                    np.testing.assert_allclose(lambdas, expected_lambdas)
                    np.testing.assert_allclose(
                        path.predict(sparse), dense.predict(x), atol=1e-6
                    )

    def test_structured_fits_on_sparse_operators(self) -> None:
        from unittest.mock import patch

        from scipy.sparse import csc_array, diags, eye

        identity = eye(8, format="csc")
        row_selection = identity[[0, 3, 5, 6, 7], :]
        blur = diags([0.25, 0.5, 0.25], [-1, 0, 1], shape=(8, 8), format="csc")
        penalties = (
            GraphFusedLasso(0.03, 0.08, edges=[(0, 1), (2, 5)], weights=[0.6, 1.4]),
            HypergraphTotalVariation(0.03, 0.08, hyperedges=[[0, 1, 2], [2, 3, 7]]),
            GroupLinf(
                0.05, groups=[[0, 1, 2], [2, 4], [3, 7]], weights=[1.0, 0.5, 2.0]
            ),
        )
        for design in (identity, row_selection, blur):
            sparse = csc_array(design)
            dense = sparse.toarray()
            y = dense @ np.arange(8, dtype=np.float64) + 1.0
            for penalty in penalties:
                for solver in (HybridCoordinateDescent(), ProximalGradient()):
                    with self.subTest(
                        design=sparse.shape, penalty=penalty, solver=type(solver)
                    ):
                        dense_problem = Problem(dense, Gaussian(y), penalty)
                        expected = dense_problem.fit_with(solver)
                        options = PathOptions(
                            nlambda=2, lambda_start=2.0, lambda_min_ratio=0.5
                        )
                        dense_path = dense_problem.fit_regularization_path_with(
                            solver, options
                        )
                        with patch.object(
                            csc_array, "toarray", side_effect=AssertionError
                        ):
                            sparse_problem = Problem(sparse, Gaussian(y), penalty)
                            result = sparse_problem.fit_with(solver)
                            predicted = result.predict(sparse)
                            path = sparse_problem.fit_regularization_path_with(
                                solver, options
                            )
                            predicted_path = path.predict(sparse)
                        self.assertEqual(result.termination, "converged")
                        self.assertAlmostEqual(
                            result.objective, expected.objective, places=7
                        )
                        np.testing.assert_allclose(
                            predicted, expected.predict(dense), atol=2e-5
                        )
                        self.assertEqual(path.penalties, dense_path.penalties)
                        np.testing.assert_allclose(
                            predicted_path, dense_path.predict(dense), atol=2e-5
                        )

    def test_explicit_paths_cv_and_lasso_use_sparse_data(self) -> None:
        from scipy.sparse import csc_array

        rng = np.random.default_rng(42)
        x = rng.normal(size=(24, 5))
        x[np.abs(x) < 0.6] = 0.0
        y = x[:, 0] + x[:, 1]
        sparse = csc_array(x)
        lasso = Lasso(0.1)
        np.testing.assert_allclose(
            lasso.fit(sparse, y).predict(sparse), lasso.fit(x, y).predict(x)
        )

        strengths = [0.2, 0.1]
        lasso_path = lasso.fit_path(sparse, y, strengths)
        np.testing.assert_allclose(
            lasso_path.predict(sparse), lasso.fit_path(x, y, strengths).predict(x)
        )
        lasso_cv = CrossValidation(n_folds=3, seed=3)
        np.testing.assert_allclose(
            lasso.cross_validate_path(sparse, y, strengths, cv=lasso_cv).fold_scores,
            lasso.cross_validate_path(x, y, strengths, cv=lasso_cv).fold_scores,
        )

        penalties = (ClusteredLasso(0.2, 0.1), ClusteredLasso(0.1, 0.05))
        cv = CrossValidation(n_folds=3, seed=3)
        model = Problem(sparse, Gaussian(y), penalties[0])
        reference = Problem(x, Gaussian(y), penalties[0])
        for solver in (HybridCoordinateDescent(), ProximalGradient()):
            path = model.fit_path_with(solver, penalties)
            native_cv = model.cross_validate_path_with(solver, penalties, cv=cv)
            dense_cv = reference.cross_validate_path_with(solver, penalties, cv=cv)
            np.testing.assert_allclose(
                native_cv.fold_scores, dense_cv.fold_scores, atol=1e-6
            )
            np.testing.assert_allclose(
                path.predict(sparse), native_cv.refit_path.predict(sparse), atol=1e-6
            )

    def test_csr_snapshots_across_buffer_boundaries(self) -> None:
        from scipy.sparse import csr_array, csr_matrix

        from shrinkage import _shrinkage

        # A long row crosses several chunks. Empty rows straddle a pointer
        # chunk boundary and every other column is empty.
        width = 65539
        shape = (65540, 2 * width)
        beta = np.linspace(-1.0, 2.0, shape[1])
        values = np.arange(width + 2, dtype=np.float64) % 13
        indices = np.concatenate(([4], np.arange(width) * 2, [0]))
        offsets = np.full(shape[0] + 1, width + 1)
        offsets[:2] = [0, 1]
        offsets[-1] += 1
        expected = np.zeros(shape[0])
        expected[0] = values[0] * beta[4]
        expected[1] = values[1:-1] @ beta[::2]
        expected[-1] = values[-1] * beta[0]
        for kind, dtype, stride in product(
            (csr_array, csr_matrix), (np.int32, np.int64), (1, -2)
        ):
            x = kind(shape, dtype=np.float64)
            for name, source in (
                ("data", values),
                ("indices", indices.astype(dtype)),
                ("indptr", offsets.astype(np.int64 if dtype == np.int32 else np.int32)),
            ):
                storage = np.empty(source.size * abs(stride), dtype=source.dtype)
                view = storage[::stride]
                view[:] = source
                view.flags.writeable = False
                setattr(x, name, view)
            with self.subTest(kind=kind, dtype=dtype, stride=stride):
                actual = _shrinkage._predict_sparse(x, beta.tolist(), 0.0)
                np.testing.assert_allclose(actual, expected, atol=1e-8)

    def test_csr_rejects_malformed_late_entries(self) -> None:
        from scipy.sparse import csr_array

        from shrinkage import _shrinkage

        n = 65539
        x = csr_array(np.ones((1, n)))
        for index in (16384, 32768, 65536, n - 1):
            x.indices[index] = index - 1
            with self.assertRaisesRegex(ValueError, "invalid CSR"):
                _shrinkage._predict_sparse(x, [1.0] * n, 0.0)
            x.indices[index] = index
        x.data[-1] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            _shrinkage._predict_sparse(x, [1.0] * n, 0.0)
        empty = csr_array((5, 0), dtype=np.float64)
        self.assertEqual(_shrinkage._predict_sparse(empty, [], 2.0), [2.0] * 5)

    def test_ownership_and_malformed_buffers(self) -> None:
        from scipy.sparse import coo_array, csc_array, csr_array

        dense = np.eye(4)
        y = np.arange(4, dtype=np.float64)
        sparse = csc_array(dense)
        lasso = Lasso(0.1)
        expected = lasso.fit(dense, y).predict(dense)
        fit = lasso.fit(sparse, y)
        sparse.data[:] = np.nan
        np.testing.assert_allclose(fit.predict(dense), expected)
        with self.assertRaisesRegex(ValueError, "finite"):
            fit.predict(sparse)

        invalid_entries = (
            ("indices", 0, -1),
            ("indices", 0, 4),
            ("indptr", 0, 1),
            ("indptr", 2, 5),
            ("indptr", -1, 2),
        )
        for convert, (attribute, index, value) in product(
            (csc_array, csr_array), invalid_entries
        ):
            with self.subTest(
                format=convert.__name__, attribute=attribute, index=index, value=value
            ):
                malformed = convert(dense)
                getattr(malformed, attribute)[index] = value
                with self.assertRaisesRegex(ValueError, "CSC|CSR|out-of-range"):
                    lasso.fit(malformed, y)
                with self.assertRaisesRegex(ValueError, "CSC|CSR|out-of-range"):
                    fit.predict(malformed)

        noncanonical = csc_array(([1.0, 2.0], [1, 1], [0, 2, 2, 2, 2]), shape=(4, 4))
        with self.assertRaisesRegex(ValueError, "invalid CSC"):
            fit.predict(noncanonical)
        with self.assertRaisesRegex(TypeError, "CSC or CSR"):
            fit.predict(coo_array(dense))
        np.testing.assert_allclose(fit.predict(csr_array(dense)), expected)
        with self.assertRaisesRegex(TypeError, "float64"):
            fit.predict(csc_array(dense.astype(np.float32)))
        with self.assertRaisesRegex(ValueError, "copy=False"):
            lasso.fit(csc_array(dense), y, copy=False)

    def test_estimator_predicts_from_csc_after_pickling(self) -> None:
        from scipy.sparse import csc_matrix

        x = np.eye(8)
        y = np.arange(8, dtype=np.float64)
        sparse = csc_matrix(x)
        model = PenalizedRegressor(penalty=ClusteredLasso(0.03, 0.05)).fit(sparse, y)
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_allclose(restored.predict(sparse), model.predict(x))
        self.assertEqual(restored.predict(csc_matrix((0, 8))).shape, (0,))
        self.assertAlmostEqual(restored.score(sparse, y), model.score(x, y))
        sparse.indices[0] = 100
        with self.assertRaisesRegex(ValueError, "invalid CSC"):
            restored.predict(sparse)

    def test_grid_search_accepts_csc(self) -> None:
        from scipy.sparse import csc_array
        from sklearn.model_selection import GridSearchCV

        rng = np.random.default_rng(42)
        x = rng.normal(size=(24, 5))
        x[np.abs(x) < 0.6] = 0.0
        y = x[:, 0] + x[:, 1]
        estimator = PenalizedRegressor(penalty=ClusteredLasso(0.03, 0.05))
        search = GridSearchCV(estimator, {"penalty__fusion": [0.05, 0.5]}, cv=3)
        search.fit(csc_array(x), y)
        np.testing.assert_allclose(search.predict(csc_array(x)), search.predict(x))
