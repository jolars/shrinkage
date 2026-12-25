"""File-backed NumPy designs must bypass the dense snapshot."""

import mmap
import unittest
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from tempfile import TemporaryDirectory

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
)

PENALTY = ClusteredLasso(0.03, 0.02)


class BufferedTests(unittest.TestCase):
    def test_integer_mappings(self) -> None:
        for kind in ("i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8"):
            for order in ("C", "F"):
                endian = "<" if order == "C" else ">"
                x = np.arange(60).reshape(20, 3) % 13
                if kind.startswith("i"):
                    x -= 5
                path = self.directory / f"{kind}-{order}.npy"
                np.save(path, x.astype(endian + kind, order=order))
                mapped = np.load(path, mmap_mode="r")
                loss = Gaussian(x[:, 0].astype(float))
                dense = Problem(x.astype(float), loss, PENALTY).fit_with(
                    ProximalGradient()
                )
                fit = Problem(mapped, loss, PENALTY).fit_with(ProximalGradient())
                np.testing.assert_allclose(
                    fit.coefficients, dense.coefficients, atol=1e-8
                )
                np.testing.assert_allclose(
                    fit.predict(mapped), dense.predict(x.astype(float)), atol=1e-8
                )

    def test_inexact_integer_mapping(self) -> None:
        path = self.directory / "wide.npy"
        x = np.zeros((20, 3), dtype="u8")
        x[-1, -1] = 2**53 + 1
        np.save(path, x)
        mapped = np.load(path, mmap_mode="r")
        loss = Gaussian(np.arange(20.0))
        with self.assertRaisesRegex(RuntimeError, "exact"):
            Problem(mapped, loss, PENALTY).fit_with(ProximalGradient())
        fit = Problem(x.astype(float), loss, PENALTY).fit_with(ProximalGradient())
        with self.assertRaisesRegex(RuntimeError, "exact"):
            fit.predict(mapped)

    def setUp(self) -> None:
        self.directory = Path(self.enterContext(TemporaryDirectory()))

    def test_prediction_accumulates_from_intercept(self) -> None:
        from shrinkage import _shrinkage

        path = self.directory / "large.npy"
        np.save(path, np.array([[2.0**53, 1.0], [2.0**53, -1.0]]))
        x = np.load(path, mmap_mode="r")
        self.assertEqual(
            _shrinkage._predict_memmap(x, [1.0, 1.0], -(2.0**53)), [1.0, -1.0]
        )

    def test_reject_unsupported_mappings(self) -> None:
        tmp_path = self.directory
        path = tmp_path / "matrix.npy"
        np.save(path, np.arange(60.0).reshape(20, 3))
        x = np.load(path, mmap_mode="r")
        y = np.arange(20.0)
        problem = Problem(x, Gaussian(y), PENALTY)
        with self.assertRaisesRegex(ValueError, "ProximalGradient"):
            problem.fit_with(HybridCoordinateDescent())
        with self.assertRaisesRegex(ValueError, "ProximalGradient"):
            Lasso(0.1).fit(x, y)
        fit = problem.fit_with(ProximalGradient())
        for view in (
            x[1:],
            x[:, ::-1],
            x.T,
            np.asarray(x),
            np.asarray(x.data),
            np.lib.stride_tricks.sliding_window_view(x[:, 0], 2),
            np.load(path, mmap_mode="c"),
        ):
            with self.assertRaisesRegex(ValueError, "memmap"):
                Lasso(0.1).fit(view, y[: len(view)])
            with self.assertRaisesRegex(ValueError, "memmap"):
                fit.predict(view)
            with self.assertRaisesRegex(ValueError, "memmap"):
                Problem(view, Gaussian(y), PENALTY).fit_with(ProximalGradient())
        np.save(path.parent / "float.npy", np.ones((20, 3), dtype="f2"))
        with self.assertRaisesRegex(TypeError, "float64"):
            fit.predict(np.load(path.parent / "float.npy", mmap_mode="r"))

    def test_streamed_cross_validation(self) -> None:
        x = np.random.default_rng(42).normal(size=(61, 4))
        ids = np.arange(len(x)) % 3
        x[ids == 0, 0] += 4
        cv = CrossValidation(fold_ids=ids)
        solver = ProximalGradient()
        points = [ClusteredLasso(0.1, 0.03), PENALTY]
        options = PathOptions(nlambda=5, lambda_min_ratio=0.1)
        for order in ("C", "F"):
            path = self.directory / f"cv-{order}.npy"
            np.save(path, x.copy(order=order))
            mapped = np.load(path, mmap_mode="r")
            for loss in (
                Gaussian(x[:, 1] + x[:, 2]),
                Binomial((x[:, 1] > 0).astype(float)),
            ):
                dense = Problem(x, loss, PENALTY)
                file = Problem(mapped, loss, PENALTY)
                np.testing.assert_allclose(
                    file.fit_path_with(solver, points).predict(mapped),
                    dense.fit_path_with(solver, points).predict(x),
                    atol=1e-6,
                )
                serial = ProximalGradient(n_threads=1)
                threaded = ProximalGradient(n_threads=2)
                for actual, expected, baseline in (
                    (
                        file.cross_validate_path_with(threaded, points, cv=cv),
                        dense.cross_validate_path_with(solver, points, cv=cv),
                        file.cross_validate_path_with(serial, points, cv=cv),
                    ),
                    (
                        file.cross_validate_regularization_path_with(
                            threaded, options, cv=cv
                        ),
                        dense.cross_validate_regularization_path_with(
                            solver, options, cv=cv
                        ),
                        file.cross_validate_regularization_path_with(
                            serial, options, cv=cv
                        ),
                    ),
                ):
                    np.testing.assert_array_equal(
                        actual.fold_scores, baseline.fold_scores
                    )
                    self.assertEqual(actual.selected_index, baseline.selected_index)
                    np.testing.assert_allclose(
                        actual.fold_scores, expected.fold_scores, atol=1e-6
                    )
                    self.assertEqual(actual.selected_index, expected.selected_index)
                    for i, fold in enumerate(actual.fold_paths):
                        held = ids == i
                        centers = fold.fits[0].preprocessing.centers
                        assert centers is not None
                        np.testing.assert_allclose(
                            centers,
                            x[~held].mean(axis=0),
                            atol=1e-10,
                        )
                        np.testing.assert_allclose(
                            fold.predict(x[held]),
                            expected.fold_paths[i].predict(x[held]),
                            atol=1e-6,
                        )
                    np.testing.assert_allclose(
                        actual.refit_path.predict(mapped),
                        expected.refit_path.predict(x),
                        atol=1e-6,
                    )

    def test_numpy_files_match_dense_fits(self) -> None:
        x = np.random.default_rng(42).normal(size=(251, 5))
        y = x[:, 0] - x[:, 1]
        solver = ProximalGradient()
        for order in ("C", "F"):
            path = self.directory / f"design-{order}.npy"
            np.save(path, x.copy(order=order))
            mapped = np.load(path, mmap_mode="r")
            raw = np.memmap(
                self.directory / f"raw-{order}",
                mode="w+",
                dtype=">f8",
                shape=x.shape,
                offset=19,
                order=order,
            )
            raw[:] = x
            raw.flush()
            for loss in (Gaussian(y), Binomial((y > 0).astype(float))):
                dense = Problem(x, loss, PENALTY).fit_with(solver)
                for design in (mapped, raw):
                    fit = Problem(design, loss, PENALTY).fit_with(solver)
                    np.testing.assert_allclose(
                        fit.coefficients, dense.coefficients, atol=1e-8
                    )
                    self.assertAlmostEqual(fit.intercept, dense.intercept)
                    self.assertAlmostEqual(fit.objective, dense.objective)
                    np.testing.assert_allclose(
                        fit.predict(design), dense.predict(x), atol=1e-8
                    )
                    np.testing.assert_allclose(
                        dense.predict(design), dense.predict(x), atol=1e-12
                    )

    def test_float32_matches_widened_values(self) -> None:
        x = np.random.default_rng(42).normal(size=(32771, 3)).astype(np.float32)
        x[0, 0] = np.finfo(np.float32).tiny
        dense = x.astype(np.float64)
        y = dense[:, 0] - dense[:, 2]
        solver = ProximalGradient()
        reference = Problem(dense, Gaussian(y), PENALTY).fit_with(solver)
        for order in ("C", "F"):
            for index, dtype in enumerate(("<f4", ">f4")):
                path = self.directory / f"float-{order}-{index}.npy"
                np.save(path, x.astype(dtype, order=order))
                mapped = np.load(path, mmap_mode="r")
                fit = Problem(mapped, Gaussian(y), PENALTY).fit_with(solver)
                np.testing.assert_allclose(
                    fit.coefficients, reference.coefficients, atol=1e-10
                )
                np.testing.assert_allclose(
                    fit.predict(mapped), reference.predict(dense), atol=1e-10
                )

    def test_structured_penalties_and_path_prediction(self) -> None:
        x = np.random.default_rng(42).normal(size=(41, 3))
        loss = Gaussian(x[:, 0] - x[:, 1], fit_intercept=False)
        path = self.directory / "structured.npy"
        np.save(path, x)
        mapped = np.load(path, mmap_mode="r")
        solver = ProximalGradient()
        for penalty in (
            ChainFusedLasso(0.1, 0.02),
            Slope([0.3, 0.2, 0.1]),
            GraphFusedLasso(0.1, 0.02, edges=[(0, 2)]),
            HypergraphTotalVariation(0.1, 0.02, hyperedges=[[0, 1, 2]]),
            GroupLinf(0.1, groups=[[0, 1, 2]]),
        ):
            with self.subTest(penalty=penalty):
                dense = Problem(x, loss, penalty).fit_with(solver)
                fit = Problem(mapped, loss, penalty).fit_with(solver)
                np.testing.assert_allclose(
                    fit.coefficients, dense.coefficients, atol=1e-8
                )
        fits = Problem(x, loss, PENALTY).fit_path_with(solver, [PENALTY, PENALTY])
        np.testing.assert_allclose(fits.predict(mapped), fits.predict(x), atol=1e-12)

    def test_partial_columns_and_estimator(self) -> None:
        x = np.random.default_rng(42).normal(size=(32771, 2))
        y = x[:, 0] + x[:, 1]
        path = self.directory / "tall.npy"
        np.save(path, np.asfortranarray(x))
        mapped = np.load(path, mmap_mode="r")
        estimator = PenalizedRegressor(penalty=PENALTY, solver=ProximalGradient())
        estimator.fit(mapped, y)
        default = PenalizedRegressor(penalty=PENALTY).fit(mapped, y)
        np.testing.assert_array_equal(default.coef_, estimator.coef_)
        np.testing.assert_allclose(
            estimator.predict(mapped), estimator.predict(x), atol=1e-12
        )
        with self.assertRaisesRegex(ValueError, "memmap"):
            estimator.fit(mapped[1:], y[1:])
        for fit in (Lasso(0.1).fit(x, y), Lasso(0.1).fit_path(x, y, [0.2, 0.1])):
            np.testing.assert_allclose(fit.predict(mapped), fit.predict(x), atol=1e-12)

    def test_outer_memoryview_rejected_before_estimator_copy(self) -> None:
        x = np.arange(60, dtype=np.uint64).reshape(20, 3)
        y = np.arange(20.0)
        estimator = PenalizedRegressor(penalty=PENALTY).fit(x.astype(float), y)
        x[-1, -1] = 2**53 + 1
        path = self.directory / "large-int.npy"
        np.save(path, x)
        mapped = np.load(path, mmap_mode="r")
        for view in (mapped.data, memoryview(mapped)):
            with self.assertRaisesRegex(ValueError, "memmap"):
                estimator.predict(view)
            with self.assertRaisesRegex(ValueError, "memmap"):
                estimator.fit(view, y)

    def test_anonymous_and_shared_arrays_are_dense(self) -> None:
        x = np.arange(60.0).reshape(20, 3)
        y = np.arange(20.0)
        expected = PenalizedRegressor(penalty=PENALTY).fit(x, y).predict(x)
        shared = SharedMemory(create=True, size=x.nbytes)
        self.addCleanup(shared.unlink)
        self.addCleanup(shared.close)
        anonymous = self.enterContext(mmap.mmap(-1, x.nbytes))
        for buffer in (anonymous, shared.buf):
            dense = np.ndarray(x.shape, dtype=x.dtype, buffer=buffer)
            dense[:] = x
            np.testing.assert_array_equal(
                PenalizedRegressor(penalty=PENALTY).fit(dense, y).predict(dense),
                expected,
            )

    def test_empty_paths_validate_mapped_values(self) -> None:
        x = np.arange(60.0).reshape(20, 3)
        loss = Gaussian(np.arange(20.0))
        solver = ProximalGradient()
        empty = Problem(x, loss, PENALTY).fit_path_with(solver, [])
        for bad, message in [(np.nan, "finite"), (2**53 + 1, "exact")]:
            path = self.directory / f"{message}.npy"
            values = x.astype(float if message == "finite" else np.uint64)
            values[-1, -1] = bad
            np.save(path, values)
            mapped = np.load(path, mmap_mode="r")
            with self.assertRaisesRegex((ValueError, RuntimeError), message):
                Problem(mapped, loss, PENALTY).fit_path_with(solver, [])
            with self.assertRaisesRegex((FloatingPointError, RuntimeError), message):
                empty.predict(mapped)

    def test_invalid_data(self) -> None:
        x = np.arange(60.0).reshape(20, 3)
        y = np.arange(20.0)
        fit = Problem(x, Gaussian(y), PENALTY).fit_with(ProximalGradient())
        path = self.directory / "invalid.npy"
        np.save(path, x[:, :2])
        with self.assertRaisesRegex(ValueError, "columns"):
            fit.predict(np.load(path, mmap_mode="r"))
        empty = Problem(x, Gaussian(y), PENALTY).fit_path_with(ProximalGradient(), [])
        with self.assertRaisesRegex(ValueError, "columns"):
            empty.predict(np.load(path, mmap_mode="r"))
        x[-1, -1] = np.nan
        np.save(path, x)
        mapped = np.load(path, mmap_mode="r")
        with self.assertRaisesRegex(ValueError, "finite"):
            Problem(mapped, Gaussian(y), PENALTY).fit_with(ProximalGradient())
        with self.assertRaisesRegex(FloatingPointError, "nonfinite"):
            fit.predict(mapped)
