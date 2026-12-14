"""Exercise held-out scoring and full-data refits through the installed package."""

import json
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from test_paths import penalty_from_record

from shrinkage import (
    Binomial,
    ChainFusedLasso,
    ClusteredLasso,
    CrossValidation,
    CrossValidationFit,
    Gaussian,
    HybridCoordinateDescent,
    HybridFit,
    PathFit,
    PathOptions,
    Problem,
    ProximalFit,
    ProximalGradient,
    SelectionRule,
    Slope,
)


class CrossValidationTests(unittest.TestCase):
    def test_selection_and_refit_use_the_same_candidate_order(self) -> None:
        x = np.tile([[-1.0], [1.0]], (3, 1))
        y = x[:, 0] * np.repeat([0.2, 0.6, 1.0], 2)
        fold_ids = np.repeat(np.arange(3), 2)
        penalties = [Slope([0.25]), Slope([0.0]), Slope([0.25])]
        problem = Problem(
            x, Gaussian(y, fit_intercept=False), penalties[0], normalization="none"
        )
        solver = HybridCoordinateDescent()
        selections: tuple[tuple[SelectionRule, int], ...] = (
            ("minimum_error", 1),
            ("one_standard_error", 0),
        )
        for rule, selected in selections:
            with self.subTest(rule=rule):
                cv = problem.cross_validate_path_with(
                    solver,
                    penalties,
                    cv=CrossValidation(fold_ids=fold_ids, selection_rule=rule),
                )
                scores = np.array(
                    [
                        [0.1225, 0.36, 0.1225],
                        [0.0625, 0.0, 0.0625],
                        [0.7225, 0.36, 0.7225],
                    ]
                )
                np.testing.assert_array_equal(cv.fold_ids, fold_ids)
                np.testing.assert_allclose(cv.fold_scores, scores, atol=1e-12)
                np.testing.assert_allclose(cv.mean_scores, scores.mean(axis=0))
                np.testing.assert_allclose(
                    cv.standard_errors, scores.std(axis=0, ddof=1) / np.sqrt(3)
                )
                self.assertEqual(cv.metric, "mse")
                self.assertEqual(cv.selection_rule, rule)
                self.assertEqual(cv.minimum_index, 1)
                self.assertEqual(cv.one_standard_error_index, 0)
                self.assertEqual(cv.selected_index, selected)
                self.assertEqual(cv.refit_path.penalties, tuple(penalties))
                self.assertEqual(cv.penalty, penalties[selected])
                self.assertIsNone(cv.relative_strengths)
                np.testing.assert_allclose(
                    cv.fit.predict(x), x[:, 0] * (0.6 - penalties[selected].weights[0])
                )

    def test_cv_paths_scores_and_refits_match_typed_rust(self) -> None:
        fixture = json.loads(
            Path(__file__)
            .with_name("fixtures")
            .joinpath("cross_validation_rust.json")
            .read_text()
        )
        x = np.asarray(fixture["x"], dtype=np.float64)
        fold_ids = np.asarray(fixture["fold_ids"], dtype=np.intp)
        options = PathOptions(**fixture["options"])
        for case in fixture["cases"]:
            family = case["family"]
            y = np.asarray(fixture[f"{family}_y"], dtype=np.float64)
            datafit = Gaussian(y) if family == "gaussian" else Binomial(y)
            problem = Problem(x, datafit, penalty_from_record(case["base_penalty"]))
            solver = (
                HybridCoordinateDescent()
                if case["solver"] == "hybrid"
                else ProximalGradient()
            )
            with self.subTest(
                family=family, solver=case["solver"], penalty=problem.penalty
            ):
                penalties = [
                    penalty_from_record(record) for record in case["explicit_penalties"]
                ]
                explicit = problem.cross_validate_path_with(
                    solver,
                    penalties,
                    cv=CrossValidation(
                        fold_ids=fold_ids,
                        metric=case["explicit_metric"],
                        selection_rule="one_standard_error",
                    ),
                )
                automatic = problem.cross_validate_regularization_path_with(
                    solver, options, cv=CrossValidation(fold_ids=fold_ids)
                )
                self.assertEqual(explicit.metric, case["explicit_metric"])
                self.assertEqual(
                    automatic.metric, "mse" if family == "gaussian" else "log_loss"
                )
                self.assertEqual(explicit.refit_path.penalties, tuple(penalties))
                self.assertEqual(explicit.selection_rule, "one_standard_error")
                self.assertEqual(automatic.selection_rule, "minimum_error")
                for mode, cv in (("explicit", explicit), ("automatic", automatic)):
                    with self.subTest(mode=mode):
                        self.assert_rust_result(cv, case[mode], x, y, fold_ids)

    def assert_rust_result(
        self,
        cv: CrossValidationFit[HybridFit] | CrossValidationFit[ProximalFit],
        expected: dict[str, Any],
        x: npt.NDArray[np.float64],
        y: npt.NDArray[np.float64],
        fold_ids: npt.NDArray[np.intp],
    ) -> None:
        np.testing.assert_array_equal(cv.fold_ids, fold_ids)
        for property in (
            "fold_scores",
            "mean_scores",
            "standard_errors",
            "relative_strengths",
        ):
            actual = getattr(cv, property)
            if expected[property] is None:
                self.assertIsNone(actual)
            else:
                np.testing.assert_allclose(
                    actual, expected[property], rtol=1e-9, atol=1e-12
                )
        for property in ("minimum_index", "one_standard_error_index", "selected_index"):
            self.assertEqual(getattr(cv, property), expected[property])
        fold_paths: tuple[PathFit[HybridFit] | PathFit[ProximalFit], ...] = (
            cv.fold_paths
        )
        for path, lambdas in zip(
            (*fold_paths, cv.refit_path),
            (*expected["fold_lambdas"], expected["refit_lambdas"]),
            strict=True,
        ):
            self.assertEqual(path.termination, "completed")
            actual_lambdas = path.lambdas
            if lambdas is None:
                self.assertIsNone(actual_lambdas)
            else:
                assert actual_lambdas is not None
                np.testing.assert_allclose(actual_lambdas, lambdas, rtol=1e-12)
        for penalty, record in zip(
            cv.refit_path.penalties, expected["refit_penalties"], strict=True
        ):
            assert isinstance(penalty, ClusteredLasso | ChainFusedLasso | Slope)
            name, l1, fusion, weights = penalty._spec()
            expected_name, expected_l1, expected_fusion, expected_weights = (
                penalty_from_record(record)._spec()
            )
            self.assertEqual(name, expected_name)
            np.testing.assert_allclose(
                [l1, fusion], [expected_l1, expected_fusion], rtol=1e-12
            )
            if expected_weights is None:
                self.assertIsNone(weights)
            else:
                assert weights is not None
                np.testing.assert_allclose(weights, expected_weights, rtol=1e-12)

        held_out = []
        for fold, path in enumerate(fold_paths):
            held = fold_ids == fold
            predictions = path.predict(x[held])
            responses = y[held, None]
            if cv.metric == "mse":
                losses = (predictions - responses) ** 2
            elif cv.metric == "mae":
                losses = np.abs(predictions - responses)
            else:
                losses = np.logaddexp(0.0, predictions) - responses * predictions
                if cv.metric == "deviance":
                    saturated = -responses * np.log(responses) - (
                        1 - responses
                    ) * np.log1p(-responses)
                    losses = 2 * (losses - saturated)
            held_out.append(losses.mean(axis=0))
        scores = np.stack(held_out)
        np.testing.assert_allclose(cv.fold_scores, scores, atol=1e-12)
        np.testing.assert_allclose(cv.mean_scores, scores.mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(
            cv.standard_errors,
            scores.std(axis=0, ddof=1) / np.sqrt(len(scores)),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            cv.fit.predict(x), expected["predictions"], rtol=1e-9, atol=1e-12
        )
        np.testing.assert_array_equal(
            cv.fit.predict(x), cv.refit_path.predict(x)[:, cv.selected_index]
        )

    def test_automatic_cv_uses_only_training_rows_for_each_anchor(self) -> None:
        x = np.arange(9, dtype=np.float64).reshape(-1, 1)
        y = 0.4 * x[:, 0] + np.sin(x[:, 0])
        fold_ids = np.arange(9) % 3
        cv = CrossValidation(fold_ids=fold_ids)
        options = PathOptions(nlambda=5, min_points=1, deviance_ratio_tolerance=0.01)
        solver = HybridCoordinateDescent()
        penalty = Slope([1.0])
        original = Problem(
            x, Gaussian(y), penalty
        ).cross_validate_regularization_path_with(solver, options, cv=cv)
        changed_x, changed_y = x.copy(), y.copy()
        changed_x[fold_ids == 0] += 10.0
        changed_y[fold_ids == 0] += 30.0
        changed = Problem(
            changed_x, Gaussian(changed_y), penalty
        ).cross_validate_regularization_path_with(solver, options, cv=cv)
        before, after = original.fold_paths[0], changed.fold_paths[0]
        self.assertEqual(len(before), options.nlambda)
        self.assertEqual(len(changed.refit_path), options.nlambda)
        self.assertNotEqual(
            original.refit_path.lambda_start, changed.refit_path.lambda_start
        )
        np.testing.assert_array_equal(before.lambdas, after.lambdas)
        np.testing.assert_array_equal(before.coefficients, after.coefficients)
        np.testing.assert_array_equal(
            before.fits[0].preprocessing.centers, after.fits[0].preprocessing.centers
        )
        np.testing.assert_array_equal(
            before.fits[0].preprocessing.scales, after.fits[0].preprocessing.scales
        )
        self.assertFalse(np.allclose(original.fold_scores[0], changed.fold_scores[0]))
        original.fold_ids[:] = 0
        original.fold_scores[:] = 0
        np.testing.assert_array_equal(original.fold_ids, fold_ids)
        self.assertTrue(np.all(original.fold_scores > 0))

    def test_stratified_folds_repeat_and_balance_both_classes(self) -> None:
        x = np.arange(15, dtype=np.float64).reshape(-1, 1)
        y = np.array([0.0] * 7 + [1.0] * 8)
        penalty = Slope([0.3])
        problem = Problem(x, Binomial(y), penalty)
        solver = HybridCoordinateDescent()
        options = CrossValidation(n_folds=3, seed=19, stratified=True)
        first = problem.cross_validate_path_with(solver, [penalty], cv=options)
        second = problem.cross_validate_path_with(solver, [penalty], cv=options)
        np.testing.assert_array_equal(first.fold_ids, second.fold_ids)
        np.testing.assert_array_equal(first.fold_scores, second.fold_scores)
        for label in (0, 1):
            counts = np.bincount(first.fold_ids[y == label])
            self.assertLessEqual(counts.max() - counts.min(), 1)

    def test_invalid_folds_metrics_and_unconverged_points_report_context(self) -> None:
        x = np.arange(6, dtype=np.float64).reshape(-1, 1)
        penalty = Slope([0.0])
        problem = Problem(x, Gaussian(x[:, 0]), penalty)
        solver = HybridCoordinateDescent()
        for options, message in (
            (CrossValidation(fold_ids=[0, 0, 2, 2, 2, 2]), "every fold label"),
            (CrossValidation(fold_ids=[0, 1]), "assignment lengths must match"),
            (
                CrossValidation(fold_ids=[0, 0, 0, 1, 1, 1], n_folds=2),
                "fold_ids cannot be combined",
            ),
            (
                CrossValidation(metric="log_loss"),
                "does not support the problem's response family",
            ),
        ):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, message),
            ):
                problem.cross_validate_path_with(solver, [penalty], cv=options)
        with self.assertRaisesRegex(ValueError, "at least one candidate"):
            problem.cross_validate_path_with(solver, [])
        with self.assertRaisesRegex(ValueError, "copy=False"):
            problem.cross_validate_path_with(solver, [penalty], copy=False)
        with self.assertRaisesRegex(
            RuntimeError, "fold 0, candidate 0 did not converge"
        ):
            problem.cross_validate_path_with(
                ProximalGradient(max_iterations=1, initial_step=0.001),
                [penalty],
                cv=CrossValidation(n_folds=2),
            )
        binomial = Problem(
            x, Binomial(np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])), penalty
        )
        with self.assertRaisesRegex(
            ValueError, "fold 0 failed.*positive success and failure"
        ):
            binomial.cross_validate_path_with(
                solver, [penalty], cv=CrossValidation(fold_ids=[0, 0, 0, 1, 1, 1])
            )
