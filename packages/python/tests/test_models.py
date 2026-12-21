"""Exercise composition and numerical results through the installed package."""

from __future__ import annotations

import gc
import json
import math
import os
import unittest
import weakref
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import numpy.typing as npt

from shrinkage import (
    Binomial,
    ChainFusedLasso,
    ClusteredLasso,
    Gaussian,
    GraphFusedLasso,
    GroupLinf,
    HybridCoordinateDescent,
    HybridFit,
    HybridStep,
    HypergraphTotalVariation,
    Lasso,
    Normalization,
    PathOptions,
    PenalizedRegressor,
    Problem,
    ProximalFit,
    ProximalGradient,
    ScreeningDiagnostics,
    Slope,
    StoppingCriterion,
    WorkingSetDiagnostics,
    WorkingSetPolicy,
    _shrinkage,
)
from shrinkage.penalty import ModelPenalty

FloatArray = npt.NDArray[np.float64]
Penalty = ClusteredLasso | ChainFusedLasso | Slope


def penalties() -> tuple[Penalty, ...]:
    return (
        ClusteredLasso(0.03, 0.02),
        ChainFusedLasso(0.03, 0.02, weights=[0.0, 2.0, 0.5]),
        Slope([0.08, 0.04, 0.02, 0.0]),
    )


def objective(
    fit: ProximalFit, x: FloatArray, y: FloatArray, penalty: ModelPenalty
) -> float:
    eta = x @ fit.coefficients + fit.intercept
    if fit.family == "gaussian":
        loss = float(np.mean((y - eta) ** 2) / 2)
    else:
        loss = float(np.mean(np.logaddexp(0, eta) - y * eta))
    scales = fit.preprocessing.scales
    beta = fit.coefficients * (1 if scales is None else scales)
    if isinstance(penalty, Slope):
        return loss + float(np.asarray(penalty.weights) @ np.sort(abs(beta))[::-1])
    if isinstance(penalty, GroupLinf):
        magnitudes = [np.max(np.abs(beta[list(group)])) for group in penalty.groups]
        weights = 1.0 if penalty.weights is None else np.asarray(penalty.weights)
        return loss + penalty.strength * float(np.sum(weights * np.asarray(magnitudes)))
    value = penalty.l1 * float(abs(beta).sum())
    if isinstance(penalty, ClusteredLasso):
        value += penalty.fusion * sum(
            abs(float(beta[i] - beta[j]))
            for i in range(len(beta))
            for j in range(i + 1, len(beta))
        )
    elif isinstance(penalty, ChainFusedLasso):
        weights = 1 if penalty.weights is None else np.asarray(penalty.weights)
        value += penalty.fusion * float(np.sum(weights * abs(np.diff(beta))))
    else:
        differences = (
            [abs(beta[i] - beta[j]) for i, j in penalty.edges]
            if isinstance(penalty, GraphFusedLasso)
            else [np.ptp(beta[list(edge)]) for edge in penalty.hyperedges]
        )
        weights = 1.0 if penalty.weights is None else np.asarray(penalty.weights)
        value += penalty.fusion * float(np.sum(weights * np.asarray(differences)))
    return loss + value


def fit_problem(
    problem: Problem, solver: HybridCoordinateDescent | ProximalGradient
) -> ProximalFit:
    return problem.fit_with(solver)


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.x = np.array(
            [
                [0.0, 1.0, 3.0, 0.0],
                [1.0, 0.0, 3.0, 2.0],
                [2.0, 2.0, 3.0, 0.0],
                [3.0, -1.0, 3.0, 1.0],
                [4.0, 3.0, 3.0, 0.0],
                [5.0, 1.0, 3.0, 2.0],
                [6.0, 4.0, 3.0, 1.0],
                [7.0, -2.0, 3.0, 0.0],
            ]
        )
        self.y = np.array([1.0, 2.3, 0.8, 3.9, 4.2, 2.7, 6.1, 5.4])
        self.binary_y = np.array([0.1, 0.2, 0.25, 0.3, 0.65, 0.7, 0.8, 0.9])

    def test_hybrid_gram_uses_automatic_policy_and_accepts_overrides(self) -> None:
        x = self.x[:, [0, 1, 3]]
        problem = Problem(x, Gaussian(self.y), ClusteredLasso(0.03, 0.02))
        stopping = StoppingCriterion.proximal_gradient_mapping(1e-10)
        default = HybridCoordinateDescent(stopping=stopping)
        gram = HybridCoordinateDescent(stopping=stopping, precompute_gram=True)
        rows = HybridCoordinateDescent(stopping=stopping, precompute_gram=False)
        self.assertIsNone(default.precompute_gram)

        with patch.object(_shrinkage, "_Solver", wraps=_shrinkage._Solver) as native:
            fits = [problem.fit_with(solver) for solver in (default, gram, rows)]
        self.assertEqual(
            [call.kwargs["precompute_gram"] for call in native.hybrid.call_args_list],
            [None, True, False],
        )
        baseline = fits[-1].predict(x)
        for fit in fits:
            self.assertEqual(fit.termination, "converged")
            np.testing.assert_allclose(fit.predict(x), baseline, rtol=0.0, atol=1e-8)

    def test_native_gram_matches_hybrid_row_fit_on_tall_dense_design(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(size=(8192, 40)) + 4.0
        y = x[:, 0] - x[:, 1] + 0.1 * rng.normal(size=x.shape[0])
        penalties = [
            Slope(np.linspace(0.08, 0.01, x.shape[1])),
            Slope([0.01] * x.shape[1]),
        ]
        problem = Problem(x, Gaussian(y), penalties[0])
        stopping = StoppingCriterion.proximal_gradient_mapping(1e-8)
        native = HybridCoordinateDescent(
            n_threads=2, precompute_gram=True, stopping=stopping
        )
        rows = HybridCoordinateDescent(
            n_threads=2, precompute_gram=False, stopping=stopping
        )
        expected = problem.fit_path_with(rows, penalties)
        actual = problem.fit_path_with(native, penalties)
        for fit, reference in zip(actual.fits, expected.fits, strict=True):
            self.assertEqual(fit.termination, "converged")
            self.assertEqual(reference.termination, "converged")
            self.assertAlmostEqual(fit.objective, reference.objective, places=10)
            np.testing.assert_allclose(
                fit.predict(x), reference.predict(x), rtol=1e-7, atol=1e-7
            )

    def test_structured_gaussian_fits_match_known_optima(self) -> None:
        beta = np.array([1.0, -0.5, 1.0, 0.25, -0.25])
        x = np.eye(len(beta))
        # Choose a penalty subgradient at beta, including interior choices
        # for tied coefficients. With y = beta + n * subgradient and X = I,
        # stationarity of the strictly convex objective determines the fit.
        cases = (
            (
                GraphFusedLasso(
                    0.125,
                    0.25,
                    edges=[(0, 2), (1, 3), (3, 1), (2, 3)],
                    weights=[0.5, 1.0, 0.5, 0.25],
                ),
                [0.1875, -0.5, 0.125, 0.4375, -0.125],
                0.703125,
            ),
            (
                HypergraphTotalVariation(
                    0.125,
                    0.25,
                    hyperedges=[[0, 1, 2], [2, 3, 4], [2, 4, 0]],
                    weights=[1.0, 0.5, 0.25],
                ),
                [0.3125, -0.375, 0.375, 0.125, -0.3125],
                0.984375,
            ),
            (
                GroupLinf(
                    0.25,
                    groups=[[0, 1, 2], [1, 3, 4], [2, 4]],
                    weights=[0.5, 1.0, 0.25],
                ),
                [0.0625, -0.25, 0.125, 0.0, 0.0],
                0.3125,
            ),
        )
        mapping = StoppingCriterion.proximal_gradient_mapping(1e-9)
        gap_stopping = StoppingCriterion.duality_gap(1e-8)
        for penalty, subgradient, penalty_value in cases:
            y = beta + len(beta) * np.asarray(subgradient)
            problem = Problem(
                x, Gaussian(y, fit_intercept=False), penalty, normalization="none"
            )
            objective = np.mean((y - beta) ** 2) / 2 + penalty_value
            for solver in (HybridCoordinateDescent, ProximalGradient):
                with self.subTest(penalty=penalty, solver=solver):
                    fit = problem.fit_with(solver(stopping=mapping))
                    self.assertEqual(fit.termination, "converged")
                    np.testing.assert_allclose(fit.predict(x), beta, atol=1e-8)
                    self.assertAlmostEqual(fit.objective, objective, delta=1e-9)
                    gap = fit.duality_gap
                    assert gap is not None
                    self.assertGreaterEqual(gap, 0.0)
                    self.assertLess(gap, 1e-6)

                    fit = problem.fit_with(
                        solver(stopping=gap_stopping, screening=False)
                    )
                    self.assertEqual(fit.termination, "converged")
                    self.assertEqual(fit.stopping, gap_stopping)
                    self.assertAlmostEqual(
                        fit.stopping_threshold,
                        gap_stopping.relative * np.mean(y**2) / 2,
                    )
                    self.assertEqual(fit.stopping_value, fit.duality_gap)
                    self.assertLessEqual(fit.stopping_value, fit.stopping_threshold)
                    self.assertAlmostEqual(
                        fit.objective, objective, delta=fit.stopping_threshold
                    )
                    self.assertEqual(fit.screening_diagnostics.screened_features, 0)

    def test_structured_penalty_copies_topology_and_weights(self) -> None:
        topology = np.array([[0, 1], [1, 3]], dtype=np.int64)
        weights = np.array([0.75, 0.25])
        graph = GraphFusedLasso(0.1, 0.2, edges=topology, weights=weights)
        hypergraph = HypergraphTotalVariation(
            0.1, 0.2, hyperedges=topology, weights=weights
        )
        group = GroupLinf(0.1, groups=topology, weights=weights)
        topology[:] = -1
        weights[:] = np.nan
        for penalty, members in (
            (graph, graph.edges),
            (hypergraph, hypergraph.hyperedges),
            (group, group.groups),
        ):
            with self.subTest(penalty=penalty):
                self.assertEqual(members, ((0, 1), (1, 3)))
                self.assertEqual(penalty.weights, (0.75, 0.25))
                fit = Problem(self.x, Gaussian(self.y), penalty).fit_with(
                    HybridCoordinateDescent()
                )
                self.assertEqual(fit.termination, "converged")

    def test_structured_penalty_defaults_and_fit_scope(self) -> None:
        solver = ProximalGradient()
        for default, weighted in (
            (
                GraphFusedLasso(0.1, 0.2, edges=[(0, 2)]),
                GraphFusedLasso(0.1, 0.2, edges=[(0, 2)], weights=[1.0]),
            ),
            (
                HypergraphTotalVariation(0.1, 0.2, hyperedges=[[0, 1, 2]]),
                HypergraphTotalVariation(
                    0.1, 0.2, hyperedges=[[0, 1, 2]], weights=[1.0]
                ),
            ),
            (
                GroupLinf(0.1, groups=[[3, 0, 1, 2, 1]]),
                GroupLinf(0.1, groups=[[3, 0, 1, 2, 1]], weights=[1.0]),
            ),
        ):
            with self.subTest(penalty=default):
                problem = Problem(self.x, Gaussian(self.y), default)
                fit = problem.fit_with(solver)
                explicit = Problem(self.x, Gaussian(self.y), weighted).fit_with(solver)
                np.testing.assert_array_equal(fit.coefficients, explicit.coefficients)
                with self.assertRaisesRegex(ValueError, "requires a Gaussian datafit"):
                    Problem(self.x, Binomial(self.binary_y), default).fit_with(solver)
                path = problem.fit_path_with(solver, [weighted, default, default])
                self.assertEqual(path.penalties, (weighted, default, default))
                self.assertEqual(path.fits[-1].iterations, 0)
                np.testing.assert_allclose(
                    path.predict(self.x)[:, 1], fit.predict(self.x)
                )
                options = PathOptions(nlambda=3, lambda_min_ratio=0.1)
                automatic = problem.fit_regularization_path_with(solver, options)
                self.assertEqual(len(automatic), 3)
                np.testing.assert_allclose(automatic.fits[0].coefficients, 0, atol=1e-8)
                for cv in (
                    problem.cross_validate_path_with(solver, [weighted, default]),
                    problem.cross_validate_regularization_path_with(solver, options),
                ):
                    self.assertEqual(len(cv.fit.coefficients), self.x.shape[1])
                with self.assertRaisesRegex(ValueError, "requires a Gaussian datafit"):
                    Problem(self.x, Binomial(self.binary_y), default).fit_path_with(
                        solver, []
                    )

    def test_regressor_paths_handle_an_unpenalized_direction(self) -> None:
        penalty = GroupLinf(0.1, groups=[[0, 1, 2]])
        model = PenalizedRegressor(penalty=penalty)
        with self.assertRaisesRegex(ValueError, "no finite"):
            model.fit_regularization_path(self.x.tolist(), self.y)
        opts = PathOptions(nlambda=2, lambda_start=2.0, lambda_min_ratio=0.5)
        automatic = model.fit_regularization_path(self.x.tolist(), self.y, opts)
        self.assertEqual(automatic.maximum_penalty, np.inf)
        self.assertEqual(
            automatic.penalties, (GroupLinf(0.2, groups=[[0, 1, 2]]), penalty)
        )
        path = model.fit_path(self.x, self.y, [penalty])
        np.testing.assert_allclose(
            path.predict(self.x)[:, 0], automatic.predict(self.x)[:, 1], atol=1e-5
        )
        self.assertEqual(
            model.cross_validate_path(self.x, self.y, [penalty]).penalty, penalty
        )
        cv = model.cross_validate_regularization_path(self.x, self.y, opts)
        self.assertEqual(len(cv.refit_path), 2)
        self.assertFalse(hasattr(model, "coef_"))

    def test_invalid_structured_penalty_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "feature indices must be nonnegative"):
            GraphFusedLasso(0.1, 0.2, edges=[(-1, 2)])
        with self.assertRaises(TypeError):
            GroupLinf(0.1, groups=cast(Any, [[0, 1.5]]))
        invalid = (
            (GraphFusedLasso(0.1, 0.2, edges=[(2, 2)]), "invalid graph edge"),
            (GraphFusedLasso(0.1, 0.2, edges=[(0, 4)]), "invalid graph edge"),
            (HypergraphTotalVariation(0.1, 0.2, hyperedges=[[]]), "invalid hyperedge"),
            (
                HypergraphTotalVariation(0.1, 0.2, hyperedges=[[0, 1]], weights=[-1]),
                "invalid hyperedge",
            ),
            (GroupLinf(0.1, groups=[[4]]), "invalid infinity group"),
            (GroupLinf(np.inf, groups=[[0]]), "group strength"),
            (GroupLinf(0.1, groups=[[0, 1]], weights=[]), "one value per"),
        )
        for penalty, message in invalid:
            with (
                self.subTest(penalty=penalty),
                self.assertRaisesRegex(ValueError, message),
            ):
                Problem(self.x, Gaussian(self.y), penalty).fit_with(ProximalGradient())

    def test_all_diagnostics_match_typed_public_rust_fixtures(self) -> None:
        # Floating-point results can change the number of sweeps across platforms.
        fixture_path = Path(__file__).with_name("fixtures") / "model_rust.json"
        if reference := os.environ.get("SHRINKAGE_TEST_MODEL_FIXTURE"):
            fixture_path = Path(reference)
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        x = np.asarray(fixture["x"], dtype=np.float64)
        predict_x = np.asarray(fixture["predict_x"], dtype=np.float64)
        reference_penalties = (
            *penalties(),
            GraphFusedLasso(
                0.03,
                0.06,
                edges=[(0, 1), (1, 3), (3, 0), (1, 0)],
                weights=[0.5, 2.0, 0.25, 0.5],
            ),
            HypergraphTotalVariation(
                0.03,
                0.06,
                hyperedges=[[0, 1, 3], [2, 3], [1, 2, 0]],
                weights=[0.5, 2.0, 0.25],
            ),
            GroupLinf(
                0.08,
                groups=[[0, 1], [0, 1, 3], [1, 2], [3]],
                weights=[0.5, 2.0, 0.25, 0.5],
            ),
        )
        combinations = set()
        for case in fixture["cases"]:
            with self.subTest(case={k: v for k, v in case.items() if k != "expected"}):
                options = case["solver_options"].copy()
                options["stopping"] = StoppingCriterion(**options["stopping"])
                if case["solver"] == "hybrid":
                    options["working_set_policy"] = WorkingSetPolicy(
                        **options["working_set_policy"]
                    )
                    options["step_policy"] = HybridStep(**options["step_policy"])
                    solver: HybridCoordinateDescent | ProximalGradient = (
                        HybridCoordinateDescent(**options)
                    )
                else:
                    solver = ProximalGradient(**options)
                y = np.asarray(fixture[f"{case['family']}_y"], dtype=np.float64)
                datafit = (
                    Gaussian(y, fit_intercept=case["fit_intercept"])
                    if case["family"] == "gaussian"
                    else Binomial(y, fit_intercept=case["fit_intercept"])
                )
                penalty = reference_penalties[case["penalty"]]
                fit = Problem(x, datafit, penalty, normalization=case["normalization"])
                result = fit.fit_with(solver)
                expected = case["expected"]
                self.assertEqual(result.solver, case["solver"])
                self.assertEqual(result.family, case["family"])
                combinations.add((result.solver, result.family, case["penalty"]))
                for name, value in expected.items():
                    if name in ("centers", "scales"):
                        actual = getattr(result.preprocessing, name)
                    elif name == "predictions":
                        actual = result.predict(predict_x)
                    elif name == "screening_diagnostics":
                        self.assertEqual(
                            result.screening_diagnostics, ScreeningDiagnostics(**value)
                        )
                        continue
                    elif name == "working_set_diagnostics":
                        value = value.copy()
                        value["policy"] = WorkingSetPolicy(**value["policy"])
                        assert isinstance(result, HybridFit)
                        self.assertEqual(
                            result.working_set_diagnostics,
                            WorkingSetDiagnostics(**value),
                        )
                        continue
                    elif name == "step_policy":
                        assert isinstance(result, HybridFit)
                        self.assertEqual(result.step_policy, HybridStep(**value))
                        continue
                    else:
                        actual = getattr(result, name)
                    if value is None or isinstance(value, str | int):
                        self.assertEqual(actual, value, name)
                    else:
                        np.testing.assert_allclose(
                            actual, value, rtol=1e-10, atol=1e-12, err_msg=name
                        )
                self.assertEqual(result.stopping, options["stopping"])
                self.assertAlmostEqual(
                    result.objective, objective(result, x, y, penalty), delta=1e-11
                )
                if result.termination == "converged":
                    self.assertLessEqual(
                        result.stopping_value, result.stopping_threshold
                    )
        self.assertEqual(len(combinations), 18)

    def test_orthogonal_gaussian_solutions_and_exact_cluster_meaning(self) -> None:
        cases: tuple[tuple[Penalty, list[float], list[float]], ...] = (
            (
                ClusteredLasso(0.1, 0.2),
                [-2.2, -2.0, 2.0, 2.2],
                [-1.6, -1.6, 1.6, 1.6],
            ),
            (
                ChainFusedLasso(0.1, 0.4),
                [-2.2, -2.0, 2.0, 2.2],
                [-1.8, -1.8, 1.8, 1.8],
            ),
            (
                Slope([0.8, 0.4, 0.2, 0.0]),
                [-3.0, 3.0, 1.0, -1.0],
                [-2.4, 2.4, 0.9, -0.9],
            ),
            (
                ChainFusedLasso(0.1, 0.4, weights=[0.0, 2.0]),
                [2.0, -2.0, -2.0],
                [1.9, -1.9, -1.9],
            ),
            (
                ChainFusedLasso(0.1, 0.4, weights=[0.0, 1.0]),
                [2.0, 2.0, 2.0],
                [1.9, 1.9, 1.9],
            ),
        )
        stopping = StoppingCriterion.proximal_gradient_mapping(1e-10)
        for penalty, signal, expected in cases:
            x = np.sqrt(len(signal)) * np.eye(len(signal))
            y = x @ np.asarray(signal)
            for solver in (
                HybridCoordinateDescent(stopping=stopping),
                ProximalGradient(stopping=stopping),
            ):
                with self.subTest(penalty=penalty, solver=solver):
                    fit = Problem(
                        x,
                        Gaussian(y, fit_intercept=False),
                        penalty,
                        normalization="none",
                    ).fit_with(solver)
                    self.assertEqual(fit.termination, "converged")
                    np.testing.assert_allclose(fit.coefficients, expected, atol=2e-10)
                    self.assertAlmostEqual(
                        fit.objective, objective(fit, x, y, penalty), delta=1e-12
                    )
                    if isinstance(fit, HybridFit):
                        values = fit.cluster_values[fit.cluster_labels]
                        if isinstance(penalty, Slope):
                            values *= fit.coefficient_signs
                            self.assertEqual(
                                fit.cluster_labels[0], fit.cluster_labels[1]
                            )
                        np.testing.assert_allclose(values, expected, atol=2e-10)
                        if isinstance(penalty, ChainFusedLasso) and penalty.weights:
                            self.assertNotEqual(
                                fit.cluster_labels[0], fit.cluster_labels[1]
                            )

    def test_closed_form_logistic_fit_and_logits(self) -> None:
        x, y = np.ones((4, 1)), np.array([0.8, 0.7, 0.6, 0.9])
        for penalty in (
            ClusteredLasso(0.1, 2.0),
            ChainFusedLasso(0.1, 2.0),
            Slope([0.1]),
        ):
            for solver in (
                HybridCoordinateDescent(
                    stopping=StoppingCriterion.proximal_gradient_mapping(1e-10)
                ),
                ProximalGradient(
                    stopping=StoppingCriterion.proximal_gradient_mapping(1e-10)
                ),
            ):
                with self.subTest(penalty=penalty, solver=solver):
                    fit = Problem(
                        x,
                        Binomial(y, fit_intercept=False),
                        penalty,
                        normalization="none",
                    ).fit_with(solver)
                    self.assertEqual(fit.termination, "converged")
                    np.testing.assert_allclose(
                        fit.coefficients, [math.log(0.65 / 0.35)], atol=1e-9
                    )
                    np.testing.assert_allclose(fit.predict(x), x @ fit.coefficients)
                    gradient = 1 / (1 + np.exp(-fit.predict(x))) - y
                    self.assertLess(abs(float(gradient.mean()) + 0.1), 2e-10)

    def test_original_scale_prediction_and_cluster_reconstruction(self) -> None:
        for penalty in penalties():
            for datafit in (Gaussian(self.y), Binomial(self.binary_y)):
                fit = Problem(self.x, datafit, penalty).fit_with(
                    HybridCoordinateDescent()
                )
                scales = fit.preprocessing.scales
                assert scales is not None
                values = fit.cluster_values[fit.cluster_labels]
                if isinstance(penalty, Slope):
                    values *= fit.coefficient_signs
                np.testing.assert_allclose(
                    values, fit.coefficients * scales, atol=1e-12
                )
                new_x = self.x[:3] + 10
                np.testing.assert_allclose(
                    fit.predict(new_x), new_x @ fit.coefficients + fit.intercept
                )
                self.assertEqual(fit.cluster_labels.dtype, np.dtype(np.intp))
                self.assertEqual(fit.iterations, fit.pg_steps + fit.coordinate_sweeps)

    def test_zero_strength_limits(self) -> None:
        x = 2 * np.eye(4)
        for datafit in (
            Gaussian(np.array([-2.0, 1.0, 3.0, -1.0]), fit_intercept=False),
            Binomial(np.array([0.2, 0.4, 0.7, 0.8]), fit_intercept=False),
        ):
            y = cast(FloatArray, datafit.y)
            expected = (
                y / 2 if isinstance(datafit, Gaussian) else np.log(y / (1 - y)) / 2
            )
            for penalty in (
                ClusteredLasso(0.0, 0.0),
                ChainFusedLasso(0.0, 0.0),
                Slope([0.0] * 4),
            ):
                for solver in (HybridCoordinateDescent(), ProximalGradient()):
                    fit = Problem(x, datafit, penalty, normalization="none").fit_with(
                        solver
                    )
                    self.assertEqual(fit.termination, "converged")
                    np.testing.assert_allclose(fit.coefficients, expected, atol=1e-5)

    def test_screening_and_working_sets_preserve_the_original_solution(self) -> None:
        rng = np.random.default_rng(82)
        x = rng.normal(size=(40, 16))
        eta = x[:, :4] @ np.array([2.0, 2.0, -1.0, -1.0])
        for datafit in (Gaussian(eta), Binomial(1 / (1 + np.exp(-eta)))):
            for penalty in (
                ClusteredLasso(0.05, 0.01),
                ChainFusedLasso(0.05, 0.01),
                Slope(np.linspace(0.1, 0.01, 16)),
            ):
                problem = Problem(x, datafit, penalty)
                reference = problem.fit_with(
                    HybridCoordinateDescent(
                        screening=False,
                        working_set_policy=WorkingSetPolicy.disabled(),
                        stopping=StoppingCriterion.proximal_gradient_mapping(1e-8),
                    )
                )
                self.assertIsNone(reference.dual_certificate)
                self.assertIsNone(reference.dual_objective)
                self.assertIsNone(reference.duality_gap)
                for policy in (
                    WorkingSetPolicy.auto(),
                    WorkingSetPolicy.ever_active(),
                    WorkingSetPolicy.adaptive(1),
                    WorkingSetPolicy.adaptive(2, prune=False),
                ):
                    with self.subTest(
                        datafit=type(datafit), penalty=penalty, policy=policy
                    ):
                        fit = problem.fit_with(
                            HybridCoordinateDescent(
                                working_set_policy=policy,
                                stopping=StoppingCriterion.proximal_gradient_mapping(
                                    1e-8
                                ),
                            )
                        )
                        self.assertEqual(fit.termination, "converged")
                        self.assertAlmostEqual(
                            fit.objective, reference.objective, delta=1e-7
                        )
                        np.testing.assert_allclose(
                            fit.predict(x), reference.predict(x), atol=2e-5
                        )
                        self.assertNotEqual(
                            fit.working_set_diagnostics.policy.kind, "auto"
                        )

    def test_configuration_weights_are_owned_and_problem_inputs_are_live_until_fit(
        self,
    ) -> None:
        weights = np.array([0.08, 0.04, 0.02, 0.0])
        penalty = Slope(weights)
        weights[:] = -1
        self.assertEqual(penalty.weights, (0.08, 0.04, 0.02, 0.0))
        edge_weights = np.array([0.0, 2.0, 0.5])
        chain = ChainFusedLasso(0.03, 0.02, weights=edge_weights)
        edge_weights[:] = -1
        self.assertEqual(chain.weights, (0.0, 2.0, 0.5))
        y = self.y.copy()
        problem = Problem(self.x, Gaussian(y), penalty)
        first = problem.fit_with(HybridCoordinateDescent())
        y += 5
        second = problem.fit_with(HybridCoordinateDescent())
        np.testing.assert_allclose(
            second.predict(self.x), first.predict(self.x) + 5, atol=1e-5
        )

    def test_owned_fits_outlive_sources_and_return_independent_arrays(self) -> None:
        for solver in (HybridCoordinateDescent(), ProximalGradient()):
            x, y = self.x.copy(), self.y.copy()
            references = [weakref.ref(x), weakref.ref(y)]
            problem = Problem(x, Gaussian(y), penalties()[0])
            fit = problem.fit_with(solver)
            expected = fit.predict(x)
            x[:] = y[:] = -100
            del x, y, problem
            gc.collect()
            self.assertTrue(all(reference() is None for reference in references))
            arrays = [fit.coefficients, fit.predict(self.x), fit.dual_certificate]
            arrays += [fit.preprocessing.centers, fit.preprocessing.scales]
            if isinstance(fit, HybridFit):
                arrays += [fit.cluster_values, fit.coefficient_signs]
                fit.cluster_labels[:] = 100
            for array in arrays:
                if array is not None:
                    array[:] = 1000
            np.testing.assert_allclose(fit.predict(self.x), expected)
            with self.assertRaises(AttributeError):
                fit.__setattr__("intercept", 100.0)

    def test_full_proximal_products_preserve_rows_across_fits_and_paths(self) -> None:
        solver = ProximalGradient(
            screening=False, working_set_policy=WorkingSetPolicy.disabled()
        )
        points = [Slope([weight] * 4) for weight in (0.2, 0.1)]
        rows = Problem(self.x, Gaussian(self.y), points[0])
        columns = Problem(np.asfortranarray(self.x), Gaussian(self.y), points[0])
        np.testing.assert_allclose(
            rows.fit_with(solver).coefficients,
            columns.fit_with(solver).coefficients,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            rows.fit_path_with(solver, points).coefficients,
            columns.fit_path_with(solver, points).coefficients,
            atol=1e-8,
        )

    def test_strided_readonly_and_broadcast_inputs(self) -> None:
        for datafit_type, y in ((Gaussian, self.y), (Binomial, self.binary_y)):
            base_x, base_y = np.zeros((16, 8)), np.zeros(16)
            base_x[::2, ::2], base_y[::2] = self.x, y
            for solver in (HybridCoordinateDescent(), ProximalGradient()):
                expected = Problem(self.x, datafit_type(y), penalties()[0]).fit_with(
                    solver
                )
                for x_case, y_case in (
                    (np.asfortranarray(self.x), y.copy()),
                    (base_x[::2, ::2], base_y[::2]),
                    (self.x[::-1], y[::-1]),
                ):
                    x_case.flags.writeable = y_case.flags.writeable = False
                    actual = Problem(
                        x_case, datafit_type(y_case), penalties()[0]
                    ).fit_with(solver)
                    np.testing.assert_allclose(
                        actual.coefficients, expected.coefficients, atol=1e-8
                    )
                    self.assertFalse(x_case.flags.writeable)
                    self.assertFalse(y_case.flags.writeable)
                x_broadcast = np.broadcast_to(self.x[:1], self.x.shape)
                y_broadcast = np.broadcast_to(y[:1], y.shape)
                fit = Problem(
                    x_broadcast, datafit_type(y_broadcast), penalties()[0]
                ).fit_with(solver)
                self.assertTrue(np.isfinite(fit.predict(x_broadcast)).all())

    def test_empty_predictions_zero_features_and_single_observation(self) -> None:
        for solver in (HybridCoordinateDescent(), ProximalGradient()):
            for datafit in (Gaussian(self.y), Binomial(self.binary_y)):
                y = cast(FloatArray, datafit.y)
                expected = float(y.mean())
                if isinstance(datafit, Binomial):
                    expected = math.log(expected / (1 - expected))
                for penalty in (
                    ClusteredLasso(0.1, 0.2),
                    ChainFusedLasso(0.1, 0.2, weights=[]),
                    Slope([]),
                ):
                    fit = Problem(np.empty((8, 0)), datafit, penalty).fit_with(solver)
                    self.assertEqual(fit.coefficients.shape, (0,))
                    np.testing.assert_allclose(
                        fit.predict(np.empty((3, 0))), expected, atol=1e-5
                    )
                    empty = fit.predict(np.empty((0, 0)))
                    self.assertEqual(empty.shape, (0,))
                    self.assertEqual(empty.dtype, np.float64)
            for family in (Gaussian, Binomial):
                fit = Problem(
                    self.x[:1], family(np.array([0.4])), penalties()[0]
                ).fit_with(solver)
                self.assertEqual(fit.predict(np.empty((0, 4))).shape, (0,))

    def test_dense_contract_and_compatibility_errors(self) -> None:
        for solver in (HybridCoordinateDescent(), ProximalGradient()):
            for datafit_type, y in ((Gaussian, self.y), (Binomial, self.binary_y)):
                fit = Problem(self.x, datafit_type(y), penalties()[0]).fit_with(solver)
                for x in (
                    self.x.tolist(),
                    self.x.astype(np.float32),
                    self.x.view(np.ma.MaskedArray),
                ):
                    with self.assertRaises(TypeError):
                        Problem(x, datafit_type(y), penalties()[0]).fit_with(solver)
                    with self.assertRaises(TypeError):
                        fit.predict(x)
                for bad_y in (y.tolist(), y.astype(np.float32)):
                    with self.assertRaises(TypeError):
                        Problem(self.x, datafit_type(bad_y), penalties()[0]).fit_with(
                            solver
                        )
                for bad_y in (y[:, None], y[:-1], np.full(8, np.nan)):
                    with self.assertRaises(ValueError):
                        Problem(self.x, datafit_type(bad_y), penalties()[0]).fit_with(
                            solver
                        )
                nonfinite_x = self.x.copy()
                nonfinite_x[2, 1] = np.inf
                with self.assertRaisesRegex(ValueError, "row 2, column 1.*finite"):
                    Problem(nonfinite_x, datafit_type(y), penalties()[0]).fit_with(
                        solver
                    )
                with self.assertRaisesRegex(ValueError, "copy=False"):
                    Problem(self.x, datafit_type(y), penalties()[0]).fit_with(
                        solver, copy=False
                    )
                with self.assertRaisesRegex(ValueError, "copy=False"):
                    fit.predict(self.x, copy=False)
                with self.assertRaisesRegex(ValueError, "columns; expected 4"):
                    fit.predict(self.x[:, :3])
                for x in (self.x[0], np.full((8, 4), np.inf)):
                    with self.assertRaises(ValueError):
                        fit.predict(x)
        problem = Problem(self.x, Gaussian(self.y), penalties()[0])
        with self.assertRaisesRegex(TypeError, "solver must be"):
            problem.fit_with(cast(Any, object()))
        with self.assertRaisesRegex(TypeError, "datafit must be"):
            Problem(self.x, cast(Any, object()), penalties()[0]).fit_with(
                HybridCoordinateDescent()
            )
        with self.assertRaisesRegex(TypeError, "penalty must be"):
            Problem(self.x, Gaussian(self.y), cast(Any, object())).fit_with(
                HybridCoordinateDescent()
            )
        with self.assertRaisesRegex(ValueError, "normalization must be"):
            Problem(
                self.x,
                Gaussian(self.y),
                penalties()[0],
                normalization=cast(Normalization, "bad"),
            ).fit_with(HybridCoordinateDescent())

    def test_invalid_penalties_and_binomial_responses(self) -> None:
        invalid: tuple[Penalty, ...] = (
            ClusteredLasso(-1, 0),
            ClusteredLasso(0, np.nan),
            ChainFusedLasso(np.inf, 0),
            ChainFusedLasso(0, -1),
            ChainFusedLasso(0, 1, weights=[1]),
            ChainFusedLasso(0, 1, weights=[1, -1, 0]),
            Slope([1, 2, 0, 0]),
            Slope([1, np.nan, 0, 0]),
            Slope([1]),
        )
        for solver in (HybridCoordinateDescent(), ProximalGradient()):
            for penalty in invalid:
                with self.subTest(penalty=penalty), self.assertRaises(ValueError):
                    Problem(self.x, Gaussian(self.y), penalty).fit_with(solver)
            for bad in (-0.1, 1.1):
                y = self.binary_y.copy()
                y[0] = bad
                with self.assertRaisesRegex(ValueError, r"row 0.*\[0, 1\]"):
                    Problem(self.x, Binomial(y), penalties()[0]).fit_with(solver)
        for weights in ([[1, 2]], 1.0):
            with self.assertRaisesRegex(ValueError, "one-dimensional"):
                Slope(weights)
        with self.assertRaisesRegex(TypeError, "real numbers"):
            Slope(["bad"])

    def test_invalid_controls_and_solver_specific_stopping(self) -> None:
        problem = Problem(self.x, Gaussian(self.y), penalties()[0])
        for solver_type in (HybridCoordinateDescent, ProximalGradient):
            with self.assertRaisesRegex(
                ValueError, "unsupported fit combination.*mapping"
            ):
                problem.fit_with(
                    solver_type(stopping=StoppingCriterion.kkt_violation())
                )
            for relative, absolute in ((0.0, 0.0), (-1.0, 0.0), (1e-6, np.inf)):
                with self.assertRaisesRegex(ValueError, "duality-gap tolerances"):
                    stopping = StoppingCriterion.duality_gap(
                        relative, absolute=absolute
                    )
                    problem.fit_with(solver_type(stopping=stopping))
        with self.assertRaisesRegex(ValueError, "unsupported fit combination"):
            Lasso(0.1, stopping=StoppingCriterion.proximal_gradient_mapping()).fit(
                self.x, self.y
            )
        for value in (-1.0, 0.0, np.nan, np.inf):
            for solver_type in (HybridCoordinateDescent, ProximalGradient):
                with self.assertRaisesRegex(ValueError, "tolerance.*positive"):
                    problem.fit_with(
                        solver_type(
                            stopping=StoppingCriterion.proximal_gradient_mapping(value)
                        )
                    )
        for solver in (
            HybridCoordinateDescent(max_iterations=0),
            HybridCoordinateDescent(max_iterations=-1),
            HybridCoordinateDescent(cluster_sweeps=0),
            HybridCoordinateDescent(check_every=0),
            HybridCoordinateDescent(max_outer_iterations=0),
            HybridCoordinateDescent(max_inner_iterations=-1),
            HybridCoordinateDescent(max_outer_backtracks=-1),
            HybridCoordinateDescent(working_set_policy=WorkingSetPolicy.adaptive(0)),
            HybridCoordinateDescent(
                step_policy=HybridStep.backtracking(initial_curvature=0)
            ),
            HybridCoordinateDescent(
                step_policy=HybridStep.backtracking(max_backtracks=-1)
            ),
            ProximalGradient(max_iterations=0),
            ProximalGradient(initial_step=-1),
            ProximalGradient(max_backtracks=-1),
        ):
            with self.subTest(solver=solver), self.assertRaises(ValueError):
                problem.fit_with(solver)
        with self.assertRaisesRegex(ValueError, "relative must be zero"):
            problem.fit_with(
                HybridCoordinateDescent(
                    stopping=StoppingCriterion("proximal_gradient_mapping", 1e-6, 1e-6)
                )
            )

    def test_iteration_limits_and_line_search_errors(self) -> None:
        for datafit in (Gaussian(self.y), Binomial(self.binary_y)):
            problem = Problem(self.x, datafit, penalties()[0])
            for solver in (
                HybridCoordinateDescent(max_iterations=1),
                ProximalGradient(max_iterations=1),
            ):
                fit = problem.fit_with(solver)
                self.assertEqual(fit.termination, "iteration_limit")
                self.assertEqual(fit.iterations, 1)
                self.assertGreater(fit.stopping_value, fit.stopping_threshold)
                self.assertTrue(np.isfinite(fit.predict(self.x)).all())
            for solver in (
                HybridCoordinateDescent(
                    step_policy=HybridStep.backtracking(
                        initial_curvature=1e-20, max_backtracks=0
                    )
                ),
                ProximalGradient(initial_step=1e20, max_backtracks=0),
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "line search failed.*iteration"
                ):
                    problem.fit_with(solver)

    def test_nonfinite_arithmetic_preserves_error_context(self) -> None:
        for solver in (HybridCoordinateDescent(), ProximalGradient()):
            with self.assertRaisesRegex(
                FloatingPointError, "nonfinite arithmetic.*iteration 0"
            ):
                Problem(
                    np.array([[1e308], [-1e308]]),
                    Gaussian(np.array([1.0, -1.0])),
                    ClusteredLasso(0.1, 0),
                    normalization="none",
                ).fit_with(solver)
            fit = Problem(
                np.array([[0.0], [1.0]]),
                Gaussian(np.array([0.0, 10.0])),
                ClusteredLasso(0, 0),
                normalization="none",
            ).fit_with(solver)
            with self.assertRaisesRegex(FloatingPointError, "predicting.*iteration"):
                fit.predict(np.array([[1e308]]))

    def test_same_problem_and_solver_support_concurrent_fits(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        for solver in (HybridCoordinateDescent(), ProximalGradient()):
            for datafit in (Gaussian(self.y), Binomial(self.binary_y)):
                problem = Problem(self.x, datafit, penalties()[2])
                expected = problem.fit_with(solver)
                with ThreadPoolExecutor(max_workers=2) as executor:
                    futures = [
                        executor.submit(fit_problem, problem, solver) for _ in range(4)
                    ]
                    for future in futures:
                        fit = future.result()
                        np.testing.assert_array_equal(
                            fit.coefficients, expected.coefficients
                        )
                        self.assertEqual(fit.objective, expected.objective)

    def test_public_diagnostics_are_ordinary_immutable_records(self) -> None:
        fit = Problem(self.x, Gaussian(self.y), penalties()[0]).fit_with(
            HybridCoordinateDescent()
        )
        self.assertIn("full_checks", asdict(fit.working_set_diagnostics))
        self.assertIn("certificate_passes", asdict(fit.screening_diagnostics))


if __name__ == "__main__":
    unittest.main()
