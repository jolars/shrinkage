"""Composable Gaussian regression with the scikit-learn estimator protocol."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import fields, replace
from typing import Self

import numpy as np

from . import _buffered, _shrinkage
from ._common import FloatArray, Normalization
from .cross_validation import CrossValidation, CrossValidationFit
from .datafit import Gaussian
from .fit import HybridFit, ProximalFit
from .path import PathFit, PathOptions
from .penalty import ModelPenalty
from .problem import Problem
from .solver import HybridCoordinateDescent, ProximalGradient

__all__ = ["PenalizedRegressor"]

_COMPONENTS = ("penalty", "solver")
_Solver = HybridCoordinateDescent | ProximalGradient


def _component_parameters(component: object) -> dict[str, object]:
    if not isinstance(component, ModelPenalty | _Solver):
        return {}
    return {field.name: getattr(component, field.name) for field in fields(component)}


def _float_array(values: object, name: str, ndim: int) -> FloatArray:
    if hasattr(values, "format") and hasattr(values, "toarray"):
        raise ValueError(
            f"Sparse input is not supported for {name}; pass a dense array"
        )
    array = np.asarray(values)
    if array.dtype.kind == "c":
        raise ValueError(f"Complex data not supported for {name}")
    if array.ndim != ndim:
        raise ValueError(
            f"{name} must be {ndim}D, got shape {array.shape}. Reshape your data."
        )
    result = np.require(array, dtype=np.float64, requirements=["A", "E"])
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return result


class PenalizedRegressor:
    """Fit a single-response Gaussian model with a structured penalty.

    Pass a complete Shrinkage penalty and optionally a solver configuration.
    The default solver for in-memory inputs is :class:`HybridCoordinateDescent`.
    The unpenalized intercept and feature normalization follow :class:`Problem`.
    Coefficients, intercept, and predictions use the original input scale.

    Fitting accepts dense numeric array-like or SciPy CSC or CSR input and returns
    this estimator. For direct integer, float32 or float64 NumPy memmaps, use
    :class:`ProximalGradient` (the default for mapped inputs) with a single penalty.
    Fitted attributes include ``coef_``, ``intercept_``, ``n_features_in_``,
    ``n_iter_``, ``objective_``, and ``termination_``. Check ``termination_``
    before treating a fit as converged. The estimator can be cloned and tuned
    by scikit-learn, which is only needed when using its tools. A positive
    ``n_threads`` budget overrides the configured solver's thread budget.
    """

    def __init__(
        self,
        *,
        penalty: ModelPenalty,
        solver: _Solver | None = None,
        fit_intercept: bool = True,
        normalization: Normalization = "auto",
        n_threads: int | None = None,
    ) -> None:
        self.penalty = penalty
        self.solver = solver
        self.fit_intercept = fit_intercept
        self.normalization = normalization
        self.n_threads = n_threads

    def __sklearn_tags__(self) -> object:
        """Report regressor tags when called by scikit-learn."""
        from sklearn.utils import InputTags, RegressorTags, Tags, TargetTags

        return Tags(
            estimator_type="regressor",
            target_tags=TargetTags(required=True),
            regressor_tags=RegressorTags(),
            input_tags=InputTags(sparse=True),
        )

    def get_params(self, deep: bool = True) -> dict[str, object]:
        """Return constructor parameters and, if deep, component parameters."""
        params: dict[str, object] = {
            "penalty": self.penalty,
            "solver": self.solver,
            "fit_intercept": self.fit_intercept,
            "normalization": self.normalization,
            "n_threads": self.n_threads,
        }
        if deep:
            for name in _COMPONENTS:
                params.update(
                    (f"{name}__{key}", value)
                    for key, value in _component_parameters(params[name]).items()
                )
        return params

    def set_params(self, **params: object) -> Self:
        """Set parameters, replacing frozen components for nested updates."""
        current = self.get_params(deep=False)
        updates: dict[str, object] = {}
        nested: dict[str, dict[str, object]] = {}
        for key, value in params.items():
            name, separator, field = key.partition("__")
            if not separator and name in current:
                updates[name] = value
            elif separator and name in _COMPONENTS:
                nested.setdefault(name, {})[field] = value
            else:
                raise ValueError(f"Invalid parameter {key!r} for PenalizedRegressor")
        for name, changes in nested.items():
            component = updates.get(name, current[name])
            if not isinstance(component, ModelPenalty | _Solver):
                raise ValueError(f"Set {name!r} before tuning its parameters")
            valid = _component_parameters(component)
            for field in changes:
                if field not in valid:
                    raise ValueError(f"Invalid parameter {name + '__' + field!r}")
            # The nested parameter names are checked against the selected component.
            updates[name] = replace(component, **changes)  # type: ignore[arg-type]
        for name, value in updates.items():
            setattr(self, name, value)
        return self

    def _problem(self, X: object, y: object) -> tuple[Problem, _Solver]:
        if y is None:
            raise ValueError(
                "PenalizedRegressor requires y to be passed, but the target y is None"
            )
        sparse = hasattr(X, "format") and hasattr(X, "toarray")
        mapped = _buffered.metadata(X) is not None
        x = X if sparse or mapped else _float_array(X, "X", 2)
        target = _float_array(y, "y", 1)
        if isinstance(x, np.ndarray) and x.shape[1] == 0:
            raise ValueError(
                f"0 feature(s) (shape={x.shape}) while a minimum of 1 is required."
            )
        solver = self.solver
        if solver is None:
            solver = ProximalGradient() if mapped else HybridCoordinateDescent()
        if self.n_threads is not None:
            solver = replace(solver, n_threads=self.n_threads)
        problem = Problem(
            x,
            Gaussian(target, fit_intercept=self.fit_intercept),
            self.penalty,
            normalization=self.normalization,
        )
        return problem, solver

    def fit(self, X: object, y: object) -> Self:
        """Fit on dense or sparse features and a one-dimensional numeric response."""
        problem, solver = self._problem(X, y)
        result = problem.fit_with(solver)
        coefficients = result.coefficients
        if coefficients.size == 0:
            raise ValueError("X must contain at least one feature")
        self.coef_ = coefficients
        self.intercept_ = result.intercept
        self.n_features_in_ = self.coef_.size
        self.n_iter_ = result.iterations
        self.objective_ = result.objective
        self.termination_ = result.termination
        return self

    def fit_path(
        self, X: object, y: object, penalties: Iterable[ModelPenalty]
    ) -> PathFit[HybridFit] | PathFit[ProximalFit]:
        """Fit explicit penalties in caller order and return the owned path."""
        problem, solver = self._problem(X, y)
        return problem.fit_path_with(solver, penalties)

    def fit_regularization_path(
        self, X: object, y: object, options: PathOptions | None = None
    ) -> PathFit[HybridFit] | PathFit[ProximalFit]:
        """Fit an automatic path for the configured penalty."""
        problem, solver = self._problem(X, y)
        return problem.fit_regularization_path_with(solver, options)

    def cross_validate_path(
        self,
        X: object,
        y: object,
        penalties: Iterable[ModelPenalty],
        *,
        cv: CrossValidation | None = None,
    ) -> CrossValidationFit[HybridFit] | CrossValidationFit[ProximalFit]:
        """Score explicit penalties and refit the path on all rows."""
        problem, solver = self._problem(X, y)
        return problem.cross_validate_path_with(solver, penalties, cv=cv)

    def cross_validate_regularization_path(
        self,
        X: object,
        y: object,
        options: PathOptions | None = None,
        *,
        cv: CrossValidation | None = None,
    ) -> CrossValidationFit[HybridFit] | CrossValidationFit[ProximalFit]:
        """Score automatic candidates at fractions of each training-fold anchor."""
        problem, solver = self._problem(X, y)
        return problem.cross_validate_regularization_path_with(solver, options, cv=cv)

    def predict(self, X: object) -> FloatArray:
        """Predict response means on the original input scale."""
        if not hasattr(self, "coef_"):
            message = "PenalizedRegressor must be fitted before prediction"
            try:
                from sklearn.exceptions import NotFittedError
            except ImportError:
                raise ValueError(message) from None
            raise NotFittedError(message)
        if _buffered.metadata(X) is not None:
            values = _shrinkage._predict_memmap(X, self.coef_.tolist(), self.intercept_)
            return np.asarray(values, dtype=np.float64)
        if hasattr(X, "format") and hasattr(X, "toarray"):
            values = _shrinkage._predict_sparse(X, self.coef_.tolist(), self.intercept_)
            return np.asarray(values, dtype=np.float64)
        x = _float_array(X, "X", 2)
        if x.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {x.shape[1]} features, but PenalizedRegressor is expecting "
                f"{self.n_features_in_} features as input"
            )
        with np.errstate(over="raise", invalid="raise"):
            return x @ self.coef_ + self.intercept_

    def score(self, X: object, y: object) -> float:
        """Return the coefficient of determination (R²)."""
        prediction = self.predict(X)
        target = _float_array(y, "y", 1)
        if target.size != prediction.size:
            raise ValueError("y length must equal the number of X rows")
        if target.size < 2:
            return float("nan")
        residual = target - prediction
        centered = target - target.mean()
        residual_sum = float(residual @ residual)
        total_sum = float(centered @ centered)
        if total_sum == 0.0:
            return float(residual_sum == 0.0)
        return 1.0 - residual_sum / total_sum
