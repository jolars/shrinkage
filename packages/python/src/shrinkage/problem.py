"""Compose a design, datafit, complete penalty, and explicit solver."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import overload

from ._common import Family, Normalization
from .cross_validation import CrossValidation, CrossValidationFit, _cv_options
from .datafit import Binomial, Gaussian
from .fit import HybridFit, ProximalFit
from .path import OptionsSpec, PathFit, PathOptions, _model_path, _path_options
from .penalty import FitPenaltySpec, ModelPenalty
from .solver import HybridCoordinateDescent, ProximalGradient

__all__ = ["Problem"]


def _path_penalties(
    base: ModelPenalty, penalties: Iterable[ModelPenalty]
) -> list[FitPenaltySpec]:
    points = tuple(penalties)
    if any(type(point) is not type(base) for point in points):
        raise TypeError("path penalties must have the same type as the problem penalty")
    return [point._spec() for point in points]


@dataclass(frozen=True, eq=False)
class Problem:
    """A single-response problem with an explicit solver.

    ``x`` and the datafit's response are retained by reference until fitting.
    Each ``fit_with`` call copies in-memory arrays into Rust-owned storage.
    With ``ProximalGradient``, fits, paths and cross-validation accept direct
    2D integer, float32 or float64 NumPy memmaps in C or Fortran order,
    including memory-mapped ``.npy`` files.
    Cross-validation can run folds concurrently within the solver thread budget.
    Each fold streams blocks serially. Flush writes and keep the backing
    file unchanged during fitting. Views and copy-on-write modes are unsupported.
    The input contract and normalization presets match :class:`shrinkage.Lasso`.
    Penalties act on optimization-scale coefficients. Returned coefficients,
    intercepts, and predictions use the original input scale.

    ``GraphFusedLasso``, ``HypergraphTotalVariation``, and ``GroupLinf``
    support Gaussian fits, paths, and cross-validation. ``ClusteredLasso``,
    ``ChainFusedLasso``, and ``Slope`` also support binomial data.
    """

    x: object = field(repr=False)
    datafit: Gaussian | Binomial
    penalty: ModelPenalty
    normalization: Normalization = field(default="auto", kw_only=True)

    def _validate(self, solver: HybridCoordinateDescent | ProximalGradient) -> Family:
        if not isinstance(self.datafit, Gaussian | Binomial):
            raise TypeError("datafit must be Gaussian or Binomial")
        if not isinstance(self.penalty, ModelPenalty):
            raise TypeError(
                "penalty must be ClusteredLasso, ChainFusedLasso, Slope, "
                "GraphFusedLasso, HypergraphTotalVariation, or GroupLinf"
            )
        if not isinstance(solver, HybridCoordinateDescent | ProximalGradient):
            raise TypeError(
                "solver must be HybridCoordinateDescent or ProximalGradient"
            )
        return "gaussian" if isinstance(self.datafit, Gaussian) else "binomial"

    @overload
    def fit_with(
        self, solver: HybridCoordinateDescent, *, copy: bool = True
    ) -> HybridFit: ...

    @overload
    def fit_with(
        self, solver: ProximalGradient, *, copy: bool = True
    ) -> ProximalFit: ...

    def fit_with(
        self, solver: HybridCoordinateDescent | ProximalGradient, *, copy: bool = True
    ) -> HybridFit | ProximalFit:
        """Fit with Rust, releasing the GIL during optimization.

        Inputs must remain unchanged until this call returns. ``copy=False``
        is unsupported. Invalid inputs or incompatible stopping rules raise
        ``TypeError`` or ``ValueError``. Nonfinite arithmetic raises
        ``FloatingPointError``, and line-search failures raise ``RuntimeError``.
        Iteration limits return finite results with ``termination`` equal to
        ``"iteration_limit"``. Results retain no problem or training arrays.
        """
        family = self._validate(solver)
        native = solver._native().fit(
            self.x,
            self.datafit.y,
            family,
            self.datafit.fit_intercept,
            self.normalization,
            self.penalty._spec(),
            copy=copy,
        )
        return (
            HybridFit(native)
            if isinstance(solver, HybridCoordinateDescent)
            else ProximalFit(native)
        )

    @overload
    def fit_path_with(
        self,
        solver: HybridCoordinateDescent,
        penalties: Iterable[ModelPenalty],
        *,
        copy: bool = True,
    ) -> PathFit[HybridFit]: ...

    @overload
    def fit_path_with(
        self,
        solver: ProximalGradient,
        penalties: Iterable[ModelPenalty],
        *,
        copy: bool = True,
    ) -> PathFit[ProximalFit]: ...

    def fit_path_with(
        self,
        solver: HybridCoordinateDescent | ProximalGradient,
        penalties: Iterable[ModelPenalty],
        *,
        copy: bool = True,
    ) -> PathFit[HybridFit] | PathFit[ProximalFit]:
        """Fit complete penalties in caller order with Rust workspace reuse.

        All points must match the problem penalty's type. Both strengths and
        weights may change independently. Empty, repeated, and nonmonotone
        sequences are accepted. The problem's own penalty supplies only the
        type for explicit paths. Where supported, ``auto`` working sets resolve
        to ``ever_active``. Each point has its own solver budget, and finite
        iteration-limit fits warm-start subsequent points. Errors raise without
        returning a partial path. Input and GIL rules match fit.
        """
        family = self._validate(solver)
        base = self.penalty
        native = solver._native().path(
            self.x,
            self.datafit.y,
            family,
            self.datafit.fit_intercept,
            self.normalization,
            base._spec(),
            penalties=_path_penalties(base, penalties),
            copy=copy,
        )
        return (
            _model_path(native, HybridFit)
            if isinstance(solver, HybridCoordinateDescent)
            else _model_path(native, ProximalFit)
        )

    @overload
    def fit_regularization_path_with(
        self,
        solver: HybridCoordinateDescent,
        options: PathOptions | None = None,
        *,
        copy: bool = True,
    ) -> PathFit[HybridFit]: ...

    @overload
    def fit_regularization_path_with(
        self,
        solver: ProximalGradient,
        options: PathOptions | None = None,
        *,
        copy: bool = True,
    ) -> PathFit[ProximalFit]: ...

    def fit_regularization_path_with(
        self,
        solver: HybridCoordinateDescent | ProximalGradient,
        options: PathOptions | None = None,
        *,
        copy: bool = True,
    ) -> PathFit[HybridFit] | PathFit[ProximalFit]:
        """Generate and warm-fit a decreasing sequence from Rust's null model.

        Scalar strengths multiply the base L1 and fusion strengths, the
        group multiplier, or all SLOPE rank weights. Topology weights stay fixed.
        Paths with no finite zero threshold require an explicit ``lambda_start``.
        Free-intercept
        binomial paths reject all-zero or all-one responses because their
        null optimum is not finite. Inputs are copied once for the whole path.
        """
        family = self._validate(solver)
        path_options = _path_options(options)
        native = solver._native().path(
            self.x,
            self.datafit.y,
            family,
            self.datafit.fit_intercept,
            self.normalization,
            self.penalty._spec(),
            options=path_options,
            copy=copy,
        )
        return (
            _model_path(native, HybridFit)
            if isinstance(solver, HybridCoordinateDescent)
            else _model_path(native, ProximalFit)
        )

    @overload
    def cross_validate_path_with(
        self,
        solver: HybridCoordinateDescent,
        penalties: Iterable[ModelPenalty],
        *,
        cv: CrossValidation | None = None,
        copy: bool = True,
    ) -> CrossValidationFit[HybridFit]: ...

    @overload
    def cross_validate_path_with(
        self,
        solver: ProximalGradient,
        penalties: Iterable[ModelPenalty],
        *,
        cv: CrossValidation | None = None,
        copy: bool = True,
    ) -> CrossValidationFit[ProximalFit]: ...

    def cross_validate_path_with(
        self,
        solver: HybridCoordinateDescent | ProximalGradient,
        penalties: Iterable[ModelPenalty],
        *,
        cv: CrossValidation | None = None,
        copy: bool = True,
    ) -> CrossValidationFit[HybridFit] | CrossValidationFit[ProximalFit]:
        """Score explicit candidates and refit the complete path on all rows.

        Order the nonempty sequence by preference for simpler models. Each
        fold estimates preprocessing on its training rows and fits every
        candidate. Failed or nonconverged points raise an error with fold or
        refit context. Input and GIL rules match ``fit_with``.
        """
        return self._cross_validate(solver, cv, copy=copy, penalties=penalties)

    @overload
    def cross_validate_regularization_path_with(
        self,
        solver: HybridCoordinateDescent,
        options: PathOptions | None = None,
        *,
        cv: CrossValidation | None = None,
        copy: bool = True,
    ) -> CrossValidationFit[HybridFit]: ...

    @overload
    def cross_validate_regularization_path_with(
        self,
        solver: ProximalGradient,
        options: PathOptions | None = None,
        *,
        cv: CrossValidation | None = None,
        copy: bool = True,
    ) -> CrossValidationFit[ProximalFit]: ...

    def cross_validate_regularization_path_with(
        self,
        solver: HybridCoordinateDescent | ProximalGradient,
        options: PathOptions | None = None,
        *,
        cv: CrossValidation | None = None,
        copy: bool = True,
    ) -> CrossValidationFit[HybridFit] | CrossValidationFit[ProximalFit]:
        """Score automatic candidates at fractions of each training-fold anchor.

        Each fold estimates its own preprocessing and starting anchor, unless
        ``lambda_start`` supplies a common anchor. The full-data path is
        fitted after selection. Cross-validation disables early stopping so
        every fold and the refit path use all requested fractions.
        """
        return self._cross_validate(
            solver, cv, copy=copy, options=_path_options(options)
        )

    def _cross_validate(
        self,
        solver: HybridCoordinateDescent | ProximalGradient,
        cv: CrossValidation | None,
        *,
        copy: bool,
        penalties: Iterable[ModelPenalty] | None = None,
        options: OptionsSpec | None = None,
    ) -> CrossValidationFit[HybridFit] | CrossValidationFit[ProximalFit]:
        family = self._validate(solver)
        base = self.penalty
        native, folds, refit = solver._native().cross_validate(
            self.x,
            self.datafit.y,
            family,
            self.datafit.fit_intercept,
            self.normalization,
            base._spec(),
            cv=_cv_options(cv),
            penalties=None if penalties is None else _path_penalties(base, penalties),
            options=options,
            copy=copy,
        )
        if isinstance(solver, HybridCoordinateDescent):
            return CrossValidationFit(
                native,
                tuple(_model_path(path, HybridFit) for path in folds),
                _model_path(refit, HybridFit),
            )
        return CrossValidationFit(
            native,
            tuple(_model_path(path, ProximalFit) for path in folds),
            _model_path(refit, ProximalFit),
        )
