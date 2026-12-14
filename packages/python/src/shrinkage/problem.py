"""Compose dense data, a datafit, a complete penalty, and an explicit solver."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import overload

from ._common import Family, Normalization
from .cross_validation import CrossValidation, CrossValidationFit
from .datafit import Binomial, Gaussian
from .fit import HybridFit, ProximalFit
from .path import OptionsSpec, PathFit, PathOptions
from .penalty import ModelPenalty, PathPenalty, PenaltySpec
from .solver import HybridCoordinateDescent, ProximalGradient

__all__ = ["Problem"]


def _path_options(options: PathOptions | None) -> OptionsSpec:
    if options is None:
        options = PathOptions()
    if not isinstance(options, PathOptions):
        raise TypeError("options must be PathOptions")
    return options._spec()


def _path_penalties(
    base: PathPenalty, penalties: Iterable[PathPenalty]
) -> list[PenaltySpec]:
    points = tuple(penalties)
    if any(type(point) is not type(base) for point in points):
        raise TypeError("path penalties must have the same type as the problem penalty")
    return [point._spec() for point in points]


@dataclass(frozen=True, eq=False)
class Problem:
    """A dense single-response problem, fitted with an explicit solver.

    ``x`` and the datafit's response are retained by reference until fitting.
    Each ``fit_with`` call independently copies them into Rust-owned storage.
    The input contract and normalization presets match :class:`shrinkage.Lasso`.
    Penalties act on optimization-scale coefficients. Returned coefficients,
    intercepts, and predictions use the original input scale.

    ``GraphFusedLasso``, ``HypergraphTotalVariation``, and ``GroupLinf``
    support single Gaussian fits. ``ClusteredLasso``, ``ChainFusedLasso``,
    and ``Slope`` also support binomial fits, paths, and cross-validation.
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

    def _path_penalty(self) -> PathPenalty:
        if not isinstance(self.penalty, PathPenalty):
            raise ValueError(
                f"{type(self.penalty).__name__} supports single Gaussian fits "
                "via fit_with"
            )
        return self.penalty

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
        """Fit with Rust, releasing the GIL after copying all inputs.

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
        penalties: Iterable[PathPenalty],
        *,
        copy: bool = True,
    ) -> PathFit[HybridFit]: ...

    @overload
    def fit_path_with(
        self,
        solver: ProximalGradient,
        penalties: Iterable[PathPenalty],
        *,
        copy: bool = True,
    ) -> PathFit[ProximalFit]: ...

    def fit_path_with(
        self,
        solver: HybridCoordinateDescent | ProximalGradient,
        penalties: Iterable[PathPenalty],
        *,
        copy: bool = True,
    ) -> PathFit[HybridFit] | PathFit[ProximalFit]:
        """Fit complete penalties in caller order with Rust workspace reuse.

        All points must match the problem penalty's type. Both strengths and
        weights may change independently. Empty, repeated, and nonmonotone
        sequences are accepted. The problem's own penalty supplies only the
        type for explicit paths. HybridCoordinateDescent ``auto`` working sets
        resolve to ``ever_active``. Each point has its own solver budget, and finite
        iteration-limit fits warm-start subsequent points. Errors raise
        without returning a partial path. Dense input and GIL rules match fit.
        """
        family = self._validate(solver)
        base = self._path_penalty()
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
            PathFit(native, HybridFit)
            if isinstance(solver, HybridCoordinateDescent)
            else PathFit(native, ProximalFit)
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

        Scalar strengths multiply both clustered or chain strengths, or all
        SLOPE rank weights. Chain edge weights stay fixed. Paths with no finite
        zero threshold require an explicit ``lambda_start``. Free-intercept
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
            self._path_penalty()._spec(),
            options=path_options,
            copy=copy,
        )
        return (
            PathFit(native, HybridFit)
            if isinstance(solver, HybridCoordinateDescent)
            else PathFit(native, ProximalFit)
        )

    @overload
    def cross_validate_path_with(
        self,
        solver: HybridCoordinateDescent,
        penalties: Iterable[PathPenalty],
        *,
        cv: CrossValidation | None = None,
        copy: bool = True,
    ) -> CrossValidationFit[HybridFit]: ...

    @overload
    def cross_validate_path_with(
        self,
        solver: ProximalGradient,
        penalties: Iterable[PathPenalty],
        *,
        cv: CrossValidation | None = None,
        copy: bool = True,
    ) -> CrossValidationFit[ProximalFit]: ...

    def cross_validate_path_with(
        self,
        solver: HybridCoordinateDescent | ProximalGradient,
        penalties: Iterable[PathPenalty],
        *,
        cv: CrossValidation | None = None,
        copy: bool = True,
    ) -> CrossValidationFit[HybridFit] | CrossValidationFit[ProximalFit]:
        """Score explicit candidates and refit the complete path on all rows.

        Order the nonempty sequence by preference for simpler models. Each
        fold estimates preprocessing on its training rows and fits every
        candidate. Failed or nonconverged points raise an error with fold or
        refit context. Dense input and GIL rules match ``fit_with``.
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
        penalties: Iterable[PathPenalty] | None = None,
        options: OptionsSpec | None = None,
    ) -> CrossValidationFit[HybridFit] | CrossValidationFit[ProximalFit]:
        family = self._validate(solver)
        base = self._path_penalty()
        if cv is None:
            cv = CrossValidation()
        if not isinstance(cv, CrossValidation):
            raise TypeError("cv must be CrossValidation")
        native, folds, refit = solver._native().cross_validate(
            self.x,
            self.datafit.y,
            family,
            self.datafit.fit_intercept,
            self.normalization,
            base._spec(),
            cv=cv._spec(),
            penalties=None if penalties is None else _path_penalties(base, penalties),
            options=options,
            copy=copy,
        )
        if isinstance(solver, HybridCoordinateDescent):
            return CrossValidationFit(
                native,
                tuple(PathFit(path, HybridFit) for path in folds),
                PathFit(refit, HybridFit),
            )
        return CrossValidationFit(
            native,
            tuple(PathFit(path, ProximalFit) for path in folds),
            PathFit(refit, ProximalFit),
        )
