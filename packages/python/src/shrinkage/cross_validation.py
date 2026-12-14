"""Held-out path scores, tuning selection, and full-data refits."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from operator import index
from typing import TYPE_CHECKING, Generic, Literal, SupportsIndex

import numpy as np
import numpy.typing as npt

from . import _shrinkage
from ._common import FloatArray
from .path import FitT, PathFit
from .penalty import ModelPenalty

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["CrossValidation", "CrossValidationFit", "SelectionRule", "ValidationMetric"]

SelectionRule = Literal["minimum_error", "one_standard_error"]
ValidationMetric = Literal["mse", "mae", "log_loss", "deviance"]
OptionsSpec = tuple[
    tuple[int, ...] | None,
    int | None,
    int,
    bool,
    ValidationMetric | None,
    SelectionRule,
]


@dataclass(frozen=True, init=False)
class CrossValidation:
    """Configure K-fold validation of a complete regularization path.

    Provide consecutive zero-based ``fold_ids`` in observation order or use
    ``n_folds`` generated folds. The default count is the smaller of ten and
    the number of observations. ``seed`` controls the reproducible shuffle.
    Set ``stratified=True`` to balance binary binomial responses across
    generated folds.

    Gaussian models use ``mse`` by default and also support ``mae``. Binomial
    models use ``log_loss`` by default and also support ``deviance``. The
    minimum-error rule selects the first lowest-loss point. The one-standard-
    error rule selects the first point within one standard error of it.
    Order explicit candidates from most to least preferred for simplicity.
    """

    fold_ids: tuple[int, ...] | None
    n_folds: int | None
    seed: int
    stratified: bool
    metric: ValidationMetric | None
    selection_rule: SelectionRule

    def __init__(
        self,
        *,
        fold_ids: Iterable[SupportsIndex] | None = None,
        n_folds: int | None = None,
        seed: int = 0,
        stratified: bool = False,
        metric: ValidationMetric | None = None,
        selection_rule: SelectionRule = "minimum_error",
    ) -> None:
        object.__setattr__(
            self, "fold_ids", None if fold_ids is None else tuple(map(index, fold_ids))
        )
        object.__setattr__(self, "n_folds", n_folds)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "stratified", stratified)
        object.__setattr__(self, "metric", metric)
        object.__setattr__(self, "selection_rule", selection_rule)

    def _spec(self) -> OptionsSpec:
        return (
            self.fold_ids,
            self.n_folds,
            self.seed,
            self.stratified,
            self.metric,
            self.selection_rule,
        )


def _cv_options(cv: CrossValidation | None) -> OptionsSpec:
    if cv is None:
        cv = CrossValidation()
    if not isinstance(cv, CrossValidation):
        raise TypeError("cv must be CrossValidation")
    return cv._spec()


@dataclass(frozen=True, eq=False)
class CrossValidationFit(Generic[FitT]):
    """Owned training-fold paths, held-out scores, and full-data refits.

    Candidate indices follow the input order for explicit paths and decreasing
    relative strength for automatic paths. Arrays are independent snapshots.
    """

    _native: _shrinkage._ModelCrossValidation = field(repr=False)
    fold_paths: tuple[PathFit[FitT], ...]
    refit_path: PathFit[FitT]

    @property
    def fold_ids(self) -> npt.NDArray[np.intp]:
        """Zero-based held-out fold for each observation, in input row order."""
        return np.asarray(self._native.fold_ids, dtype=np.intp)

    @property
    def fold_scores(self) -> FloatArray:
        """Mean held-out losses per fold, shape ``(n_folds, n_candidates)``."""
        return np.asarray(self._native.fold_scores, dtype=np.float64)

    @property
    def mean_scores(self) -> FloatArray:
        """Mean losses with equal fold weights, shape ``(n_candidates,)``."""
        return np.asarray(self._native.mean_scores, dtype=np.float64)

    @property
    def standard_errors(self) -> FloatArray:
        """Sample standard deviations of fold losses divided by sqrt(n_folds)."""
        return np.asarray(self._native.standard_errors, dtype=np.float64)

    @property
    def relative_strengths(self) -> FloatArray | None:
        """Shared fractions of each path's anchor, or ``None`` for explicit paths."""
        values = self._native.relative_strengths
        return None if values is None else np.asarray(values, dtype=np.float64)

    @property
    def metric(self) -> ValidationMetric:
        """Held-out loss used to score each candidate."""
        return self._native.metric

    @property
    def selection_rule(self) -> SelectionRule:
        """Rule used to choose the reported full-data fit."""
        return self._native.selection_rule

    @property
    def minimum_index(self) -> int:
        """Zero-based index of the first minimum-loss candidate."""
        return self._native.minimum_index

    @property
    def one_standard_error_index(self) -> int:
        """Index of the first candidate within one standard error of the minimum."""
        return self._native.one_standard_error_index

    @property
    def selected_index(self) -> int:
        """Candidate index picked by ``selection_rule``."""
        return self._native.selected_index

    @property
    def fit(self) -> FitT:
        """Selected full-data model with original-scale parameters."""
        return self.refit_path.fits[self.selected_index]

    @property
    def penalty(self) -> ModelPenalty | float:
        """Complete penalty used by the selected full-data model."""
        return self.refit_path.penalties[self.selected_index]

    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Plot mean validation losses with one-standard-error bars.

        Automatic paths use relative penalty strengths on a descending log
        axis. Explicit paths use zero-based candidate indices that correspond
        to ``refit_path.penalties``. Both selection rules are marked. Supply
        Matplotlib axes or let this method create them. Requires the ``plot``
        extra and returns the axes for customization or saving.
        """
        try:
            from matplotlib import pyplot as plt
            from matplotlib.ticker import MaxNLocator
        except ModuleNotFoundError as error:
            if error.name != "matplotlib":
                raise
            raise ImportError(
                "Install shrinkage[plot] to plot cross-validation results."
            ) from error

        if ax is None:
            _, ax = plt.subplots()
        scores = self.mean_scores
        strengths = self.relative_strengths
        if strengths is None:
            x = np.arange(len(scores), dtype=np.float64)
            ax.set_xscale("linear")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
            ax.set_xlim(-0.5, len(scores) - 0.5)
            ax.set_xlabel("Candidate index (selection order)")
        else:
            x = strengths
            ax.set_xscale("log")
            ax.xaxis.set_inverted(True)
            ax.set_xlabel("Relative penalty strength")
        ax.set_ylabel(
            {
                "mse": "Mean squared error",
                "mae": "Mean absolute error",
                "log_loss": "Log loss",
                "deviance": "Binomial deviance",
            }[self.metric]
        )
        ax.errorbar(
            x,
            scores,
            yerr=self.standard_errors,
            fmt="o" if strengths is None else "o-",
            markersize=4,
            capsize=2,
            label="Mean ± 1 SE",
            zorder=3,
        )

        minimum = float(x[self.minimum_index])
        one_se = float(x[self.one_standard_error_index])
        minimum_label, one_se_label = "Minimum error", "1 SE"
        if self.selection_rule == "minimum_error":
            minimum_label += " (refit)"
        else:
            one_se_label += " (refit)"
        if minimum == one_se:
            ax.axvline(
                minimum,
                color="C1",
                ls="--",
                label=f"{minimum_label} and {one_se_label}",
            )
        else:
            ax.axvline(minimum, color="C1", ls="--", label=minimum_label)
            ax.axvline(one_se, color="C2", ls=":", label=one_se_label)
        ax.legend()
        return ax
