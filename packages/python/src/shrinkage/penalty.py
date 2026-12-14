"""Complete penalties on optimization-scale coefficients."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from operator import index
from typing import SupportsIndex

import numpy as np
import numpy.typing as npt

__all__ = [
    "ChainFusedLasso",
    "ClusteredLasso",
    "GraphFusedLasso",
    "GroupLinf",
    "HypergraphTotalVariation",
    "Slope",
]

PenaltySpec = tuple[str, float, float, tuple[float, ...] | None]
StructuredPenaltySpec = tuple[
    str, float, float, tuple[tuple[tuple[int, ...], ...], tuple[float, ...] | None]
]
FitPenaltySpec = PenaltySpec | StructuredPenaltySpec


def _weights(weights: npt.ArrayLike) -> tuple[float, ...]:
    values = np.asarray(weights)
    if values.ndim != 1:
        raise ValueError("weights must be one-dimensional")
    if values.dtype.kind not in "fiu":
        raise TypeError("weights must contain real numbers")
    return tuple(float(value) for value in values)


def _feature_index(value: SupportsIndex) -> int:
    feature = index(value)
    if feature < 0:
        raise ValueError("feature indices must be nonnegative")
    return feature


def _member_sets(
    sets: Iterable[Iterable[SupportsIndex]],
) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(_feature_index(j) for j in members) for members in sets)


@dataclass(frozen=True)
class ClusteredLasso:
    """L1 plus uniform all-pairs fusion of signed coefficient values.

    The penalty is ``l1 * sum(abs(beta)) + fusion * sum(i<j,
    abs(beta[i] - beta[j]))``. Strengths must be finite and nonnegative.
    Each unordered pair contributes once. The intercept is excluded.
    """

    l1: float
    fusion: float

    def _spec(self) -> PenaltySpec:
        return ("clustered_lasso", self.l1, self.fusion, None)


@dataclass(frozen=True, init=False)
class ChainFusedLasso:
    """L1 plus weighted fusion of adjacent coefficients in feature order.

    The penalty is ``l1 * sum(abs(beta)) + fusion * sum(weights *
    abs(diff(beta)))``. Strengths and weights must be finite and nonnegative.
    ``weights=None`` uses unit weights; explicit weights must have length
    ``max(n_features - 1, 0)``. Zero weights cut the chain. Weight sequences
    are copied into an immutable tuple. The intercept is excluded.
    """

    l1: float
    fusion: float
    weights: tuple[float, ...] | None

    def __init__(
        self, l1: float, fusion: float, *, weights: npt.ArrayLike | None = None
    ) -> None:
        object.__setattr__(self, "l1", l1)
        object.__setattr__(self, "fusion", fusion)
        object.__setattr__(
            self, "weights", None if weights is None else _weights(weights)
        )

    def _spec(self) -> PenaltySpec:
        return ("chain_fused_lasso", self.l1, self.fusion, self.weights)


@dataclass(frozen=True, init=False)
class GraphFusedLasso:
    """L1 plus weighted absolute coefficient differences on an undirected graph.

    Each ``(i, j)`` edge contributes ``fusion * weight * abs(beta[i] - beta[j])``.
    Endpoints are distinct zero-based feature indices. Repeated edges add.
    Supply one weight per edge, or omit ``weights`` for unit weights. ``l1``
    multiplies the sum of absolute coefficients. The intercept is excluded.
    Strengths and weights must be finite and nonnegative. Edges and weights
    are copied into immutable tuples. Use with ``Gaussian`` and ``fit_with``.
    """

    l1: float
    fusion: float
    edges: tuple[tuple[int, int], ...]
    weights: tuple[float, ...] | None

    def __init__(
        self,
        l1: float,
        fusion: float,
        *,
        edges: Iterable[Iterable[SupportsIndex]],
        weights: npt.ArrayLike | None = None,
    ) -> None:
        object.__setattr__(self, "l1", l1)
        object.__setattr__(self, "fusion", fusion)
        object.__setattr__(
            self,
            "edges",
            tuple((_feature_index(i), _feature_index(j)) for i, j in edges),
        )
        object.__setattr__(
            self, "weights", None if weights is None else _weights(weights)
        )

    def _spec(self) -> StructuredPenaltySpec:
        return ("graph_fused_lasso", self.l1, self.fusion, (self.edges, self.weights))


@dataclass(frozen=True, init=False)
class HypergraphTotalVariation:
    """L1 plus a weighted sum of coefficient ranges over hyperedges.

    Each hyperedge contributes ``fusion * weight`` times the difference between
    the largest and smallest coefficients among its members. Hyperedges are
    nonempty collections of zero-based feature indices. Repeated hyperedges
    add, and a singleton contributes zero. Supply one weight per hyperedge,
    or omit ``weights`` for unit weights. ``l1`` multiplies the sum of absolute
    coefficients. The intercept is excluded. Strengths and weights must be
    finite and nonnegative. Memberships and weights are copied into immutable
    tuples. Use with ``Gaussian`` and ``fit_with``.
    """

    l1: float
    fusion: float
    hyperedges: tuple[tuple[int, ...], ...]
    weights: tuple[float, ...] | None

    def __init__(
        self,
        l1: float,
        fusion: float,
        *,
        hyperedges: Iterable[Iterable[SupportsIndex]],
        weights: npt.ArrayLike | None = None,
    ) -> None:
        object.__setattr__(self, "l1", l1)
        object.__setattr__(self, "fusion", fusion)
        object.__setattr__(self, "hyperedges", _member_sets(hyperedges))
        object.__setattr__(
            self, "weights", None if weights is None else _weights(weights)
        )

    def _spec(self) -> StructuredPenaltySpec:
        return (
            "hypergraph_total_variation",
            self.l1,
            self.fusion,
            (self.hyperedges, self.weights),
        )


@dataclass(frozen=True, init=False)
class GroupLinf:
    """Weighted sum of maximum coefficient magnitudes over overlapping groups.

    Each group contributes ``strength * weight`` times the largest absolute
    coefficient among its members. Groups are nonempty collections of
    zero-based feature indices. Repeated groups add, and coefficients outside
    positive-weight groups are unpenalized. Supply one weight per group, or
    omit ``weights`` for unit weights. The intercept is excluded. The strength
    and weights must be finite and nonnegative. Memberships and weights are
    copied into immutable tuples. Use with ``Gaussian`` and ``fit_with``.
    """

    strength: float
    groups: tuple[tuple[int, ...], ...]
    weights: tuple[float, ...] | None

    def __init__(
        self,
        strength: float,
        *,
        groups: Iterable[Iterable[SupportsIndex]],
        weights: npt.ArrayLike | None = None,
    ) -> None:
        object.__setattr__(self, "strength", strength)
        object.__setattr__(self, "groups", _member_sets(groups))
        object.__setattr__(
            self, "weights", None if weights is None else _weights(weights)
        )

    def _spec(self) -> StructuredPenaltySpec:
        return ("group_linf", self.strength, 0.0, (self.groups, self.weights))


@dataclass(frozen=True, init=False)
class Slope:
    """Sorted L1 penalty with complete rank weights, including strength.

    Supply one finite, nonnegative, nonincreasing weight per feature. Weights
    multiply coefficients sorted by decreasing magnitude. Equal weights give
    L1, and zero weights give no penalty. The supplied sequence is copied into
    an immutable tuple. The intercept is excluded.
    """

    weights: tuple[float, ...]

    def __init__(self, weights: npt.ArrayLike) -> None:
        object.__setattr__(self, "weights", _weights(weights))

    def _spec(self) -> PenaltySpec:
        return ("slope", 0.0, 0.0, self.weights)


ModelPenalty = (
    ClusteredLasso
    | ChainFusedLasso
    | Slope
    | GraphFusedLasso
    | GroupLinf
    | HypergraphTotalVariation
)

PathPenalty = ModelPenalty
