"""Explicit solver configurations with Rust's defaults and work budgets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from . import _shrinkage
from ._common import StoppingCriterion, stopping_spec

__all__ = [
    "HybridCoordinateDescent",
    "HybridStep",
    "ProximalGradient",
    "WorkingSetPolicy",
]


@dataclass(frozen=True)
class HybridStep:
    """Curvature policy for hybrid proximal-gradient transitions.

    Use ``backtracking`` or ``fixed_bound``. A fixed bound uses the design's
    Frobenius bound. Backtracking doubles curvature after rejected trials.
    Logistic outer step halvings have a separate budget on
    :class:`HybridCoordinateDescent`.
    """

    kind: Literal["backtracking", "fixed_bound"]
    initial_curvature: float | None = None
    max_backtracks: int = 100

    @classmethod
    def backtracking(
        cls, *, initial_curvature: float | None = None, max_backtracks: int = 100
    ) -> HybridStep:
        """Use a positive seed or the largest averaged column curvature."""
        return cls("backtracking", initial_curvature, max_backtracks)

    @classmethod
    def fixed_bound(cls) -> HybridStep:
        """Use a computed global curvature bound without a spectral estimate."""
        return cls("fixed_bound")


@dataclass(frozen=True)
class WorkingSetPolicy:
    """Heuristic feature selection, independent of certified zero screening.

    Every policy retains current nonzeros. Excluded zeros may reenter after
    full checks. Convergence checks use the complete original objective.
    """

    kind: Literal["auto", "disabled", "ever_active", "adaptive"]
    initial_size: int = 10
    prune: bool = True

    @classmethod
    def auto(cls) -> WorkingSetPolicy:
        """Use adaptive sets for single fits and ever-active sets for paths."""
        return cls("auto")

    @classmethod
    def disabled(cls) -> WorkingSetPolicy:
        """Update every feature allowed by independently configured screening."""
        return cls("disabled")

    @classmethod
    def ever_active(cls) -> WorkingSetPolicy:
        """Retain features activated at accepted iterates."""
        return cls("ever_active")

    @classmethod
    def adaptive(
        cls, initial_size: int = 10, *, prune: bool = True
    ) -> WorkingSetPolicy:
        """Rank violations, growing the set and optionally pruning it."""
        return cls("adaptive", initial_size, prune)


@dataclass(frozen=True)
class HybridCoordinateDescent:
    """Coordinate descent with periodic proximal-gradient steps and binomial IRLS.

    Start with a PG transition, then alternate ``cluster_sweeps`` block sweeps
    with PG. ``max_iterations`` counts committed PG transitions plus sweeps;
    logistic fits share it across quadratic subproblems. Outer iterations
    count accepted IRLS steps. Inner iterations limit each quadratic model.
    Gaussian fitting ignores the outer and inner budgets.

    ``stopping=None`` uses absolute mapping tolerance ``1e-6``. Select
    ``StoppingCriterion.duality_gap(...)`` to stop on a feasible gap for the
    complete original objective, including in logistic IRLS. Gaussian gap
    stopping uses mapping checks between certificates and verifies the gap at
    the returned coefficients. With a restricted working set, a mapping
    violation at or below 30% of the last wider check's violation can trigger
    a wider check. ``check_every`` controls Gaussian checks and checks within
    weighted inner solves. Logistic fits check the original-loss mapping
    after outer updates.
    Screening and working sets are enabled independently by default.
    The default, ``precompute_gram=None``, uses compact Gram updates on eligible
    tall, dense Gaussian designs. When the full design is ineligible, the
    solver can factor the active columns. For clustered lasso, the default
    allows up to 128 features in the factor for a single fit and 256 for a
    regularization path. Set ``precompute_gram=True`` to bypass these limits or
    ``False`` to use row updates. Sparse fits, logistic fits, and designs with
    no reliable factor use row updates. Full convergence and screening checks
    use the original rows.
    Set ``n_threads`` to override ``SHRINKAGE_NUM_THREADS``. Use ``1`` for
    serial fitting.
    """

    stopping: StoppingCriterion | None = field(default=None, kw_only=True)
    max_iterations: int = field(default=10_000, kw_only=True)
    n_threads: int | None = field(default=None, kw_only=True)
    max_outer_iterations: int = field(default=100, kw_only=True)
    max_inner_iterations: int = field(default=1_000, kw_only=True)
    max_outer_backtracks: int = field(default=100, kw_only=True)
    cluster_sweeps: int = field(default=5, kw_only=True)
    check_every: int = field(default=10, kw_only=True)
    screening: bool = field(default=True, kw_only=True)
    precompute_gram: bool | None = field(default=None, kw_only=True)
    working_set_policy: WorkingSetPolicy = field(
        default_factory=WorkingSetPolicy.auto, kw_only=True
    )
    step_policy: HybridStep = field(
        default_factory=HybridStep.backtracking, kw_only=True
    )

    def _native(self) -> _shrinkage._Solver:
        policy, step = self.working_set_policy, self.step_policy
        return _shrinkage._Solver.hybrid(
            stopping_spec(self.stopping),
            self.max_iterations,
            self.max_outer_iterations,
            self.max_inner_iterations,
            self.max_outer_backtracks,
            self.cluster_sweeps,
            self.check_every,
            self.screening,
            (policy.kind, policy.initial_size, policy.prune),
            (step.kind, step.initial_curvature, step.max_backtracks),
            n_threads=self.n_threads,
            precompute_gram=self.precompute_gram,
        )


@dataclass(frozen=True)
class ProximalGradient:
    """Backtracking PG on the original Gaussian or binomial objective.

    ``max_iterations`` limits accepted proximal updates. ``initial_step`` is
    finite and positive, and ``max_backtracks`` limits step halvings per
    iteration, with zero permitting only the first trial. ``stopping=None``
    uses absolute full-space mapping tolerance ``1e-6``. Select
    ``StoppingCriterion.duality_gap(...)`` to stop on a feasible gap for the
    complete original objective. Screening is enabled by default. Configure
    working sets independently with ``working_set_policy``. Restrictions
    require a penalty and design that support updates on selected features.
    Set ``n_threads`` to override ``SHRINKAGE_NUM_THREADS``. Use ``1`` for
    serial fitting.
    """

    stopping: StoppingCriterion | None = field(default=None, kw_only=True)
    max_iterations: int = field(default=10_000, kw_only=True)
    n_threads: int | None = field(default=None, kw_only=True)
    initial_step: float = field(default=1.0, kw_only=True)
    max_backtracks: int = field(default=100, kw_only=True)
    screening: bool = field(default=True, kw_only=True)
    working_set_policy: WorkingSetPolicy = field(
        default_factory=WorkingSetPolicy.auto, kw_only=True
    )

    def _native(self) -> _shrinkage._Solver:
        policy = self.working_set_policy
        return _shrinkage._Solver.proximal_gradient(
            stopping_spec(self.stopping),
            self.max_iterations,
            self.initial_step,
            self.max_backtracks,
            self.screening,
            (policy.kind, policy.initial_size, policy.prune),
            n_threads=self.n_threads,
        )
