"""Qualify Shrinkage on a materialized clustlasso-cd benchmark path."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from clustered_lasso_path import L1_RATIO, PUBLIC, materialize_public, penalty_weights
from clustlasso_cd.benchmarking.convergence import digest, read_data
from clustlasso_cd.benchmarking.resources import runtime_resources
from clustlasso_cd.duality import duality_gap

from shrinkage import (
    Binomial,
    ClusteredLasso,
    Gaussian,
    HybridCoordinateDescent,
    Problem,
    ProximalGradient,
    StoppingCriterion,
    WorkingSetPolicy,
    _shrinkage,
)

SOLVERS = {"hybrid": HybridCoordinateDescent, "proximal_gradient": ProximalGradient}
TARGETS = (1e-4, 1e-5, 1e-6)


def fit_path(x, y, grid, method, target, max_iterations):
    family = Binomial if grid["loss"] == "logistic" else Gaussian
    strengths = grid["strengths"]
    started = perf_counter()
    penalties = tuple(
        ClusteredLasso(*penalty_weights(strength, x.shape[1])) for strength in strengths
    )
    solver = SOLVERS[method](
        stopping=StoppingCriterion.duality_gap(target),
        max_iterations=max_iterations,
        screening=True,
        working_set_policy=WorkingSetPolicy.ever_active(),
    )
    problem = Problem(x, family(y), penalties[0], normalization="none")
    path = problem.fit_path_with(solver, penalties)
    elapsed = perf_counter() - started

    if path.termination != "completed" or path.penalties != penalties:
        raise RuntimeError("The fitted path does not match the shared penalty grid.")

    null_loss = grid["null_deviance"] / 2
    results = []
    for strength, penalty, fit in zip(strengths, penalties, path.fits, strict=True):
        screening = fit.screening_diagnostics
        working_set = fit.working_set_diagnostics
        if not screening.supported or working_set.policy.kind != "ever_active":
            raise RuntimeError("The fit used unexpected feature restrictions.")
        gap = duality_gap(
            x,
            y,
            fit.coefficients,
            penalty.l1,
            penalty.fusion,
            fit_intercept=True,
            intercept=fit.intercept,
            loss=grid["loss"],
        )
        results.append(
            dict(
                strength=strength,
                penalty=asdict(penalty),
                termination=fit.termination,
                iterations=fit.iterations,
                stopping_value=fit.stopping_value,
                stopping_threshold=fit.stopping_threshold,
                benchmark_relative_gap=gap.relative_duality_gap,
                null_relative_gap=gap.duality_gap / null_loss,
                screening=asdict(screening),
                working_set=asdict(working_set),
            )
        )
    return elapsed, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset_dir", type=Path, help="directory with prepared data.json"
    )
    parser.add_argument(
        "--materialize", choices=PUBLIC, help="prepare this dataset in a new directory"
    )
    parser.add_argument("--solver", choices=SOLVERS, action="append")
    parser.add_argument("--max-iterations", type=int, default=10_000)
    args = parser.parse_args()
    if args.materialize:
        args.dataset_dir.mkdir(parents=True)
        context = SimpleNamespace(
            parameters={"scenario": args.materialize}, output_dir=args.dataset_dir
        )
        dataset = materialize_public(context)
        (args.dataset_dir / "data.json").write_text(json.dumps(dataset.data))
    metadata, x, y = read_data(args.dataset_dir)
    digests = [
        digest(args.dataset_dir / metadata[key]) for key in ("design", "response")
    ]
    if sha256("".join(digests).encode()).hexdigest() != metadata["input_sha256"]:
        raise ValueError("Prepared input checksum mismatch.")
    grid = metadata["path"]
    if (
        grid["loss"] not in {"squared", "logistic"}
        or grid["l1_ratio"] != L1_RATIO
        or not grid["strengths"]
        or not np.isfinite(grid["null_deviance"])
        or grid["null_deviance"] <= 0
    ):
        raise ValueError("Expected a materialized clustered lasso benchmark grid.")
    provenance = dict(
        dataset=metadata["scenario"],
        shape=metadata["shape"],
        input_sha256=metadata["input_sha256"],
        requested_path=grid,
        shrinkage_version=version("shrinkage"),
        native_sha256=digest(_shrinkage.__file__),
        max_iterations=args.max_iterations,
        **runtime_resources(),
    )
    certified = True
    for method, target in product(args.solver or SOLVERS, TARGETS):
        record = provenance | dict(solver=method, target=target)
        try:
            elapsed, points = fit_path(x, y, grid, method, target, args.max_iterations)
            reached = all(point["benchmark_relative_gap"] <= target for point in points)
            record.update(seconds=elapsed, points=points, reached=reached)
        except (ValueError, FloatingPointError, RuntimeError) as error:
            reached = False
            record.update(reached=False, error=str(error))
        print(json.dumps(record, allow_nan=False), flush=True)
        certified &= reached
    return 0 if certified else 1


if __name__ == "__main__":
    raise SystemExit(main())
