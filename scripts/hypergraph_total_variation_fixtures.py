# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.4", "cvxpy==1.9.3", "clarabel==0.11.1"]
# ///
"""Generate hypergraph TV references with independent epigraph programs."""

import json
from pathlib import Path

import cvxpy as cp
import numpy as np


def main():
    hyperedges = [
        ([0, 1, 2, 3], 0.5),
        ([0, 2, 4], 0.75),
        ([2, 3, 4], 0.25),
        ([1, 4, 0], 0.125),
    ]
    x = np.array(
        [
            [2.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            [0.0, 1.5, 0.0, 0.0, 0.0, 1.0],
            [1.5, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.5, 2.0],
            [0.0, 0.0, 0.0, 1.5, 1.0, 0.0],
        ]
    )
    n, p = x.shape
    x_tilde = (x - x.mean(axis=0)) / x.std(axis=0)
    y = np.array([4.1, 2.3, -1.0, 0.75, -0.5, 1.2, 2.4, -1.4, 1.1])
    labels = np.array([0.85, 0.70, 0.25, 0.55, 0.40, 0.65, 0.70, 0.30, 0.55])
    input_values = np.array([3.2, 2.3, -1.0, 0.75, -0.5, -2.0])
    step = 0.7
    fixed = [1, 4]
    results = []
    for kind in ("prox", "fixed_zero", "gaussian", "binomial"):
        l1, fusion = (0.025, 0.065) if kind == "binomial" else (0.15, 0.45)
        beta = cp.Variable(p)
        lower = cp.Variable(len(hyperedges))
        upper = cp.Variable(len(hyperedges))
        constraints = [
            constraint
            for k, (members, _) in enumerate(hyperedges)
            for constraint in (lower[k] <= beta[members], beta[members] <= upper[k])
        ]
        if kind == "fixed_zero":
            constraints.append(beta[fixed] == 0)
        predictor = None
        if kind in ("prox", "fixed_zero"):
            loss = cp.sum_squares(beta - input_values) / (2 * step)
        else:
            intercept = cp.Variable()
            predictor = x_tilde @ beta + intercept
            if kind == "gaussian":
                loss = cp.sum_squares(predictor - y) / (2 * n)
            else:
                loss = (
                    cp.sum(cp.logistic(predictor) - cp.multiply(labels, predictor)) / n
                )
        weights = np.array([weight for _, weight in hyperedges])
        regularization = l1 * cp.norm1(beta) + fusion * weights @ (upper - lower)
        problem = cp.Problem(cp.Minimize(loss + regularization), constraints)
        problem.solve(
            solver="CLARABEL", tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11
        )
        if problem.status != cp.OPTIMAL:
            raise RuntimeError(f"{kind}: {problem.status}")
        case = {
            "kind": kind,
            "beta": beta.value.tolist(),
            "objective": problem.value,
            "l1": l1,
            "fusion": fusion,
        }
        if predictor is not None:
            case["predictions"] = predictor.value.tolist()
        results.append(case)

    target = (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "hypergraph_total_variation_reference.json"
    )
    target.write_text(
        json.dumps(
            {
                "hyperedges": hyperedges,
                "x": x.tolist(),
                "y": y.tolist(),
                "labels": labels.tolist(),
                "input": input_values.tolist(),
                "step": step,
                "fixed": fixed,
                "cases": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
