# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.4", "cvxpy==1.9.3", "clarabel==0.11.1"]
# ///
"""Generate independent group infinity references with epigraph constraints."""

import json
from pathlib import Path

import cvxpy as cp
import numpy as np


def main():
    groups = [
        ([0, 1, 2], 0.5),
        ([0, 2, 4], 0.75),
        ([2, 3, 4], 0.25),
        ([4], 0.125),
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
    design = (x - x.mean(axis=0)) / x.std(axis=0)
    y = np.array([4.1, 2.3, -1.0, 0.75, -0.5, 1.2, 2.4, -1.4, 1.1])
    labels = np.array([0.85, 0.70, 0.25, 0.55, 0.40, 0.65, 0.70, 0.30, 0.55])
    input_values = np.array([3.2, -3.04, -1.0, 0.75, -0.5, -2.0])
    step = 0.7
    fixed = [1, 4]
    weights = np.array([weight for _, weight in groups])
    cases = {}
    for kind in ("prox", "fixed_zero", "gaussian", "binomial"):
        strength = 0.065 if kind == "binomial" else 0.45
        beta = cp.Variable(p)
        maxima = cp.Variable(len(groups))
        constraints = [
            bound
            for k, (members, _) in enumerate(groups)
            for bound in (beta[members] <= maxima[k], -beta[members] <= maxima[k])
        ]
        if kind == "fixed_zero":
            constraints.append(beta[fixed] == 0)
        predictor = None
        if kind in ("prox", "fixed_zero"):
            loss = cp.sum_squares(beta - input_values) / (2 * step)
        else:
            predictor = design @ beta + cp.Variable()
            if kind == "gaussian":
                loss = cp.sum_squares(predictor - y) / (2 * n)
            else:
                loss = (
                    cp.sum(cp.logistic(predictor) - cp.multiply(labels, predictor)) / n
                )
        problem = cp.Problem(
            cp.Minimize(loss + strength * weights @ maxima), constraints
        )
        problem.solve(
            solver="CLARABEL", tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11
        )
        if problem.status != cp.OPTIMAL:
            raise RuntimeError(f"{kind}: {problem.status}")
        case = {
            "beta": beta.value.tolist(),
            "objective": problem.value,
            "strength": strength,
        }
        if predictor is not None:
            case["predictions"] = predictor.value.tolist()
        cases[kind] = case

    target = Path(__file__).resolve().parents[1] / "tests" / "group_linf_reference.json"
    target.write_text(
        json.dumps(
            {
                "groups": groups,
                "x": x.tolist(),
                "y": y.tolist(),
                "labels": labels.tolist(),
                "input": input_values.tolist(),
                "step": step,
                "fixed": fixed,
                "cases": cases,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
