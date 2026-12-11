# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.4", "cvxpy==1.9.3", "clarabel==0.11.1"]
# ///
"""Generate weighted graph references using explicit epigraph constraints."""

import json
from pathlib import Path

import cvxpy as cp
import numpy as np


def main():
    edges = [(0, 1, 0.4), (1, 2, 0.75), (2, 0, 0.2), (2, 3, 0.3)]
    y = np.array([3.2, 2.3, -1.0, 0.75, -0.5])
    x = np.array(
        [
            [2.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0, 0.0],
        ]
    )
    labels = np.array([0.85, 0.7, 0.25, 0.55, 0.4])
    results = []
    for kind in ("prox", "fixed_zero", "gaussian", "binomial"):
        l1, fusion = (0.04, 0.07) if kind == "binomial" else (0.15, 0.5)
        beta = cp.Variable(5)
        magnitude = cp.Variable(5)
        distance = cp.Variable(len(edges))
        differences = cp.hstack([beta[i] - beta[j] for i, j, _ in edges])
        constraints = [
            magnitude >= beta,
            magnitude >= -beta,
            distance >= differences,
            distance >= -differences,
        ]
        if kind == "fixed_zero":
            constraints.append(beta[1] == 0)
        if kind in ("prox", "fixed_zero"):
            loss = cp.sum_squares(beta - y) / 1.4
        elif kind == "gaussian":
            loss = cp.sum_squares(x @ beta - y) / 10
        else:
            logits = x @ beta
            loss = cp.sum(cp.logistic(logits) - cp.multiply(labels, logits)) / 5
        weights = np.array([w for _, _, w in edges])
        problem = cp.Problem(
            cp.Minimize(loss + l1 * cp.sum(magnitude) + fusion * weights @ distance),
            constraints,
        )
        problem.solve(
            solver="CLARABEL", tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11
        )
        if problem.status != cp.OPTIMAL:
            raise RuntimeError(f"{kind}: {problem.status}")
        results.append(
            {
                "kind": kind,
                "beta": beta.value.tolist(),
                "objective": problem.value,
                "l1": l1,
                "fusion": fusion,
            }
        )
    target = (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "graph_fused_lasso_reference.json"
    )
    target.write_text(
        json.dumps(
            {
                "edges": edges,
                "x": x.tolist(),
                "y": y.tolist(),
                "labels": labels.tolist(),
                "cases": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
