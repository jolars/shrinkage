"""Time complete single-threaded proximal fits including the NumPy snapshot."""

from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from shrinkage import (
    Gaussian,
    Problem,
    ProximalGradient,
    Slope,
    StoppingCriterion,
    WorkingSetPolicy,
    _shrinkage,
)


def main() -> None:
    extension = Path(_shrinkage.__file__).resolve()
    print(extension, sha256(extension.read_bytes()).hexdigest())
    stopping = StoppingCriterion.proximal_gradient_mapping(1e-7)
    solvers = {
        "default": ProximalGradient(n_threads=1, stopping=stopping),
        "full": ProximalGradient(
            n_threads=1,
            stopping=stopping,
            screening=False,
            working_set_policy=WorkingSetPolicy.disabled(),
        ),
    }
    print("rows,features,penalty,products,input_order,iterations,median_ms")
    for n, p in ((1024, 64), (4096, 128), (512, 1024)):
        x = np.random.default_rng(42).standard_normal((n, p))
        y = x[:, :8].sum(axis=1)
        for strength in (0.1, 0.01):
            # Equal SLOPE weights give an L1 penalty with a simple KKT check.
            penalty = Slope([strength] * p)
            problems = {
                order: Problem(
                    matrix,
                    Gaussian(y, fit_intercept=False),
                    penalty,
                    normalization="none",
                )
                for order, matrix in (("C", x), ("F", np.asfortranarray(x)))
            }
            for mode, solver in solvers.items():
                samples: dict[str, list[float]] = {"C": [], "F": []}
                for problem in problems.values():
                    fit = problem.fit_with(solver)
                    assert fit.termination == "converged"
                    beta = fit.coefficients
                    residual = y - x @ beta
                    objective = (
                        residual @ residual / (2 * n) + strength * abs(beta).sum()
                    )
                    gradient = x.T @ residual / n
                    violation = np.where(
                        beta == 0,
                        np.maximum(abs(gradient) - strength, 0),
                        abs(gradient - strength * np.sign(beta)),
                    )
                    assert abs(objective - fit.objective) < 1e-8
                    assert violation.max() < 2e-7
                for repeat in range(9):
                    for order in "CF" if repeat % 2 else "FC":
                        start = perf_counter()
                        fit = problems[order].fit_with(solver)
                        samples[order].append((perf_counter() - start) * 1000)
                        assert fit.termination == "converged"
                        if repeat == 8:
                            print(
                                f"{n},{p},{strength},{mode},{order},{fit.iterations},"
                                f"{median(samples[order]):.6f}"
                            )


if __name__ == "__main__":
    main()
