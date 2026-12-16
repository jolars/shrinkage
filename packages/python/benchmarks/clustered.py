"""Measure cold clustered lasso fits at increasing iteration limits."""

from __future__ import annotations

import argparse
import io
import json
import platform
import warnings
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns
from urllib.request import urlopen

import cvxpy as cp
import numpy as np
from pylops import Identity, MatrixMult
from pylops.optimization.sparsity import splitbregman
from scipy import sparse
from scipy.special import expit, xlogy
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits
from threadpoolctl import threadpool_limits

from shrinkage import (
    Binomial,
    ClusteredLasso,
    Gaussian,
    HybridCoordinateDescent,
    Problem,
    StoppingCriterion,
    _shrinkage,
)

OUTPUT = (
    Path(__file__).resolve().parents[1] / "docs/figures/clustered-lasso-curves.json"
)
MPG_URL = (
    "https://raw.githubusercontent.com/mwaskom/seaborn-data/"
    "2fae127e7dfdb4080e82396c47194c3acb22c86f/mpg.csv"
)
TARGET = 1e-6
REPETITIONS = 5
DATASETS = {
    "diabetes": ("Diabetes", False),
    "auto-mpg": ("Auto MPG", False),
    "breast-cancer": ("Breast Cancer Wisconsin", True),
    "digits-parity": ("Digits parity", True),
}
VERSIONS = {
    "shrinkage": "shrinkage",
    "PyLops": "pylops",
    "OSQP": "osqp",
    "Clarabel": "clarabel",
}


def arrays(dataset):
    if dataset == "auto-mpg":
        with urlopen(MPG_URL, timeout=30) as response:
            mpg = np.genfromtxt(
                io.BytesIO(response.read()),
                delimiter=",",
                skip_header=1,
                usecols=range(7),
            )
        y, x = np.hsplit(mpg[np.isfinite(mpg).all(axis=1)], [1])
        y = y.ravel()
    elif dataset == "diabetes":
        x, y = load_diabetes(return_X_y=True, scaled=False)
    elif dataset == "breast-cancer":
        x, y = load_breast_cancer(return_X_y=True)
    else:
        x, digits = load_digits(return_X_y=True)
        y = digits % 2

    centered = x - x.mean(axis=0)
    scales = x.std(axis=0)
    keep = scales > 0
    return np.asfortranarray(centered[:, keep] / scales[keep]), y.astype(float)


def gauge(values, l1, fusion):
    """Gauge of the penalty's dual ball from its signed subset inequalities."""
    ordered = np.sort(values)
    sizes = np.arange(1, ordered.size + 1)
    capacity = sizes * (l1 + fusion * (ordered.size - sizes))
    return max(
        np.max(np.cumsum(ordered[::-1]) / capacity),
        np.max(-np.cumsum(ordered) / capacity),
    )


class Benchmark:
    def __init__(self, dataset):
        self.title, self.logistic = DATASETS[dataset]
        self.x, self.y = arrays(dataset)
        self.n, self.p = self.x.shape
        self.mean = self.y.mean()
        if not self.logistic:
            self.y -= self.mean
        self.null_loss = (
            -(xlogy(self.mean, self.mean) + xlogy(1 - self.mean, 1 - self.mean))
            if self.logistic
            else np.mean(self.y**2) / 2
        )
        residual = self.y - self.mean if self.logistic else self.y
        self.l1 = 0.1 * gauge(self.x.T @ residual / self.n, 1, 1 / (self.p - 1))
        self.fusion = self.l1 / (self.p - 1)
        self.methods = (
            {"shrinkage": self.shrinkage, "Clarabel": self.cvxpy}
            if self.logistic
            else {
                "shrinkage": self.shrinkage,
                "PyLops": self.pylops,
                "OSQP": self.cvxpy,
            }
        )

    def incidence(self):
        left, right = np.triu_indices(self.p, 1)
        return sparse.csr_matrix(
            (
                np.tile([1.0, -1.0], left.size),
                (
                    np.repeat(np.arange(left.size), 2),
                    np.column_stack((left, right)).ravel(),
                ),
            ),
            shape=(left.size, self.p),
        )

    def relative_gap(self, beta, intercept):
        if not np.isfinite(beta).all() or not np.isfinite(intercept):
            raise ValueError("The solver returned nonfinite coefficients.")
        prediction = self.x @ beta + intercept
        if self.logistic:
            signs = 2 * self.y - 1
            margins = signs * prediction
            loss = np.logaddexp(0, -margins).mean()
            residual = signs * expit(-margins)
            pos = self.y == 1
            pos_mass, neg_mass = residual[pos].sum(), -residual[~pos].sum()
            # Balance the two signs to satisfy the free-intercept equality.
            if pos_mass > neg_mass:
                residual[pos] *= neg_mass / pos_mass
            elif neg_mass > pos_mass:
                residual[~pos] *= pos_mass / neg_mass
        else:
            residual = self.y - prediction
            loss = np.mean(residual**2) / 2

        residual /= max(1.0, gauge(self.x.T @ residual / self.n, self.l1, self.fusion))
        if self.logistic:
            probability = np.clip(self.y - residual, 0, 1)
            dual = -np.mean(
                xlogy(probability, probability)
                + xlogy(1 - probability, 1 - probability)
            )
        else:
            dual = np.mean(self.y * residual - residual**2 / 2)

        ranks = 2 * np.arange(self.p) - self.p + 1
        penalty = self.l1 * np.abs(beta).sum() + self.fusion * (ranks @ np.sort(beta))
        relative = (loss + penalty - dual) / self.null_loss
        if not np.isfinite(relative):
            raise ValueError("The computed relative duality gap is nonfinite.")
        if relative < -1e-12:
            raise ValueError("The computed dual bound exceeds the primal objective.")
        return max(0.0, float(relative))

    def shrinkage(self, limit):
        datafit = (
            Binomial(self.y) if self.logistic else Gaussian(self.y, fit_intercept=False)
        )
        solver = HybridCoordinateDescent(
            stopping=StoppingCriterion.duality_gap(1e-9),
            max_iterations=limit,
            max_outer_iterations=limit,
            n_threads=1,
        )
        fit = Problem(
            self.x, datafit, ClusteredLasso(self.l1, self.fusion), normalization="none"
        ).fit_with(solver)
        return fit.coefficients, fit.intercept

    def pylops(self, limit):
        beta, _, _ = splitbregman(
            MatrixMult(self.x),
            self.y,
            [Identity(self.p, dtype="float64"), MatrixMult(self.incidence())],
            mu=1 / self.n,
            epsRL1s=np.sqrt([self.l1, self.fusion]),
            lambdaRL1s=[self.l1, self.fusion],
            niter_outer=limit,
            niter_inner=1,
            tol=1e-12,
            atol=1e-10,
            btol=1e-10,
        )
        return beta, 0.0

    def cvxpy(self, limit):
        beta = cp.Variable(self.p)
        prediction = self.x @ beta
        intercept = cp.Variable() if self.logistic else None
        if self.logistic:
            margins = cp.multiply(2 * self.y - 1, prediction + intercept)
            loss = cp.sum(cp.logistic(-margins)) / self.n
            options = {
                "solver": "CLARABEL",
                "max_iter": limit,
                "tol_gap_abs": 1e-10,
                "tol_gap_rel": 1e-10,
                "tol_feas": 1e-10,
                "max_threads": 1,
            }
        else:
            loss = cp.sum_squares(prediction - self.y) / (2 * self.n)
            options = {
                "solver": "OSQP",
                "max_iter": limit,
                "eps_abs": 1e-10,
                "eps_rel": 1e-10,
            }
        penalty = self.l1 * cp.norm1(beta) + self.fusion * cp.norm1(
            self.incidence() @ beta
        )
        problem = cp.Problem(cp.Minimize(loss + penalty))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Solution may be inaccurate.")
            problem.solve(warm_start=False, **options)
        if beta.value is None:
            raise RuntimeError(
                f"CVXPY returned {problem.status} at iteration limit {limit}."
            )
        return beta.value, float(intercept.value) if intercept is not None else 0.0

    def measure(self):
        series = {method: [] for method in self.methods}
        active = list(self.methods)
        rng = np.random.default_rng(42)
        for exponent in range(15):
            limit = 2**exponent
            measures = {method: [] for method in active}
            for _ in range(REPETITIONS):
                for method in rng.permutation(active):
                    started = perf_counter_ns()
                    beta, intercept = self.methods[method](limit)
                    elapsed = (perf_counter_ns() - started) / 1e6
                    measures[method].append(
                        (elapsed, self.relative_gap(beta, intercept))
                    )
            for method, observations in measures.items():
                times, gaps = zip(*observations, strict=True)
                lower, _, upper = quantiles(times, n=4, method="inclusive")
                series[method].append(
                    {
                        "iteration_limit": limit,
                        "time_ms": median(times),
                        "time_lower_ms": lower,
                        "time_upper_ms": upper,
                        "relative_gap": median(gaps),
                    }
                )
                if max(gaps) <= TARGET:
                    active.remove(method)
            if not active:
                return series
        raise RuntimeError(
            f"{self.title} missed the gap target with {', '.join(active)}."
        )

    def curves(self):
        for fit in self.methods.values():
            fit(32)
        curves = self.measure()
        return {
            "title": self.title,
            "target": TARGET,
            "loss": "logistic" if self.logistic else "gaussian",
            "shape": [self.n, self.p],
            "input_sha256": sha256(self.x.tobytes() + self.y.tobytes()).hexdigest(),
            "l1": self.l1,
            "fusion": self.fusion,
            "series": [
                {
                    "method": method,
                    "version": version(VERSIONS[method]),
                    "repetitions": REPETITIONS,
                    "censored": 0,
                    "points": points,
                }
                for method, points in curves.items()
            ],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    native = Path(_shrinkage.__file__).resolve()
    native_hash = sha256(native.read_bytes()).hexdigest()
    print(f"Shrinkage extension {native} ({native_hash})", flush=True)
    datasets = {}
    with threadpool_limits(limits=1):
        for dataset in DATASETS:
            benchmark = Benchmark(dataset)
            print(
                f"{benchmark.title}: {benchmark.n} rows, {benchmark.p} columns",
                flush=True,
            )
            datasets[dataset] = benchmark.curves()
    args.output.write_text(
        json.dumps(
            {
                "datasets": datasets,
                "native_sha256": native_hash,
                "python": platform.python_version(),
                "packages": {
                    name: version(name)
                    for name in ("numpy", "scipy", "scikit-learn", "cvxpy")
                },
            },
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
