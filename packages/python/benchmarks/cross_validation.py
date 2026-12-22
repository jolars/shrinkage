"""Time native lasso cross-validation after checking every training fit."""

from __future__ import annotations

import argparse
import json
import os
import platform
import warnings
from dataclasses import dataclass
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

import numpy as np
from celer import LassoCV as CelerCV
from joblib import effective_n_jobs, parallel_config
from lasso import evaluate_solution, prepare_regression_data
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_info, threadpool_limits

from shrinkage import CrossValidation, Lasso, StoppingCriterion, _shrinkage

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "packages/python/docs"
TARGET = 1e-6
SEED = 71
WORKERS = (1, 8)
REPETITIONS = 7
TOLERANCE_REFINEMENTS = 6
DATASETS = {
    "BRCA1": ("datamonger:brca1@1", 0.1),
    "AqSolDB": ("harvard-dataverse:aqsoldb@1", 0.01),
    "Rhee2006": ("datamonger:rhee2006@1", 0.01),
}
METHODS = ("Shrinkage", "scikit-learn", "Celer")
ITERATIONS = {"Shrinkage": 50_000, "scikit-learn": 50_000, "Celer": 1_000}
TABLE_START = "<!-- benchmark-results:start -->"
TABLE_END = "<!-- benchmark-results:end -->"


@dataclass(frozen=True)
class Result:
    scores: np.ndarray
    selected: int
    coefficients: np.ndarray


class Benchmark:
    def __init__(self, x, y, alphas):
        self.x, self.y, self.alphas = x, y, alphas
        self.splits = list(KFold(10, shuffle=True, random_state=SEED).split(x))
        self.fold_ids = np.empty(len(y), dtype=int)
        for fold, (_, test) in enumerate(self.splits):
            self.fold_ids[test] = fold

    def fit(self, method, workers, tol, *, audit=False):
        x, y, alphas = self.x, self.y, self.alphas
        if method == "Shrinkage":
            model = Lasso(
                alphas[0],
                fit_intercept=False,
                normalization="none",
                stopping=StoppingCriterion.duality_gap(relative=tol),
                max_iterations=ITERATIONS[method],
                n_threads=workers,
            )
            return model.cross_validate_path(
                x, y, alphas, cv=CrossValidation(fold_ids=self.fold_ids)
            ), None

        factory = LassoCV if method == "scikit-learn" else CelerCV
        model = factory(
            alphas=alphas,
            cv=self.splits,
            fit_intercept=False,
            n_jobs=workers,
            tol=tol,
            max_iter=ITERATIONS[method],
            precompute="auto" if method == "scikit-learn" else False,
        )
        captured = None
        if audit:
            # Match training responses after fitting because joblib can
            # complete folds in any order.
            captured = []
            path = model.path

            def capture(train_x, train_y, **kwargs):
                grid, coefficients, gaps = path(train_x, train_y, **kwargs)
                captured.append((train_y.copy(), grid.copy(), coefficients.T.copy()))
                return grid, coefficients, gaps

            model.path = capture
        return model.fit(x, y), captured

    def result(self, method, fitted):
        if method == "Shrinkage":
            np.testing.assert_array_equal(fitted.fold_ids, self.fold_ids)
            np.testing.assert_array_equal(fitted.refit_path.lambdas, self.alphas)
            for path in fitted.fold_paths:
                np.testing.assert_array_equal(path.lambdas, self.alphas)
            return Result(
                fitted.fold_scores, fitted.selected_index, fitted.fit.coefficients
            )
        np.testing.assert_array_equal(fitted.alphas_, self.alphas)
        (selected,) = np.flatnonzero(self.alphas == fitted.alpha_)
        return Result(fitted.mse_path_.T, int(selected), fitted.coef_)

    def audit(self, method, workers, tol):
        fitted, captured = self.fit(method, workers, tol, audit=True)
        result = self.result(method, fitted)
        if captured is None:
            fold_coefficients = [path.coefficients for path in fitted.fold_paths]
            refit_coefficients = fitted.refit_path.coefficients
            refit_alphas = self.alphas
        else:
            fold_coefficients = []
            for train, _ in self.splits:
                # The benchmark datasets have distinct training responses for
                # every split. Reject ambiguous matches instead of mislabeling.
                (match,) = [
                    fit for fit in captured if np.array_equal(fit[0], self.y[train])
                ]
                np.testing.assert_array_equal(match[1], self.alphas)
                fold_coefficients.append(match[2])
            assert len(captured) == len(self.splits)
            refit_coefficients = result.coefficients[None, :]
            refit_alphas = self.alphas[[result.selected]]

        scores, gaps = [], []
        for (train, test), coefficients in zip(
            self.splits, fold_coefficients, strict=True
        ):
            residuals = self.y[test, None] - self.x[test] @ coefficients.T
            scores.append(np.mean(residuals**2, axis=0))
            gaps.extend(
                path_gaps(
                    np.asfortranarray(self.x[train]),
                    self.y[train],
                    self.alphas,
                    coefficients,
                )
            )
        np.testing.assert_allclose(result.scores, scores, rtol=1e-8, atol=1e-12)
        assert result.selected == int(np.argmin(result.scores.mean(axis=0)))
        refit_gaps = path_gaps(self.x, self.y, refit_alphas, refit_coefficients)
        return result, max(gaps), max(refit_gaps)

    def verify_match(self, actual, audited):
        np.testing.assert_allclose(actual.scores, audited.scores, rtol=1e-8, atol=1e-12)
        assert actual.selected == audited.selected
        np.testing.assert_allclose(
            self.x @ actual.coefficients,
            self.x @ audited.coefficients,
            rtol=1e-8,
            atol=1e-12,
        )

    def calibrate(self, method, workers):
        tol = TARGET if method == "Shrinkage" else TARGET / 2
        for attempt in range(TOLERANCE_REFINEMENTS + 1):
            print(f"  {method}, {workers} workers: audit at {tol:g}", flush=True)
            try:
                result, fold_gap, refit_gap = self.audit(method, workers, tol)
            except RuntimeError as error:
                if method != "Shrinkage" or "did not converge" not in str(error):
                    raise
                return dict(tolerance=tol, failure=str(error), times_ms=[]), None
            if max(fold_gap, refit_gap) <= TARGET:
                break
            if attempt < TOLERANCE_REFINEMENTS:
                tol /= 2

        record = dict(
            tolerance=tol,
            max_fold_relative_gap=fold_gap,
            max_refit_relative_gap=refit_gap,
            selected_alpha=float(self.alphas[result.selected]),
            times_ms=[],
        )
        if max(fold_gap, refit_gap) > TARGET:
            record["failure"] = "Relative duality gap exceeded the target."
            return record, None
        return record, result

    def measure(self, workers):
        records = {}
        audited = {}
        for count in workers:
            for method in METHODS:
                key = (method, count)
                records[key], audited[key] = self.calibrate(*key)

        cases = [key for key, result in audited.items() if result is not None]
        rng = np.random.default_rng(SEED)
        for repetition in range(REPETITIONS + 1):
            for index in rng.permutation(len(cases)):
                key = cases[index]
                record = records[key]
                start = perf_counter_ns()
                fitted, _ = self.fit(*key, record["tolerance"])
                elapsed = (perf_counter_ns() - start) / 1e6
                self.verify_match(self.result(key[0], fitted), audited[key])
                if repetition:
                    record["times_ms"].append(elapsed)
            print(f"  Finished repetition {repetition}/{REPETITIONS}", flush=True)
        return [
            dict(method=method, workers=count, **record)
            for (method, count), record in records.items()
        ]


def path_gaps(x, y, alphas, coefficients):
    gaps = []
    for alpha, beta in zip(alphas, coefficients, strict=True):
        evaluation = evaluate_solution(x, y, alpha, beta, target=TARGET)
        if "relative_gap" not in evaluation.metrics:
            raise ValueError("Invalid coefficients or nonfinite duality gap.")
        gaps.append(evaluation.metrics["relative_gap"])
    return gaps


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def hardware():
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    return {
        "cpu": cpu,
        "platform": platform.platform(),
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
    }


def table(data):
    lines = [
        "| Dataset | Package | 1 worker (ms) | 8 workers (ms) | Speedup |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for dataset in data["datasets"]:
        cases = {(row["method"], row["workers"]): row for row in dataset["results"]}
        for method in METHODS:
            cells = []
            medians = []
            for count in WORKERS:
                values = cases[method, count]["times_ms"]
                if values:
                    center = median(values)
                    low, _, high = quantiles(values, n=4, method="inclusive")
                    cells.append(f"{center:.2f} [{low:.2f}, {high:.2f}]")
                    medians.append(center)
                else:
                    cells.append("Target missed")
            speedup = f"{medians[0] / medians[1]:.2f}x" if len(medians) == 2 else "—"
            lines.append(
                f"| {dataset['title']} | {method} | {' | '.join(cells)} | {speedup} |"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    parser.add_argument(
        "--serial", action="store_true", help="Run a serial diagnostic."
    )
    parser.add_argument(
        "--publish", action="store_true", help="Update the Python docs."
    )
    args = parser.parse_args()
    if args.publish and (args.serial or args.dataset):
        parser.error("--publish requires all datasets and both worker budgets.")

    workers = (1,) if args.serial else WORKERS
    extension = Path(_shrinkage.__file__).resolve()
    data = {
        "target_relative_gap": TARGET,
        "seed": SEED,
        "repetitions": REPETITIONS,
        "iteration_limits": ITERATIONS,
        "software": {
            name: version(name)
            for name in (
                "shrinkage",
                "numpy",
                "scipy",
                "scikit-learn",
                "celer",
                "joblib",
                "datamonger",
            )
        },
        "python": platform.python_version(),
        "hardware": hardware(),
        "native_extension": {"path": str(extension), "sha256": digest(extension)},
        "datasets": [],
    }
    print(f"Shrinkage extension {extension} ({data['native_extension']['sha256']})")
    warnings.filterwarnings(
        "ignore", category=FutureWarning, message=".*'n_alphas' was deprecated.*"
    )
    # The independent certificate determines which cases reached the target.
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    with threadpool_limits(limits=1), parallel_config(backend="threading"):
        if effective_n_jobs(max(workers)) != max(workers):
            raise RuntimeError("joblib cannot use the requested benchmark workers.")
        data["threadpools"] = threadpool_info()
        for title in args.dataset or DATASETS:
            print(title, flush=True)
            reference, min_ratio = DATASETS[title]
            x, y, max_dot, metadata = prepare_regression_data(
                reference, ROOT / ".build/datamonger-python"
            )
            anchor = max_dot / len(y)
            alphas = np.geomspace(anchor, min_ratio * anchor, 50)
            benchmark = Benchmark(x, y, alphas)
            prepared = sha256(x.tobytes(order="F"))
            prepared.update(y.tobytes())
            data["datasets"].append(
                dict(
                    title=title,
                    **metadata,
                    prepared_sha256=prepared.hexdigest(),
                    fold_assignment_sha256=sha256(
                        benchmark.fold_ids.astype("<i8").tobytes()
                    ).hexdigest(),
                    alphas=alphas.tolist(),
                    results=benchmark.measure(workers),
                )
            )

    output = (
        DOCS / "figures/cross-validation.json"
        if args.publish
        else (ROOT / ".build/python-cross-validation.json")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if args.publish:
        page = DOCS / "cross-validation.md"
        before, remainder = page.read_text().split(TABLE_START)
        _, after = remainder.split(TABLE_END)
        page.write_text(f"{before}{TABLE_START}\n\n{table(data)}\n\n{TABLE_END}{after}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
