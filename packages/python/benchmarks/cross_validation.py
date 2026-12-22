"""Metewand workers for native Gaussian lasso cross-validation."""

from __future__ import annotations

import os
import platform
import sys
import warnings
from dataclasses import dataclass
from functools import cached_property
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path

import numpy as np
from metewand import (
    Artifact,
    Dataset,
    Evaluation,
    Result,
    read_json,
    serve_evaluator,
    serve_implementation,
)


def write_dataset(directory, x, y, metadata):
    np.savez(directory / "design.npz", x=x, y=y)
    return Dataset(metadata, [Artifact("design.npz", "application/octet-stream")])


def materialize(context):
    from lasso import prepare_regression_data

    x, y, _, metadata = prepare_regression_data(
        context.parameters["dataset_ref"], context.runtime["caches"].get("datamonger")
    )
    metadata["min_alpha_ratio"] = context.parameters["min_alpha_ratio"]
    return write_dataset(context.output_dir, x, y, metadata)


def example(context):
    rng = np.random.default_rng(context.parameters["seed"])
    x = np.asfortranarray(rng.normal(size=(100, 25)))
    x -= x.mean(axis=0)
    x /= x.std(axis=0)
    y = x[:, 0] + rng.normal(size=len(x))
    y -= y.mean()
    metadata = {
        "n_samples": len(y),
        "n_features": x.shape[1],
        "min_alpha_ratio": context.parameters["min_alpha_ratio"],
    }
    return write_dataset(context.output_dir, x, y, metadata)


def read_design(directory):
    archive = directory / "design.npz"
    if archive.exists():
        with np.load(archive, allow_pickle=False) as arrays:
            return arrays["x"], arrays["y"]
    # Small analytic reference cases use inline JSON.
    data = read_json(directory / "data.json")
    return np.asfortranarray(data["x"], dtype=float), np.asarray(data["y"], dtype=float)


def prepare_grid(data, context):
    from sklearn.model_selection import KFold

    x, y = read_design(context.dataset_dir)
    settings = context.problem_parameters
    fold_ids = np.empty(len(y), dtype=np.int64)
    cv = KFold(settings["n_folds"], shuffle=True, random_state=settings["fold_seed"])
    for fold, (_, test) in enumerate(cv.split(x)):
        fold_ids[test] = fold
    anchor = np.max(np.abs(x.T @ y)) / len(y)
    alphas = np.geomspace(anchor, data["min_alpha_ratio"] * anchor, settings["alphas"])
    np.savez(context.output_dir / "grid.npz", fold_ids=fold_ids, alphas=alphas)
    return Dataset(
        {"alphas": alphas.tolist(), "n_folds": settings["n_folds"]},
        [Artifact("grid.npz", "application/octet-stream")],
    )


@dataclass(frozen=True)
class CVData:
    x: np.ndarray
    y: np.ndarray
    alphas: np.ndarray
    fold_ids: np.ndarray

    @cached_property
    def splits(self):
        return [
            (
                np.flatnonzero(self.fold_ids != fold),
                np.flatnonzero(self.fold_ids == fold),
            )
            for fold in np.unique(self.fold_ids)
        ]

    @classmethod
    def read(cls, context):
        x, y = read_design(context.dataset_dir)
        with np.load(context.problem_dir / "grid.npz", allow_pickle=False) as grid:
            return cls(x, y, grid["alphas"], grid["fold_ids"])


@dataclass(frozen=True)
class CVResult:
    fold_coefficients: np.ndarray
    refit_coefficients: np.ndarray
    scores: np.ndarray
    selected: int


def path_gaps(x, y, alphas, coefficients):
    """Certify the whole path using dual-feasible scaled residuals."""
    n = len(y)
    residual = y[:, None] - x @ coefficients.T
    squared_norm = np.einsum("ij,ij->j", residual, residual)
    max_dot = np.max(np.abs(x.T @ residual), axis=0)
    scale = n * alphas / np.maximum(n * alphas, max_dot)
    primal = squared_norm / (2 * n) + alphas * np.abs(coefficients).sum(axis=1)
    dual = (scale * (y @ residual) - 0.5 * scale**2 * squared_norm) / n
    return (primal - dual) / (y @ y / (2 * n))


def evaluate_cv(data, result, target):
    x, y, alphas = data.x, data.y, data.alphas
    k, p = len(alphas), x.shape[1]
    n_folds = len(data.splits)
    if (
        result.fold_coefficients.shape != (n_folds, k, p)
        or result.refit_coefficients.shape not in {(1, p), (k, p)}
        or result.scores.shape != (n_folds, k)
        or not 0 <= result.selected < k
        or not all(
            np.isfinite(values).all()
            for values in (
                result.fold_coefficients,
                result.refit_coefficients,
                result.scores,
            )
        )
    ):
        return Evaluation({}, "invalid")

    scores, gaps = [], []
    for (train, test), coefficients in zip(
        data.splits, result.fold_coefficients, strict=True
    ):
        residual = y[test, None] - x[test] @ coefficients.T
        scores.append(np.mean(residual**2, axis=0))
        gaps.extend(
            path_gaps(np.asfortranarray(x[train]), y[train], alphas, coefficients)
        )
    if not np.allclose(result.scores, scores, rtol=1e-8, atol=1e-12):
        return Evaluation({}, "invalid")
    if result.selected != int(np.argmin(result.scores.mean(axis=0))):
        return Evaluation({}, "invalid")

    refit_alphas = (
        alphas if len(result.refit_coefficients) == k else alphas[[result.selected]]
    )
    refit_gaps = path_gaps(x, y, refit_alphas, result.refit_coefficients)
    all_gaps = np.concatenate((gaps, refit_gaps))
    if not np.isfinite(all_gaps).all() or all_gaps.min() < -1e-10:
        return Evaluation({}, "invalid")
    worst_gap = float(max(0.0, all_gaps.max()))
    return Evaluation(
        {
            "max_relative_gap": worst_gap,
            "max_fold_relative_gap": float(max(0.0, max(gaps))),
            "max_refit_relative_gap": float(max(0.0, refit_gaps.max())),
            "selected_alpha": float(alphas[result.selected]),
        },
        "reached" if worst_gap <= target else "not_reached",
    )


def evaluate(context):
    data = CVData.read(context)
    result = read_json(context.result_dir / "result.json")["data"]
    if result.get("arrays"):
        with np.load(
            context.result_dir / result["arrays"], allow_pickle=False
        ) as archive:
            arrays = {name: archive[name] for name in archive.files}
    else:
        arrays = {
            name: np.asarray(result[name])
            for name in ("fold_coefficients", "refit_coefficients", "scores")
        }
    target = context.semantics["one_shot_completion"]["max_relative_gap"]
    return evaluate_cv(data, CVResult(**arrays, selected=result["selected"]), target)


class CVWorker:
    def __init__(self, method):
        self.method = method
        self.software = {
            "python": platform.python_version(),
            "packages": {
                name: version(name)
                for name in (
                    "shrinkage",
                    "numpy",
                    "scipy",
                    "scikit-learn",
                    "celer",
                    "joblib",
                    "datamonger",
                    "metewand",
                )
            },
        }
        if method == "shrinkage":
            from shrinkage import _shrinkage

            extension = Path(_shrinkage.__file__).resolve()
            self.software["native_extension_path"] = str(extension)
            with extension.open("rb") as file:
                self.software["native_extension_sha256"] = file_digest(
                    file, "sha256"
                ).hexdigest()

    def prepare(self, context):
        input_dirs = context.dataset_dir, context.problem_dir
        if getattr(self, "input_dirs", None) != input_dirs:
            self.data = CVData.read(context)
            self.input_dirs = input_dirs
        self.splits = self.data.splits
        self.workers = context.parameters["workers"]
        if self.method != "shrinkage":
            from joblib import effective_n_jobs, parallel_config

            with parallel_config(backend="threading"):
                if effective_n_jobs(self.workers) != self.workers:
                    raise RuntimeError("joblib cannot use the requested CV workers.")
        return self.data

    def warmup(self, data, context):
        self.fit(data, 1e-3)

    def execute(self, data, context):
        return self.fit(data, context.observation_control["tolerance"])

    def fit(self, data, tolerance):
        x, y, alphas = data.x, data.y, data.alphas
        if self.method == "shrinkage":
            from shrinkage import CrossValidation, Lasso, StoppingCriterion

            model = Lasso(
                alphas[0],
                fit_intercept=False,
                normalization="none",
                stopping=StoppingCriterion.duality_gap(relative=tolerance),
                max_iterations=50_000,
                n_threads=self.workers,
            )
            fitted = model.cross_validate_path(
                x, y, alphas, cv=CrossValidation(fold_ids=data.fold_ids)
            )
            return fitted, None

        from joblib import parallel_config

        if self.method == "scikit-learn":
            from sklearn.linear_model import LassoCV
        else:
            from celer import LassoCV

        sklearn = self.method == "scikit-learn"
        model = LassoCV(
            alphas=alphas,
            cv=self.splits,
            fit_intercept=False,
            n_jobs=self.workers,
            tol=tolerance / 2,
            max_iter=50_000 if sklearn else 1_000,
            precompute="auto" if sklearn else False,
        )

        captured = []
        path = model.path

        def capture(x_train, y_train, **kwargs):
            grid, coefficients, gaps = path(x_train, y_train, **kwargs)
            captured.append((y_train, grid, coefficients.T))
            return grid, coefficients, gaps

        model.path = capture
        with parallel_config(backend="threading"):
            return model.fit(x, y), captured

    def extract(self, output):
        fitted, captured = output
        data = self.data
        if captured is None:
            np.testing.assert_array_equal(fitted.fold_ids, data.fold_ids)
            for path in (*fitted.fold_paths, fitted.refit_path):
                np.testing.assert_array_equal(path.lambdas, data.alphas)
            return CVResult(
                np.stack([path.coefficients for path in fitted.fold_paths]),
                fitted.refit_path.coefficients,
                fitted.fold_scores,
                fitted.selected_index,
            )

        np.testing.assert_array_equal(fitted.alphas_, data.alphas)
        (selected,) = np.flatnonzero(data.alphas == fitted.alpha_)
        if len(captured) != len(data.splits):
            raise ValueError("The timed call did not return every fold path.")
        paths = []
        for train, _ in data.splits:
            # Fold jobs can complete out of order. Match their training responses
            # after the native fit, while the result artifacts are being written.
            ((_, grid, coefficients),) = [
                path for path in captured if np.array_equal(path[0], data.y[train])
            ]
            np.testing.assert_array_equal(grid, data.alphas)
            paths.append(coefficients)
        return CVResult(
            np.stack(paths), fitted.coef_[None, :], fitted.mse_path_.T, int(selected)
        )

    def result(self, output, context):
        result = self.extract(output)
        np.savez_compressed(
            context.output_dir / "paths.npz",
            fold_coefficients=result.fold_coefficients,
            refit_coefficients=result.refit_coefficients,
            scores=result.scores,
        )
        return Result(
            {"arrays": "paths.npz", "selected": result.selected},
            [Artifact("paths.npz", "application/octet-stream")],
        )

    def statistics(self, output, context):
        from threadpoolctl import threadpool_info

        return {
            "software": self.software,
            "threadpools": threadpool_info(),
            "shape": list(self.data.x.shape),
            "cpu_affinity": (
                sorted(os.sched_getaffinity(0))
                if hasattr(os, "sched_getaffinity")
                else None
            ),
        }


if __name__ == "__main__":
    role = sys.argv[1]
    if role == "evaluate":
        serve_evaluator(evaluate)
    else:
        if role != "shrinkage":
            from sklearn.exceptions import ConvergenceWarning

            warnings.filterwarnings(
                "ignore",
                category=FutureWarning,
                message=".*'n_alphas' was deprecated.*",
            )
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
        worker = CVWorker(role)
        serve_implementation(
            prepare=worker.prepare,
            warmup=worker.warmup,
            execute=worker.execute,
            result=worker.result,
            statistics=worker.statistics,
            reset=lambda state, context: None,
        )
