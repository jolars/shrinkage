"""Check the accuracy gate and score parity for the native CV benchmark."""

from importlib.metadata import version
from types import SimpleNamespace

import numpy as np
import pytest
from cross_validation import METHODS, TARGET, TOLERANCE_REFINEMENTS, Benchmark
from threadpoolctl import threadpool_limits


@pytest.fixture
def benchmark():
    rng = np.random.default_rng(71)
    x = np.asfortranarray(rng.normal(size=(100, 25)))
    y = x[:, 0] + rng.normal(size=len(x))
    anchor = np.max(np.abs(x.T @ y)) / len(y)
    return Benchmark(x, y, np.geomspace(anchor, 0.1 * anchor, 6))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.filterwarnings("ignore:.*'n_alphas' was deprecated:FutureWarning")
def test_native_scores_and_paths(benchmark, method):
    sklearn_version = tuple(map(int, version("scikit-learn").split(".")[:2]))
    if method == "Celer" and sklearn_version >= (1, 9):
        pytest.skip("Celer CV requires the benchmark's compatibility environment.")

    with threadpool_limits(limits=1):
        audited, fold_gap, refit_gap = benchmark.audit(method, 1, TARGET / 4)
        fitted, _ = benchmark.fit(method, 1, TARGET / 4)
        result = benchmark.result(method, fitted)
        benchmark.verify_match(result, audited)

    assert audited.scores.shape == (10, 6)
    assert max(fold_gap, refit_gap) <= TARGET


def test_inaccurate_cv_does_not_time_or_publish_a_verified_result(
    benchmark, monkeypatch
):
    attempted = []

    def inaccurate(method, workers, tol):
        attempted.append(tol)
        return SimpleNamespace(selected=0), 2 * TARGET, 0.0

    monkeypatch.setattr(benchmark, "audit", inaccurate)
    record, audited = benchmark.calibrate("Shrinkage", 1)
    assert attempted == [TARGET / 2**step for step in range(TOLERANCE_REFINEMENTS + 1)]
    assert audited is None
    assert record["max_fold_relative_gap"] == 2 * TARGET
    assert record["times_ms"] == []
