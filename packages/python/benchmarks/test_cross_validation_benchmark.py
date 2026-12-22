"""Check the accuracy gate and score parity for the native CV workers."""

from dataclasses import replace
from importlib.metadata import version
from types import SimpleNamespace

import numpy as np
import pytest
from cross_validation import CVData, CVResult, CVWorker, evaluate_cv, path_gaps
from cross_validation_report import summarize, timing_cell
from lasso import evaluate_solution
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

TARGET = 1e-6


@pytest.mark.parametrize("method", ["shrinkage", "scikit-learn", "celer"])
@pytest.mark.filterwarnings("ignore:.*'n_alphas' was deprecated:FutureWarning")
def test_native_scores_and_paths(tmp_path, method):
    sklearn_version = tuple(map(int, version("scikit-learn").split(".")[:2]))
    if method == "celer" and sklearn_version >= (1, 9):
        pytest.skip("Celer CV requires the benchmark's compatibility environment.")

    rng = np.random.default_rng(71)
    x = np.asfortranarray(rng.normal(size=(100, 25)))
    y = x[:, 0] + rng.normal(size=len(x))
    anchor = np.max(np.abs(x.T @ y)) / len(y)
    alphas = np.geomspace(anchor, 0.1 * anchor, 6)
    fold_ids = np.empty(len(y), dtype=int)
    for fold, (_, test) in enumerate(KFold(10, shuffle=True, random_state=71).split(x)):
        fold_ids[test] = fold

    np.savez(tmp_path / "design.npz", x=x, y=y)
    np.savez(tmp_path / "grid.npz", alphas=alphas, fold_ids=fold_ids)
    context = SimpleNamespace(
        dataset_dir=tmp_path, problem_dir=tmp_path, parameters={"workers": 1}
    )
    worker = CVWorker(method)
    with threadpool_limits(limits=1):
        inputs = worker.prepare(context)
        fitted = worker.extract(worker.fit(inputs, TARGET / 4))
        evaluation = evaluate_cv(inputs, fitted, TARGET)

    assert fitted.fold_coefficients.shape == (10, 6, 25)
    assert fitted.refit_coefficients.shape == ((6 if method == "shrinkage" else 1), 25)
    assert evaluation.verdict == "reached"
    assert evaluation.metrics["max_relative_gap"] <= TARGET


@pytest.fixture
def exact_path():
    x = np.array([[1.0], [-1.0], [1.0], [-1.0]])
    data = CVData(x, 2 * x[:, 0], np.array([2.0, 0.5]), np.array([0, 0, 1, 1]))
    coefficients = np.array([[0.0], [1.5]])
    return data, CVResult(
        np.stack([coefficients] * 2),
        coefficients,
        np.array([[4.0, 0.25], [4.0, 0.25]]),
        1,
    )


def test_accuracy_gate_checks_every_candidate(exact_path):
    data, result = exact_path
    assert evaluate_cv(data, result, TARGET).verdict == "reached"

    bad_fold = result.fold_coefficients.copy()
    bad_fold[0, 0, 0] = 0.5
    scores = result.scores.copy()
    scores[0, 0] = 2.25
    evaluation = evaluate_cv(
        data, replace(result, fold_coefficients=bad_fold, scores=scores), TARGET
    )
    assert evaluation.verdict == "not_reached"
    assert evaluation.metrics["max_fold_relative_gap"] > TARGET

    bad_refit = result.refit_coefficients.copy()
    bad_refit[0, 0] = 0.5
    evaluation = evaluate_cv(
        data, replace(result, refit_coefficients=bad_refit), TARGET
    )
    assert evaluation.verdict == "not_reached"
    assert evaluation.metrics["max_refit_relative_gap"] > TARGET

    assert (
        evaluate_cv(data, replace(result, scores=scores), TARGET).verdict == "invalid"
    )


def test_vectorized_certificates_match_single_lasso_certificates():
    rng = np.random.default_rng(71)
    x, y = rng.normal(size=(12, 4)), rng.normal(size=12)
    alphas = np.array([1.0, 0.1, 0.01])
    coefficients = rng.normal(size=(3, x.shape[1]))
    expected = [
        evaluate_solution(x, y, alpha, beta).metrics["relative_gap"]
        for alpha, beta in zip(alphas, coefficients, strict=True)
    ]
    np.testing.assert_allclose(path_gaps(x, y, alphas, coefficients), expected)


def test_report_keeps_uncertified_points_out_of_target_timings():
    def observation(index, step, gap, reached):
        return {
            "candidate_id": "candidate",
            "dataset": "brca1",
            "implementation": "celer",
            "selected": True,
            "warmup": False,
            "valid": True,
            "primary_time_ns": 10_000_000 * (step + 1),
            "primary_time": "implementation_time",
            "timed_wall_time_ns": 21_000_000,
            "timing_scope": "execute_only",
            "profile": {
                "delivery": "fresh_sequence",
                "schedule_index": step,
                "observation_control": {"tolerance": 10 ** (-3 - step)},
            },
            "statistics": {"threadpools": [{"num_threads": 1}], "software": {}},
            "provenance_id": "evidence",
            "observation_id": f"{index}-{step}",
            "measurement_index": index,
            "completion": "reached" if reached else "not_reached",
            "metrics": {"max_relative_gap": gap},
        }

    snapshot = {
        "slots": [],
        "candidates": [
            {
                "id": "candidate",
                "dataset": "brca1",
                "implementation": "celer",
                "measurement_repetitions": 2,
                "parameters": {"implementation": {"workers": 1}},
                "observation_policy": {"profile": {"policy": {"threshold": TARGET}}},
            }
        ],
        "profiles": [
            {
                "candidate_id": "candidate",
                "measurement_index": 0,
                "status": "accepted",
                "reason": "target_reached",
            },
            {
                "candidate_id": "candidate",
                "measurement_index": 1,
                "status": "censored",
                "reason": "schedule_exhausted",
            },
        ],
        "observations": [
            observation(0, 0, 1e-4, False),
            observation(0, 1, 1e-7, True),
            observation(1, 0, 1e-3, False),
        ],
        "provenance": {
            "evidence": {
                "dataset": {"output": {"sha256": "digest"}},
                "host": {},
                "manifest_hash": "manifest",
                "tool_version": "test",
            }
        },
    }

    (case,) = summarize(snapshot)["cases"]
    assert case["times_ms"] == [20]
    assert len(case["observations"]) == 3
    assert timing_cell(case) == ("1/2 reached", None)
    snapshot["observations"][1]["metrics"]["max_relative_gap"] = 1e-4
    with pytest.raises(ValueError, match="missed the gap target"):
        summarize(snapshot)

    snapshot["slots"] = [{"state": "retry_required"}]
    with pytest.raises(ValueError, match="requires retry"):
        summarize(snapshot)
