"""Check figure-specific assumptions using Metewand analysis observations."""

from copy import deepcopy

import pytest
from report import (
    DATASETS,
    METHODS,
    collect_observations,
    convergence_points,
    plot_data,
)


def snapshot():
    observations = []
    for dataset in DATASETS:
        for method in METHODS:
            for repetition in range(3):
                for budget in (1, 2, 3):
                    observations.append(
                        {
                            "observation_id": f"{method}-{repetition}-{budget}",
                            "implementation": method,
                            "dataset": dataset,
                            "selected": True,
                            "warmup": False,
                            "valid": True,
                            "completion": "reached" if budget == 3 else "not_reached",
                            "measurement_index": repetition,
                            "timing_scope": "execute_only",
                            "profile": {
                                "delivery": "fresh_sequence",
                                "schedule_index": budget - 1,
                                "observation_control": {"iterations": budget},
                            },
                            "statistics": {
                                "version": "0.0.0",
                                "threadpools": [{"num_threads": 1}],
                            },
                            "provenance_id": dataset,
                            "implementation_time_ns": budget * 1000,
                            "timed_wall_time_ns": budget * 2000,
                            "metrics": {
                                "relative_gap": 10.0 ** (-3 * budget),
                                "duality_gap": 2 * 10.0 ** (-3 * budget),
                            },
                        }
                    )
    return {
        "schema_version": 1,
        "completeness": {"complete": True, "issues": []},
        "candidates": [
            {"dataset": dataset, "implementation": method, "measurement_repetitions": 3}
            for dataset in DATASETS
            for method in METHODS
        ],
        "observations": observations,
        "attempts": [],
        "provenance": {
            dataset: {"dataset": {"output": {"sha256": dataset}}}
            for dataset in DATASETS
        },
    }


def test_selected_observations_keep_intermediate_points_and_exclude_warmups():
    result = snapshot()
    warmup = deepcopy(result["observations"][0])
    warmup["warmup"] = True
    superseded = deepcopy(warmup)
    superseded.update(warmup=False, selected=False, valid=False)
    result["observations"].extend([warmup, superseded])
    observations = collect_observations(result)
    assert len(observations) == len(DATASETS) * len(METHODS) * 9
    assert any(row["completion"] == "not_reached" for row in observations)


def test_reject_incomplete_export():
    result = snapshot()
    result["completeness"]["complete"] = False
    with pytest.raises(ValueError, match="incomplete"):
        collect_observations(result)


def test_curve_uses_each_fit_timer_and_declared_repetition_count():
    points = convergence_points(snapshot(), "brca1", "shrinkage")
    assert [point["time_ms"] for point in points] == pytest.approx(
        [0.001, 0.002, 0.003]
    )
    assert [point["relative_gap"] for point in points] == pytest.approx(
        [1e-3, 1e-6, 1e-9]
    )


def test_reject_control_without_enough_measurements_for_error_bars():
    result = snapshot()
    result["observations"].pop()
    with pytest.raises(ValueError, match="declared repetitions"):
        convergence_points(result, "rhee2006", "celer")


def test_successful_retry_can_follow_a_failed_attempt():
    result = snapshot()
    result["attempts"].append({"state": "failed", "failure_code": "timeout"})
    assert len(collect_observations(result)) == len(DATASETS) * len(METHODS) * 9


def test_reject_mixed_materializations_within_one_dataset():
    result = snapshot()
    result["provenance"]["different"] = {"dataset": {"output": {"sha256": "other"}}}
    result["observations"][0]["provenance_id"] = "different"
    with pytest.raises(ValueError, match="same materialization"):
        collect_observations(result)


def test_reject_multiple_threads():
    result = snapshot()
    result["observations"][0]["statistics"]["threadpools"][0]["num_threads"] = 2
    with pytest.raises(ValueError, match="one thread"):
        collect_observations(result)


def test_plot_data_keeps_separate_curves_by_dataset_and_method():
    result = snapshot()
    for entry in result["candidates"]:
        entry["observation_policy"] = {"profile": {"policy": {"threshold": 1e-8}}}
    curves = plot_data(result)
    assert list(curves) == list(DATASETS)
    for dataset, title in DATASETS.items():
        assert curves[dataset]["title"] == title
        assert curves[dataset]["target"] == 1e-8
        series = curves[dataset]["series"]
        assert [curve["method"] for curve in series] == list(METHODS)
        assert series[0]["points"] == convergence_points(result, dataset, METHODS[0])


def test_censored_repetition_hides_incomplete_tail():
    result = snapshot()
    settings = result["candidates"][-1]
    settings["id"] = "rhee2006-celer"
    result["profiles"] = [
        {"candidate_id": settings["id"], "measurement_index": 2, "status": "censored"}
    ]
    result["observations"].pop()
    assert [
        point["iteration_limit"]
        for point in convergence_points(result, "rhee2006", "celer")
    ] == [1, 2]


def test_fully_censored_method_can_have_no_observations():
    result = snapshot()
    settings = result["candidates"][-1]
    settings["id"] = "rhee2006-celer"
    result["profiles"] = [
        {
            "candidate_id": settings["id"],
            "measurement_index": index,
            "status": "censored",
        }
        for index in range(3)
    ]
    del result["observations"][-9:]
    assert convergence_points(result, "rhee2006", "celer") == []


def test_export_accepts_only_terminal_profiles_and_censored_slots():
    result = snapshot()
    result["profiles"] = []
    for index, entry in enumerate(result["candidates"]):
        entry["id"] = f"candidate-{index}"
        for rep in range(3):
            result["profiles"].append(
                {
                    "candidate_id": entry["id"],
                    "measurement_index": rep,
                    "resolved_specification_id": entry["id"],
                    "reason": "target_reached",
                    "status": "accepted",
                }
            )
    censored = result["profiles"][-1]
    censored.update(status="censored", reason="active_time_limit")
    result["slots"] = [
        {
            "id": "cutoff",
            "state": "censored",
            "resolved_specification_id": censored["resolved_specification_id"],
        }
    ]
    result["completeness"] = {
        "complete": False,
        "issues": [
            {"code": "unfinished_profile", "candidate_id": censored["candidate_id"]},
            {"code": "unsatisfied_slot", "slot_id": "cutoff"},
        ],
    }
    assert collect_observations(result)
    result["slots"][0]["state"] = "pending"
    with pytest.raises(ValueError, match="incomplete"):
        collect_observations(result)
