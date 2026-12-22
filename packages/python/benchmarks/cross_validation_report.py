"""Run native CV profiles with Metewand and report time at certified accuracy."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "packages/python"
DOCS = PACKAGE / "docs"
DATASETS = {"brca1": "BRCA1", "aqsoldb": "AqSolDB", "rhee2006": "Rhee2006"}
METHODS = {"shrinkage": "Shrinkage", "scikit-learn": "scikit-learn", "celer": "Celer"}
TABLE_START = "<!-- benchmark-results:start -->"
TABLE_END = "<!-- benchmark-results:end -->"


def summarize(snapshot):
    profiles_by_candidate = defaultdict(list)
    observations = defaultdict(list)
    hashes = defaultdict(set)
    if any(slot["state"] == "retry_required" for slot in snapshot["slots"]):
        raise ValueError("A CV measurement failed and requires retry.")

    for profile in snapshot["profiles"]:
        profiles_by_candidate[profile["candidate_id"]].append(profile)
    for row in snapshot["observations"]:
        if not row["selected"] or row["warmup"]:
            continue
        if not row["valid"] or not row["primary_time_ns"] or row["primary_time_ns"] < 0:
            raise ValueError("Expected valid, timed CV observations.")
        if (
            row["timing_scope"] != "execute_only"
            or row["primary_time"] != "implementation_time"
        ):
            raise ValueError("Expected the Metewand implementation-only clock.")
        if row["profile"]["delivery"] != "fresh_sequence":
            raise ValueError("Expected fresh CV calls at successive tolerances.")
        pools = row["statistics"]["threadpools"]
        if not pools or any(pool["num_threads"] != 1 for pool in pools):
            raise ValueError("The CV benchmark requires single-threaded BLAS.")
        provenance = snapshot["provenance"][row["provenance_id"]]
        hashes[row["dataset"]].add(provenance["dataset"]["output"]["sha256"])
        observations[row["candidate_id"]].append(row)

    cases = []
    for candidate in snapshot["candidates"]:
        key = candidate["id"]
        repetitions = candidate["measurement_repetitions"]
        policy = candidate["observation_policy"]["profile"]["policy"]
        profiles = sorted(
            profiles_by_candidate[key], key=lambda profile: profile["measurement_index"]
        )
        if [profile["measurement_index"] for profile in profiles] != list(
            range(repetitions)
        ):
            raise ValueError("Missing or repeated CV profiles.")
        if not all(
            profile["status"] == "accepted"
            or (
                profile["status"] == "censored"
                and profile["reason"] in {"schedule_exhausted", "active_time_limit"}
            )
            for profile in profiles
        ):
            raise ValueError("A CV profile is incomplete.")
        points = [
            {
                "observation_id": row["observation_id"],
                "repetition": row["measurement_index"],
                "step": row["profile"]["schedule_index"],
                "tolerance": row["profile"]["observation_control"]["tolerance"],
                "time_ms": row["primary_time_ns"] / 1e6,
                "executor_ms": row["timed_wall_time_ns"] / 1e6,
                "reached": row["completion"] == "reached",
                **row["metrics"],
            }
            for row in observations[key]
        ]
        reached = [point for point in points if point["reached"]]
        if sorted(point["repetition"] for point in reached) != [
            profile["measurement_index"]
            for profile in profiles
            if profile["status"] == "accepted"
        ]:
            raise ValueError("Each accepted profile must have one certified endpoint.")
        if any(point["max_relative_gap"] > policy["threshold"] for point in reached):
            raise ValueError("A selected CV point missed the gap target.")
        dataset = candidate["dataset"]
        if len(hashes[dataset]) != 1:
            raise ValueError(f"{dataset} observations need one shared materialization.")
        cases.append(
            {
                "dataset": dataset,
                "dataset_sha256": next(iter(hashes[dataset])),
                "method": candidate["implementation"],
                "workers": candidate["parameters"]["implementation"]["workers"],
                "settings": candidate["parameters"],
                "target_relative_gap": policy["threshold"],
                "profile_outcomes": [profile["reason"] for profile in profiles],
                "times_ms": [point["time_ms"] for point in reached],
                "observations": sorted(
                    points, key=lambda point: (point["repetition"], point["step"])
                ),
            }
        )

    if not cases:
        raise ValueError("No CV profiles in the export.")
    provenance = next(iter(snapshot["provenance"].values()))
    return {
        "runner": "Metewand",
        "tool_version": provenance["tool_version"],
        "manifest_sha256": provenance["manifest_hash"],
        "host": provenance["host"],
        "software": {
            row["implementation"]: row["statistics"]["software"]
            for rows in observations.values()
            for row in rows
        },
        "cases": sorted(
            cases, key=lambda case: (case["dataset"], case["method"], case["workers"])
        ),
    }


def timing_cell(case):
    times = case["times_ms"]
    profiles = case["profile_outcomes"]
    if len(times) == len(profiles):
        center = median(times)
        low, _, high = quantiles(times, n=4, method="inclusive")
        return f"{center:.2f} [{low:.2f}, {high:.2f}]", center
    if not times:
        label = "Budget reached" if "active_time_limit" in profiles else "Target missed"
        return label, None
    return f"{len(times)}/{len(profiles)} reached", None


def table(report):
    cases = {
        (case["dataset"], case["method"], case["workers"]): case
        for case in report["cases"]
    }
    expected = {
        (dataset, method, workers)
        for dataset in DATASETS
        for method in METHODS
        for workers in (1, 8)
    }
    if len(cases) != len(report["cases"]) or cases.keys() != expected:
        raise ValueError("Publishing needs the full CV comparison.")
    lines = [
        "| Dataset | Package | 1 worker (ms) | 8 workers (ms) | Speedup |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for dataset, title in DATASETS.items():
        for method, name in METHODS.items():
            first, serial = timing_cell(cases[dataset, method, 1])
            second, parallel = timing_cell(cases[dataset, method, 8])
            speedup = f"{serial / parallel:.2f}x" if serial and parallel else "—"
            lines.append(f"| {title} | {name} | {first} | {second} | {speedup} |")
    return "\n".join(lines)


def run_profiles(executable, experiment):
    out = ROOT / ".build/python-cv" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    cache = ROOT / ".build/datamonger-python"
    cache.mkdir(parents=True, exist_ok=True)
    runtime = out / "runtime.json"
    runtime.write_text(json.dumps({"version": 1, "caches": {"datamonger": str(cache)}}))
    common = [
        "--manifest",
        str(PACKAGE / "cross-validation.yaml"),
        "--experiment",
        experiment,
        "--runtime-config",
        str(runtime),
    ]
    print(f"Retaining Metewand evidence in {out}", flush=True)
    subprocess.run(
        [executable, "check", *common, "--workers"], cwd=ROOT, env=env, check=True
    )
    subprocess.run(
        [executable, "run", *common, "--output-dir", str(out / "run")],
        cwd=ROOT,
        env=env,
        check=False,
    )
    # A target miss can make run exit nonzero. Inspect the exported outcomes.
    subprocess.run(
        [
            executable,
            "export",
            "--output-dir",
            str(out / "run"),
            "--format",
            "json",
            "--destination",
            str(out / "analysis"),
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    return out / "analysis/results.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("full", "smoke"), default="full")
    parser.add_argument("--snapshot", type=Path, help="Summarize an existing export.")
    parser.add_argument(
        "--publish", action="store_true", help="Update the Python docs."
    )
    args = parser.parse_args()
    if args.publish and args.experiment != "full":
        parser.error("--publish requires the full comparison.")

    snapshot = args.snapshot
    if snapshot is None:
        executable = os.environ.get("METEWAND") or shutil.which("metewand")
        if executable is None:
            parser.error("Set METEWAND or run in the devenv shell.")
        snapshot = run_profiles(executable, args.experiment)
    report = summarize(json.loads(snapshot.read_text()))
    print(f"Metewand export: {snapshot}")
    for case in report["cases"]:
        reached = len(case["times_ms"])
        print(
            f"{case['dataset']} {case['method']} ({case['workers']} workers): "
            f"{reached}/{len(case['profile_outcomes'])} reached the target"
        )
    if args.publish:
        page = DOCS / "cross-validation.md"
        before, remainder = page.read_text().split(TABLE_START)
        _, after = remainder.split(TABLE_END)
        updated = f"{before}{TABLE_START}\n\n{table(report)}\n\n{TABLE_END}{after}"
        (DOCS / "figures/cross-validation.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        page.write_text(updated)


if __name__ == "__main__":
    main()
