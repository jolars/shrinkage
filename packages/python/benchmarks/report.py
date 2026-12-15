"""Run the Metewand comparison or redraw its retained documentation figure."""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "packages/python"
OUTPUT = PACKAGE / "docs/figures"
METHODS = ("shrinkage", "scikit-learn", "skglm", "celer")
DATASETS = {
    "brca1": "BRCA1",
    "koussounadis2014": "Koussounadis2014",
    "aqsoldb": "AqSolDB",
    "rhee2006": "Rhee2006",
}


def candidate(snapshot, dataset, method):
    selected = [
        row
        for row in snapshot["candidates"]
        if row["dataset"] == dataset and row["implementation"] == method
    ]
    if len(selected) != 1:
        raise ValueError(f"Expected one configuration for {dataset} and {method}.")
    return selected[0]


def censored_repetitions(snapshot, settings):
    return {
        profile["measurement_index"]
        for profile in snapshot.get("profiles", [])
        if profile["candidate_id"] == settings.get("id")
        and profile["status"] == "censored"
    }


def validate_completion(snapshot):
    completeness = snapshot["completeness"]
    if completeness["complete"]:
        return
    profiles = snapshot.get("profiles", [])
    censored = [
        profile
        for profile in profiles
        if profile["status"] == "censored" and profile["reason"] == "active_time_limit"
    ]
    censored_runs = {profile["resolved_specification_id"] for profile in censored}
    censored_slots = {
        slot["id"]
        for slot in snapshot.get("slots", [])
        if slot["state"] == "censored"
        and slot["resolved_specification_id"] in censored_runs
    }
    for settings in snapshot["candidates"]:
        repetitions = [
            profile["measurement_index"]
            for profile in profiles
            if profile["candidate_id"] == settings.get("id")
            and (profile["status"] == "accepted" or profile in censored)
        ]
        if sorted(repetitions) != list(range(settings["measurement_repetitions"])):
            raise ValueError("The Metewand comparison is incomplete.")
    if not censored or any(
        not (
            (issue["code"] == "unsatisfied_slot" and issue["slot_id"] in censored_slots)
            or (
                issue["code"] == "unfinished_profile"
                and any(
                    profile["candidate_id"] == issue["candidate_id"]
                    for profile in censored
                )
            )
        )
        for issue in completeness["issues"]
    ):
        raise ValueError("The Metewand comparison is incomplete.")


def collect_observations(snapshot):
    validate_completion(snapshot)
    rows = [
        row
        for row in snapshot["observations"]
        if row["selected"] and not row["warmup"] and row["valid"]
    ]
    expected = {(dataset, method) for dataset in DATASETS for method in METHODS}
    observed = {(row["dataset"], row["implementation"]) for row in rows}
    if not observed <= expected:
        raise ValueError("Unexpected lasso implementation or dataset.")
    for dataset, method in expected - observed:
        settings = candidate(snapshot, dataset, method)
        if censored_repetitions(snapshot, settings) != set(
            range(settings["measurement_repetitions"])
        ):
            raise ValueError(f"No measurements for {dataset} and {method}.")
    for dataset in DATASETS:
        hashes = {
            snapshot["provenance"][row["provenance_id"]]["dataset"]["output"]["sha256"]
            for row in rows
            if row["dataset"] == dataset
        }
        if len(hashes) > 1:
            raise ValueError(
                f"Measurements for {dataset} must use the same materialization."
            )
    for row in rows:
        if row["timing_scope"] != "execute_only":
            raise ValueError("Expected execute_only measurements.")
        if row["profile"]["delivery"] != "fresh_sequence":
            raise ValueError("Expected independent fresh-sequence fits.")
        if row["implementation_time_ns"] is None or row["implementation_time_ns"] <= 0:
            raise ValueError("The worker did not report a positive fit time.")
        pools = row["statistics"]["threadpools"]
        if not pools or any(pool["num_threads"] != 1 for pool in pools):
            raise ValueError("Numerical libraries must use one thread.")
    return rows


def run_comparison(executable: str):
    directory = (
        ROOT / ".build/python-lasso" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    )
    directory.mkdir(parents=True)
    manifest = PACKAGE / "benchmarks.yaml"
    environment = os.environ.copy()
    environment["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + environment["PATH"]
    )
    cache = ROOT / ".build/datamonger-python"
    cache.mkdir(parents=True, exist_ok=True)
    runtime = directory / "runtime.json"
    runtime.write_text(json.dumps({"version": 1, "caches": {"datamonger": str(cache)}}))
    common = ["--manifest", str(manifest), "--runtime-config", str(runtime)]
    commands = (
        ["check", *common, "--workers"],
        ["run", *common, "--output-dir", str(directory / "run")],
        [
            "export",
            "--output-dir",
            str(directory / "run"),
            "--destination",
            str(directory / "analysis"),
            "--format",
            "json",
        ],
    )
    for command in commands:
        subprocess.run([executable, *command], cwd=ROOT, env=environment, check=True)
    source = directory / "analysis/results.json"
    snapshot = json.loads(source.read_text())
    for dataset in DATASETS:
        for method in METHODS:
            convergence_points(snapshot, dataset, method)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, OUTPUT / "lasso.json")
    print(f"Retained Metewand run: {directory.relative_to(ROOT)}", flush=True)
    return snapshot


def convergence_points(snapshot, dataset, method):
    rows = [
        row
        for row in collect_observations(snapshot)
        if row["dataset"] == dataset and row["implementation"] == method
    ]
    settings = candidate(snapshot, dataset, method)
    repetitions = settings["measurement_repetitions"]
    censored = censored_repetitions(snapshot, settings)
    points = []

    def control(row):
        return row["profile"]["observation_control"]["iterations"]

    for limit in sorted({control(row) for row in rows}):
        selected = [row for row in rows if control(row) == limit]
        indices = {row["measurement_index"] for row in selected}
        expected = set(range(repetitions))
        if len(selected) != len(indices) or not indices <= expected:
            raise ValueError("Invalid measurement indices.")
        missing = expected - indices
        if missing:
            if missing <= censored:
                continue
            raise ValueError(
                "Every plotted control must have the declared repetitions."
            )
        if repetitions < 2:
            raise ValueError("Error bars require at least two declared repetitions.")
        times = [row["implementation_time_ns"] / 1e6 for row in selected]
        lower, _, upper = quantiles(times, n=4, method="inclusive")
        points.append(
            {
                "iteration_limit": limit,
                "time_ms": median(times),
                "time_lower_ms": lower,
                "time_upper_ms": upper,
                "relative_gap": median(
                    row["metrics"]["relative_gap"] for row in selected
                ),
            }
        )
    return points


def render(snapshot):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    observations = collect_observations(snapshot)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        figure, axes = plt.subplots(
            2, 2, figsize=(9.4, 6.5), sharey=True, layout="constrained"
        )
        colors = ("#2563a6", "#bb5725", "#328252", "#794b96")
        for ax, (dataset, title) in zip(axes.flat, DATASETS.items(), strict=True):
            rows = [row for row in observations if row["dataset"] == dataset]
            shape = rows[0]["statistics"]["matrix_shape"] if rows else None
            censored = []
            for method, color in zip(METHODS, colors, strict=True):
                points = convergence_points(snapshot, dataset, method)
                times = np.array([point["time_ms"] for point in points])
                gaps = np.maximum(
                    [point["relative_gap"] for point in points], np.finfo(float).eps
                )
                settings = candidate(snapshot, dataset, method)
                count = len(censored_repetitions(snapshot, settings))
                if count:
                    censored.append(
                        f"{method} ({count}/{settings['measurement_repetitions']})"
                    )
                version = next(
                    (
                        row["statistics"]["version"]
                        for row in observations
                        if row["implementation"] == method
                    ),
                    None,
                )
                ax.plot(
                    times,
                    gaps,
                    "o-",
                    color=color,
                    linewidth=1.6,
                    markersize=3.5,
                    label=f"{method} {version}" if version else method,
                )
                errors = [
                    [point["time_ms"] - point["time_lower_ms"] for point in points],
                    [point["time_upper_ms"] - point["time_ms"] for point in points],
                ]
                ax.errorbar(
                    times,
                    gaps,
                    xerr=errors,
                    fmt="none",
                    ecolor=color,
                    alpha=0.35,
                    capsize=2,
                    linewidth=1,
                )
            target = candidate(snapshot, dataset, METHODS[0])["observation_policy"][
                "profile"
            ]["policy"]["threshold"]
            ax.axhline(target, color="#666666", linestyle="--", linewidth=1)
            ax.set_yscale("log")
            ax.set_xlim(left=0, right=ax.get_xlim()[1] * 1.05)
            if shape:
                n, p = shape
                title = f"{title} · {n:,} x {p:,}"
            ax.set_title(title, loc="left", weight="bold")
            if censored:
                ax.text(
                    0.98,
                    0.02,
                    "Censored: " + ", ".join(censored),
                    transform=ax.transAxes,
                    ha="right",
                    fontsize=8,
                )
            ax.grid(color="#e5e7eb")
            ax.set_axisbelow(True)
            for spine in ("top", "right", "left"):
                ax.spines[spine].set_visible(False)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(
            handles, labels, loc="outside upper center", ncols=4, frameon=False
        )
        figure.supxlabel("Python fit time (ms)")
        figure.supylabel("Duality gap relative to null-model loss")
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=180)
        plt.close(figure)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="store_true", help="Run a new comparison first."
    )
    parser.add_argument(
        "--check", action="store_true", help="Check the retained figure."
    )
    args = parser.parse_args()
    if args.run and args.check:
        parser.error("Choose --run or --check.")
    if args.run:
        executable = shutil.which(os.environ.get("METEWAND", "metewand"))
        if executable is None:
            parser.error("Install the Metewand CLI or set METEWAND to its executable.")
        snapshot = run_comparison(executable)
    else:
        snapshot = json.loads((OUTPUT / "lasso.json").read_text())
    figure = render(snapshot)
    destination = OUTPUT / "lasso.png"
    if args.check:
        if destination.read_bytes() != figure:
            raise ValueError("Regenerate the lasso figure from its retained results.")
        print("Lasso benchmark figure matches the retained results.")
    else:
        destination.write_bytes(figure)
        print(f"Wrote {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
