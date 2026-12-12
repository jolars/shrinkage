#!/usr/bin/env python3
"""Prepare weighted Gaussian benchmark inputs from verified Datamonger artifacts."""

import argparse
import ast
from array import array
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys


REGISTRY = {
    "schema_version": 1,
    "release": "1.12.0",
    "index_sha256": "fdfc328626032b818ae51d7aaaeaa8e45f1c46a6172bbe086aedf8f97697bfaf",
    "index_url": "https://github.com/jolars/datamonger/releases/download/registry-v1.12.0/index.json",
}
LARGEST = "datamonger:liu2023-california-2019@1"
WALMART = "ahorn:walmart-trips@1"


def fetch(command, dataset, name):
    receipt = json.loads(
        subprocess.check_output([*command, "fetch", dataset, "--artifact", name])
    )
    assert receipt["registry"] == REGISTRY and receipt["verification"] == "artifact"
    (artifact,) = receipt["artifacts"]
    return Path(artifact["cache_path"])


def numpy_header(stream, shape):
    if stream.read(8) != b"\x93NUMPY\x01\x00":
        raise ValueError("Expected NumPy format 1.0")
    length = int.from_bytes(stream.read(2), "little")
    header = ast.literal_eval(stream.read(length).decode("ascii").strip())
    if header != {"descr": "<f8", "fortran_order": False, "shape": shape}:
        raise ValueError(f"Unexpected NumPy header: {header}")


def read_row(stream, width):
    row = array("d")
    row.frombytes(stream.read(width * 8))
    if sys.byteorder != "little":
        row.byteswap()
    if len(row) != width:
        raise ValueError("Truncated NumPy row")
    return row


def largest(adjacency, observations):
    sensors = 8600
    with gzip.open(observations, "rb") as stream:
        numpy_header(stream, (105120, sensors))
        # Snapshot 432, measured in units of 100 vehicles per five minutes.
        stream.seek(432 * sensors * 8, 1)
        response = [value / 100 for value in read_row(stream, sensors)]
    finite_sensors = [j for j, value in enumerate(response) if math.isfinite(value)]
    index = {sensor: j for j, sensor in enumerate(finite_sensors)}
    weights = {}
    with gzip.open(adjacency, "rb") as stream:
        numpy_header(stream, (sensors, sensors))
        for i in range(sensors):
            row = read_row(stream, sensors)
            if i not in index:
                continue
            for j, weight in enumerate(row):
                if i != j and weight > 0 and j in index:
                    endpoints = (index[min(i, j)], index[max(i, j)])
                    weights[endpoints] = max(weight, weights.get(endpoints, 0.0))
    return [response[j] for j in finite_sensors], weights


def walmart(path):
    department = {}
    baskets = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        if json.loads(next(stream)) != {"_format_version": "0.1"}:
            raise ValueError("Unexpected AHORN version")
        for line in stream:
            if " {" in line:
                product, attributes = line.split(maxsplit=1)
                department[int(product)] = json.loads(attributes)["department"]
            else:
                baskets.append(tuple(map(int, line.split(","))))
    if (len(department), len(baskets)) != (88860, 69906):
        raise ValueError("Unexpected Walmart dataset dimensions")
    frequencies = Counter(product for basket in baskets for product in basket)
    products = sorted(sorted(department, key=lambda p: (-frequencies[p], p))[:4096])
    index = {product: j for j, product in enumerate(products)}
    response = [
        1.0 if department[product] == "Food, Household & Pets" else -1.0
        for product in products
    ]
    weights = Counter()
    for basket in baskets:
        members = tuple(sorted({index[p] for p in basket if p in index}))
        if len(members) > 1:
            weights[members] += 1
    return response, weights


def write_case(path, response, weights, fusion):
    case = {
        "response": response,
        "edges": sorted(weights.items()),
        "l1": 0.05,
        "fusion": fusion,
    }
    path.write_text(json.dumps(case, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--datamonger", default="datamonger")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--store-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    selector = args.output / "registry.json"
    selector.write_text(json.dumps(REGISTRY) + "\n", encoding="utf-8")
    command = [args.datamonger, "--json", "--selector", str(selector)]
    if args.cache_dir:
        command.extend(["--cache-dir", str(args.cache_dir)])
    if args.store_dir:
        command.extend(["--store-dir", str(args.store_dir)])
    if args.offline:
        command.append("--offline")

    adjacency = fetch(command, LARGEST, "adjacency")
    observations = fetch(command, LARGEST, "observations")
    response, weights = largest(adjacency, observations)
    write_case(args.output / "largest.json", response, weights, 0.10)
    response, weights = walmart(fetch(command, WALMART, "data"))
    write_case(args.output / "walmart.json", response, weights, 0.02)


if __name__ == "__main__":
    main()
