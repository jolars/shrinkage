"""Measure CSR conversion and prediction in a fresh Linux process per case.

Run with a release extension and pass the desired index width, e.g.
`python packages/python/benchmarks/csr_snapshot.py 32`.
"""

import argparse
import resource
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.sparse import csr_array

from shrinkage import _shrinkage


def peak_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bits", type=int, choices=(32, 64))
    parser.add_argument("--rows", type=int, default=131072)
    parser.add_argument("--columns", type=int, default=4096)
    parser.add_argument("--per-row", type=int, default=32)
    args = parser.parse_args()
    n, p, k = args.rows, args.columns, args.per_row
    if not (n > 0 and 0 < k <= p):
        parser.error(
            "require positive dimensions and at most one entry per column per row"
        )
    dtype = np.int32 if args.bits == 32 else np.int64
    if max(n * k, p) > np.iinfo(dtype).max:
        parser.error("shape or offset too large for index width")

    extension = Path(_shrinkage.__file__).resolve()
    print(extension, sha256(extension.read_bytes()).hexdigest())
    # Avoid a dense fixture or a large temporary before measuring peak RSS.
    offsets = np.arange(n + 1, dtype=dtype) * k
    indices = np.empty((n, k), dtype=dtype)
    for j in range(k):
        indices[:, j] = np.arange(n, dtype=dtype) % (p // k) + j * (p // k)
    x = csr_array((np.ones(n * k), indices.ravel(), offsets), shape=(n, p), copy=False)
    assert x.indices.dtype == x.indptr.dtype == dtype
    beta = np.linspace(-1, 1, p)
    expected = x @ beta
    coefficients = beta.tolist()
    times = []
    before = peak_mib()
    for repeat in range(7):
        start = perf_counter()
        prediction = _shrinkage._predict_sparse(x, coefficients, 0.0)
        times.append(1000 * (perf_counter() - start))
        if repeat == 0:
            first = peak_mib()
        np.testing.assert_allclose(prediction, expected, atol=1e-10)
    print("rows,columns,nnz,bits,initial_peak_mib,first_peak_mib,median_ms")
    print(f"{n},{p},{x.nnz},{args.bits},{before:.2f},{first:.2f},{median(times):.3f}")


if __name__ == "__main__":
    main()
