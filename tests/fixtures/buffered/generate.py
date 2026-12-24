"""Regenerate the packed float64 fixtures with NumPy from the repository root."""

from pathlib import Path

import numpy as np

dest = Path(__file__).parent
x = (np.outer(np.arange(1, 12), np.arange(3, 6)) % 13).astype(np.float64)

for order, dtype in (("C", "<f8"), ("F", ">f8")):
    # A nonzero payload offset catches readers that start at byte zero.
    raw = dest / f"memmap-{order}.bin"
    prefix = b"shrinkage matrix"
    raw.write_bytes(prefix)
    mapped = np.memmap(
        raw, mode="r+", dtype=dtype, shape=x.shape, order=order, offset=len(prefix)
    )
    mapped[:] = x
    mapped.flush()
    del mapped
    mapped = np.memmap(
        raw, mode="r", dtype=dtype, shape=x.shape, order=order, offset=len(prefix)
    )

    path = dest / f"array-{order}.npy"
    np.save(path, np.array(x, order=order, dtype=dtype), allow_pickle=False)
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    # Pin the offsets for these files only. A binding must use the actual
    # mapping offset since .npy headers can have different lengths.
    assert mapped.offset == 16 and array.offset == 128
    for matrix in (mapped, array):
        assert matrix.flags.f_contiguous == (order == "F")
        assert matrix.flags.c_contiguous == (order == "C")
        assert matrix.dtype.str == dtype
        np.testing.assert_array_equal(matrix, x)
