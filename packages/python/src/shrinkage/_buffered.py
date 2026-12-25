"""Identify direct NumPy file mappings without reading their payload."""

from __future__ import annotations

import mmap
import sys
from pathlib import Path

import numpy as np


def metadata(x: object) -> tuple[Path, int, int, int, bool, bool, str] | None:
    """Return file, offset, shape, layout, byte order and dtype."""
    if not isinstance(x, np.memmap):
        # NumPy may hide a mapping behind a memoryview or a stride-trick
        # wrapper. Inspect the owners before an estimator converts the input.
        if not isinstance(x, (np.ndarray, memoryview)):
            return None
        base: object = x
        seen: set[int] = set()
        while base is not None and id(base) not in seen:
            seen.add(id(base))
            # A bare mmap can also back an ordinary shared-memory array.
            if isinstance(base, np.memmap):
                raise ValueError("pass the original memmap, not an array view")
            base = (
                base.obj
                if isinstance(base, memoryview)
                else getattr(base, "base", None)
            )
        return None
    if type(x) is not np.memmap or not isinstance(x.base, mmap.mmap):
        raise ValueError("memmap views and subclasses are unsupported")
    if x.base.closed or x.mode not in ("r", "r+", "w+") or x.filename is None:
        raise ValueError("expected an open, file-backed memmap without copy-on-write")
    if x.ndim != 2 or not (x.flags.c_contiguous or x.flags.f_contiguous):
        raise ValueError("expected a contiguous two-dimensional memmap")
    if x.dtype.name not in (
        "float32",
        "float64",
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
    ):
        raise TypeError("memmap must contain float32, float64 or integer values")
    little = sys.byteorder == "little" if x.dtype.isnative else x.dtype.byteorder == "<"
    return (
        Path(x.filename),
        x.offset,
        *x.shape,
        x.flags.f_contiguous,
        little,
        x.dtype.name,
    )
