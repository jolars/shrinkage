# File-backed matrix fixtures

The [binary integration test](../../binary_buffered.rs) reads six files as the
same 11 by 3 double-precision matrix. It checks every value in clipped blocks
and compares standardized Gaussian ridge fits with dense fits using both
estimated and supplied normalization parameters. Predictions use the dense
matrix to compare fitted models.

  | Producer        | Files                         | Storage order | Byte order    | Payload offset   |
  | --------------- | ----------------------------- | ------------- | ------------- | ---------------- |
  | bigmemory 4.6.6 | `bigmemory.bin`               | Column-major  | Little-endian | 0                |
  | bigstatsr 1.6.2 | `bigstatsr.bk`                | Column-major  | Little-endian | 0                |
  | NumPy 2.5.4     | `memmap-C.bin`, `array-C.npy` | Row-major     | Little-endian | 16 and 128 bytes |
  | NumPy 2.5.4     | `memmap-F.bin`, `array-F.npy` | Column-major  | Big-endian    | 16 and 128 bytes |

The R generator reopens each descriptor and copies the original backing file.
The two R payloads are byte-identical. The NumPy generator checks each mapping
after reopening it. The offsets in the table apply only to these fixtures. Use
the actual payload offset from the mapping for other files.

These checks cover complete, packed, single-file matrices. They do not test
separated columns, submatrix views, encoded values, or automatic metadata
extraction in the language bindings.

## Reproduction

Run from the Shrinkage repository root. The Rust test uses the checked-in files
and needs neither R nor Python. Use the local override with the
`buffered-matrix` branch of LazyMatrix until the adapter is released.

```sh
devenv shell -- cargo --config 'paths=["../lazymatrix"]' test --locked \
  --no-default-features --features experimental-block-reader --test binary_buffered
```

To regenerate the files, use a little-endian machine with the packages listed
above available to R and Python.

```sh
Rscript tests/fixtures/buffered/generate.R
python3 tests/fixtures/buffered/generate.py
```
