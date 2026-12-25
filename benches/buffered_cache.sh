#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf 'rows\tcolumns\tsignals\tthreads\tround\tcache_mib\telapsed_s\tpeak_kib\tread_bytes\tdisk_bytes\tselected_index\tslopes\n'
run_case() {
    local threads=$1 cores=$2 round_id mib
    local order=(0 64 16 256 32 128)
    for round_id in 1 2; do
        for mib in "${order[@]}"; do
            taskset -c "$cores" Rscript benches/buffered_cache.R "$tmp" "$n" "$p" "$k" "$threads" "$round_id" "$mib"
        done
        order=(128 32 256 16 64 0)
    done
}
while read -r n p k; do
    Rscript benches/buffered_cache.R "$tmp" "$n" "$p" "$k"
    run_case 1 4
    if [[ $n == 40000 ]]; then
        run_case 8 0-7
    fi
done <<'CASES'
16000 1024 3
16000 1024 102
8000 2048 205
16000 1024 512
40000 1024 102
CASES
