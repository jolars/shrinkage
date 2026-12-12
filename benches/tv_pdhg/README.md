# Graph and hypergraph TV on real data

The benchmark compares exact-cut and PDHG-assisted proximal updates in proximal
gradient and hybrid coordinate descent. Enable PDHG on `GraphFusedLasso` or
`HypergraphTotalVariation` with `.with_pdhg_prox(50)`. The solvers fall back to
the exact map when a trial exceeds the allowed proximal gap, and use the exact
map to check convergence.

## Data

- **LargeST California 2019**, `datamonger:liu2023-california-2019@1`. The
  response is flow in units of 100 vehicles per five minutes at zero-based
  snapshot 432. Keep sensors with a finite flow value and take the larger of the
  two directed adjacency weights for each undirected edge. [LargeST
  paper](https://arxiv.org/abs/2306.08259)
- **Walmart Trips**, `ahorn:walmart-trips@1`. Keep the 4,096 most frequently
  purchased products, breaking ties by product ID. Restrict each basket to those
  products, drop baskets with fewer than two products, and weight identical
  baskets by their count. The response is +1 for products in Food, Household &
  Pets and −1 for other products. [AHORN
  dataset](https://ahorn.rwth-aachen.de/dataset/walmart-trips/)

## Reproduce

Run these commands from the repository root with Datamonger 0.13 on `PATH`.

```sh
bench_data=$(mktemp -d)
python3 benches/tv_pdhg/prepare.py "$bench_data" --cache-dir "$bench_data/cache"
SHRINKAGE_TV_BENCH_DATA="$bench_data" devenv shell -- \
  cargo bench --locked --no-default-features --features sprs_v0_11 --bench tv_pdhg
```

The preparation script pins registry 1.12.0 and uses Datamonger to verify every
artifact. The LargeST observations artifact is 1.58 GB compressed. The script
reads one snapshot without extracting the full array. Use
`--store-dir /path/to/store --offline` to prepare from an existing Datamonger
store.

The fits start from zero and use a diagonal CSC design with no normalization,
intercept, or screening. The diagonal is 0.75 at every fifth position and 1
elsewhere. The response is scaled by the same diagonal before fitting. The L1
strength is `0.05/n`. The TV multiplier is `0.10/n` for LargeST and `0.02/n` for
Walmart. The PDHG run allows 50 inner iterations per trial.

The timer includes complete fitting, including workspace allocation.
Preparation, construction of the problem and penalty, and the accuracy checks
are outside the timer. Each fit starts with a fresh workspace. The harness warms
up both solvers and alternates the backend order over three measured
repetitions. It recomputes the objective from the data and verifies stationarity
using a separate exact proximal evaluation at step `n`. The fit must converge
with an infinity-norm mapping at most `1e-5/n` and an objective within `1e-8` of
the exact PG reference. The output reports the mapping multiplied by `n`.

## Results

The LargeST graph has 8,404 sensors and 118,207 undirected edges. The Walmart
hypergraph has 4,096 products, 38,098 distinct hyperedges, and 180,214
incidences.

Each time is the median of three paired repetitions on one logical CPU of an AMD
Ryzen 7 8700G. The executable used Rust 1.100.1 and the `sprs_v0_11` feature.

  | Dataset       | Solver                    | Exact cuts (s) | PDHG (s) | PDHG updates out of PG updates |
  | ------------- | ------------------------- | -------------: | -------: | -----------------------------: |
  | LargeST       | Proximal gradient         |           1.86 |     1.84 |                         2 / 16 |
  | LargeST       | Hybrid coordinate descent |           4.84 |     5.63 |                        11 / 19 |
  | Walmart Trips | Proximal gradient         |           8.40 |    10.16 |                         1 / 14 |
  | Walmart Trips | Hybrid coordinate descent |          26.69 |    29.40 |                         1 / 22 |

All timed fits converged. The largest independently checked scaled mapping was
`7.58e-6`. The objectives for each dataset agreed within `1.3e-13`. The hybrid
solver took 70 total updates with PDHG and 50 with exact cuts on LargeST.

The [raw run](results.tsv) includes warmups as repetition 0. The library
revision was `eea4992` and the benchmark executable SHA-256 was
`b333795cab76e0aea039429551594464d410ff8865fb8fbdfc2488354416d464`.
