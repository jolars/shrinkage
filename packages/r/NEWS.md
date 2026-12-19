# shrinkage-r 0.1.0

## Features

- expose Python thread budgets and tune sparse normalization ([`abd0dab`](https://github.com/jolars/shrinkage/commit/abd0dab4288f19fa8fd35ac20a459843021deb5c))
- parallelize normalization and CV in R and Python ([`2a4b05b`](https://github.com/jolars/shrinkage/commit/2a4b05b9d55f1deda48fb0760ed8a966eacdba1e))

## Bug fixes

- use the wide path endpoint for square designs ([`31bde68`](https://github.com/jolars/shrinkage/commit/31bde68ea5b43d84710d156bce93740a8c674774))

## Performance improvements

- accelerate Gaussian lasso paths ([`6949925`](https://github.com/jolars/shrinkage/commit/6949925c5ec5e3922d07207e16f0c9ad150ea8e0))
- parallelize full coordinate descent and IRLS correlations ([`5443f2b`](https://github.com/jolars/shrinkage/commit/5443f2b9f949a375e50638b46b6b3ecc7a72201f))
- enable scoped LazyMatrix shared-column kernels ([`c7bb8bf`](https://github.com/jolars/shrinkage/commit/c7bb8bf4282aa7c11055949b0469a6117e2effd6))
- schedule Gaussian lasso path intervals in Python and R ([`44fa917`](https://github.com/jolars/shrinkage/commit/44fa917b42091db44cb526ac7a2430c2534edb0f))
- use LazyMatrix for dense Gram precomputation ([`cbf6f99`](https://github.com/jolars/shrinkage/commit/cbf6f99123c58c7e288d22d9950eea9cbe33be30))
- use scoped parallel matrix-vector products ([`5e9034f`](https://github.com/jolars/shrinkage/commit/5e9034f287b02c47bb95ef4b4f56b5c9de4b7a8e))
