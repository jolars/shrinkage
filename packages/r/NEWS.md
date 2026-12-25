# shrinkage-r 0.1.0

## Breaking changes

- require faer and use its columns for solver products ([`9d5a6e3`](https://github.com/jolars/shrinkage/commit/9d5a6e3e53ff4e8c647292d4ce6c5282fa5920ec))
- let matrices select proximal solver work vectors ([`3f338ca`](https://github.com/jolars/shrinkage/commit/3f338ca6c2b1a24159de5a408d3ec4d7fac02d99))

## Features

- run buffered cross-validation folds in parallel ([`92b3e31`](https://github.com/jolars/shrinkage/commit/92b3e312f11bfd84253a0cea8a83177d44b6ae02))
- fit file-backed Gaussian lasso paths with working sets ([`cd7f135`](https://github.com/jolars/shrinkage/commit/cd7f135af8ff6360acca2bed3018493c323f5091))
- stream proximal paths and cross-validation from file-backed designs ([`d3e8895`](https://github.com/jolars/shrinkage/commit/d3e8895e05030acc36e3c6a7e46b77d6e8e1eed6))
- stream integer matrices in R and Python ([`3b6f39d`](https://github.com/jolars/shrinkage/commit/3b6f39d1f2d65a858a4bc7d2eb92d7da4d8b4987))
- **r:** stream fitting and prediction from `FBM.code256` matrices ([`256f219`](https://github.com/jolars/shrinkage/commit/256f219dc01a5be948b26008311dc57081671dd9))
- fit and predict with file-backed float32 designs in R and Python ([`598e39b`](https://github.com/jolars/shrinkage/commit/598e39bdcfd3101ee4bc2f95ceb9d3a5b4a35758))
- choose buffered scan shapes from storage hints and capacity ([`a6a094f`](https://github.com/jolars/shrinkage/commit/a6a094f600cc5d9991c590f534a2da37985f25e6))
- **r:** fit and predict with file-backed double matrices ([`c69647b`](https://github.com/jolars/shrinkage/commit/c69647b881ccec07ddb20b111cf88b5f2dc0dda8))
- **r:** accept row-compressed designs and reuse dense matrices ([`23b0a24`](https://github.com/jolars/shrinkage/commit/23b0a2461bc3469d479721051e5ffb2f5a3a8b15))
- expose Python thread budgets and tune sparse normalization ([`abd0dab`](https://github.com/jolars/shrinkage/commit/abd0dab4288f19fa8fd35ac20a459843021deb5c))
- parallelize normalization and CV in R and Python ([`2a4b05b`](https://github.com/jolars/shrinkage/commit/2a4b05b9d55f1deda48fb0760ed8a966eacdba1e))

## Bug fixes

- preserve buffered predictions and enforce input and cache limits ([`5ca1d64`](https://github.com/jolars/shrinkage/commit/5ca1d640d15efa34506a170a3a3bba41c33ef46d))
- **r:** restore object-level checks for compiled code ([`030621f`](https://github.com/jolars/shrinkage/commit/030621fe0b6537f0fbc86076dcd017c6813b0035))
- align R and Python thread budgets with CPU limits ([`e374ea6`](https://github.com/jolars/shrinkage/commit/e374ea69c442336660e1fe678e62acf8b22d8847))
- use the wide path endpoint for square designs ([`31bde68`](https://github.com/jolars/shrinkage/commit/31bde68ea5b43d84710d156bce93740a8c674774))

## Performance improvements

- parallelize paired correlations in buffered lasso CV refits ([`abcea4b`](https://github.com/jolars/shrinkage/commit/abcea4b6632d058585aeb3cbac66724ae9e276f8))
- restore the buffered lasso cache budget for the full-data refit ([`b25934f`](https://github.com/jolars/shrinkage/commit/b25934f9457e8acbec45168c0df0c89280c724de))
- cache active columns during buffered lasso sweeps ([`1009fa5`](https://github.com/jolars/shrinkage/commit/1009fa5faec1e76de69acde561a27208057dfe0d))
- use LazyMatrix 0.16.2 for faster dense Gram products ([`f28e267`](https://github.com/jolars/shrinkage/commit/f28e2672535d3af6adedd72df3ac42a5bda001c5))
- use LazyMatrix 0.16.1 for checked residual updates ([`1ae4c39`](https://github.com/jolars/shrinkage/commit/1ae4c399d0c388f0166c830323b438acebb52ec4))
- reuse Rayon workers across R and Python fits ([`860df58`](https://github.com/jolars/shrinkage/commit/860df5853226b2b54497511f3bdab795d4c775f3))
- accelerate Gaussian lasso paths ([`6949925`](https://github.com/jolars/shrinkage/commit/6949925c5ec5e3922d07207e16f0c9ad150ea8e0))
- parallelize full coordinate descent and IRLS correlations ([`5443f2b`](https://github.com/jolars/shrinkage/commit/5443f2b9f949a375e50638b46b6b3ecc7a72201f))
- enable scoped LazyMatrix shared-column kernels ([`c7bb8bf`](https://github.com/jolars/shrinkage/commit/c7bb8bf4282aa7c11055949b0469a6117e2effd6))
- schedule Gaussian lasso path intervals in Python and R ([`44fa917`](https://github.com/jolars/shrinkage/commit/44fa917b42091db44cb526ac7a2430c2534edb0f))
- use LazyMatrix for dense Gram precomputation ([`cbf6f99`](https://github.com/jolars/shrinkage/commit/cbf6f99123c58c7e288d22d9950eea9cbe33be30))
- use scoped parallel matrix-vector products ([`5e9034f`](https://github.com/jolars/shrinkage/commit/5e9034f287b02c47bb95ef4b4f56b5c9de4b7a8e))
