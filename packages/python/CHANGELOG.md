# Changelog

## [0.5.0](https://github.com/jolars/shrinkage/compare/shrinkage-python-v0.4.0...shrinkage-python-v0.5.0) (2026-12-25)

### Breaking changes

- require faer and use its columns for solver products ([`9d5a6e3`](https://github.com/jolars/shrinkage/commit/9d5a6e3e53ff4e8c647292d4ce6c5282fa5920ec))
- let matrices select proximal solver work vectors ([`3f338ca`](https://github.com/jolars/shrinkage/commit/3f338ca6c2b1a24159de5a408d3ec4d7fac02d99))
- use faer for in-memory matrix integrations ([`7ae0178`](https://github.com/jolars/shrinkage/commit/7ae0178441434f055f706e8da81e2abbfc7a9971))
- unify model and path fitting on `Problem` ([`c965ef6`](https://github.com/jolars/shrinkage/commit/c965ef60005de1d1b119911335c58c82f731e5dd))

### Features

- run buffered cross-validation folds in parallel ([`92b3e31`](https://github.com/jolars/shrinkage/commit/92b3e312f11bfd84253a0cea8a83177d44b6ae02))
- stream proximal paths and cross-validation from file-backed designs ([`d3e8895`](https://github.com/jolars/shrinkage/commit/d3e8895e05030acc36e3c6a7e46b77d6e8e1eed6))
- stream integer matrices in R and Python ([`3b6f39d`](https://github.com/jolars/shrinkage/commit/3b6f39d1f2d65a858a4bc7d2eb92d7da4d8b4987))
- fit and predict with file-backed float32 designs in R and Python ([`598e39b`](https://github.com/jolars/shrinkage/commit/598e39bdcfd3101ee4bc2f95ceb9d3a5b4a35758))
- choose buffered scan shapes from storage hints and capacity ([`a6a094f`](https://github.com/jolars/shrinkage/commit/a6a094f600cc5d9991c590f534a2da37985f25e6))
- **python:** stream fitting and prediction from NumPy memmaps ([`73288f6`](https://github.com/jolars/shrinkage/commit/73288f61b71bb000d65ee8819e7c0c17da9a8cf7))
- enable Gram updates by default for the hybrid solver ([`5dfee5d`](https://github.com/jolars/shrinkage/commit/5dfee5d8d203f51dff16f5823f76f8567f5f5745))
- expose Python thread budgets and tune sparse normalization ([`abd0dab`](https://github.com/jolars/shrinkage/commit/abd0dab4288f19fa8fd35ac20a459843021deb5c))
- parallelize normalization and CV in R and Python ([`2a4b05b`](https://github.com/jolars/shrinkage/commit/2a4b05b9d55f1deda48fb0760ed8a966eacdba1e))
- unify model and path fitting on `Problem` ([`c965ef6`](https://github.com/jolars/shrinkage/commit/c965ef60005de1d1b119911335c58c82f731e5dd))
- **python:** expose paths for every supported model ([`1ac1053`](https://github.com/jolars/shrinkage/commit/1ac10536c8a74f1fb2e564a5043bd1c7b4391d1c))
- **python:** expose working-set controls for clustered lasso paths ([`ce59a64`](https://github.com/jolars/shrinkage/commit/ce59a640615a2b8af6a3eb2eeb7c6c5e0705ecdf))
- add duality-gap stopping to structured solvers ([`614a100`](https://github.com/jolars/shrinkage/commit/614a100badd11ea4eeb3386d303ad44c4e65d0b9))
- **python:** support sparse designs ([`ba629ed`](https://github.com/jolars/shrinkage/commit/ba629eddf3169cb6b0d5a20001b1d57f849f24a7))
- **python:** add a composable Gaussian regressor ([`1c66c16`](https://github.com/jolars/shrinkage/commit/1c66c164191247922e257cee84d4fb4ccfee442f))
- **python:** expose structured Gaussian penalties ([`3d37d5e`](https://github.com/jolars/shrinkage/commit/3d37d5e9a94fe9d2884684a05a2066e6b3783bdc))

### Bug Fixes

- validate empty file-backed paths and distinguish mapped NumPy views ([`52b8b53`](https://github.com/jolars/shrinkage/commit/52b8b533d775488c5243ee0891fafe25cf8bd737))
- preserve buffered predictions and enforce input and cache limits ([`5ca1d64`](https://github.com/jolars/shrinkage/commit/5ca1d640d15efa34506a170a3a3bba41c33ef46d))
- align R and Python thread budgets with CPU limits ([`e374ea6`](https://github.com/jolars/shrinkage/commit/e374ea69c442336660e1fe678e62acf8b22d8847))
- use the wide path endpoint for square designs ([`31bde68`](https://github.com/jolars/shrinkage/commit/31bde68ea5b43d84710d156bce93740a8c674774))

### Performance Improvements

- use LazyMatrix 0.16.2 for faster dense Gram products ([`f28e267`](https://github.com/jolars/shrinkage/commit/f28e2672535d3af6adedd72df3ac42a5bda001c5))
- use LazyMatrix 0.16.1 for checked residual updates ([`1ae4c39`](https://github.com/jolars/shrinkage/commit/1ae4c399d0c388f0166c830323b438acebb52ec4))
- reuse Rayon workers across R and Python fits ([`860df58`](https://github.com/jolars/shrinkage/commit/860df5853226b2b54497511f3bdab795d4c775f3))
- **python:** copy SciPy CSR input directly into CSC storage ([`1ee244e`](https://github.com/jolars/shrinkage/commit/1ee244e7475dfab016672f72fea4eaadfd16d59c))
- select Python training layouts from solver settings ([`3cbbcd1`](https://github.com/jolars/shrinkage/commit/3cbbcd13d51c51fbca19e4bb9ed17e27a1ab6bf0))
- reduce Gaussian path checking and sweep costs ([`70cdd62`](https://github.com/jolars/shrinkage/commit/70cdd62186d17b676052e1bace2db0046e56b2cb))
- defer automatic Gram construction on lasso paths ([`61a94bf`](https://github.com/jolars/shrinkage/commit/61a94bf0bc56090a79d19a9caeef88b691f43617))
- accelerate Gaussian lasso paths ([`6949925`](https://github.com/jolars/shrinkage/commit/6949925c5ec5e3922d07207e16f0c9ad150ea8e0))
- parallelize full coordinate descent and IRLS correlations ([`5443f2b`](https://github.com/jolars/shrinkage/commit/5443f2b9f949a375e50638b46b6b3ecc7a72201f))
- schedule Gaussian lasso path intervals in Python and R ([`44fa917`](https://github.com/jolars/shrinkage/commit/44fa917b42091db44cb526ac7a2430c2534edb0f))
- use LazyMatrix for dense Gram precomputation ([`cbf6f99`](https://github.com/jolars/shrinkage/commit/cbf6f99123c58c7e288d22d9950eea9cbe33be30))
- use scoped parallel matrix-vector products ([`5e9034f`](https://github.com/jolars/shrinkage/commit/5e9034f287b02c47bb95ef4b4f56b5c9de4b7a8e))
- defer gap certificates in Gaussian hybrid fits ([`355d702`](https://github.com/jolars/shrinkage/commit/355d702536c9ef14da8482e345da034efc883d87))
- cap automatic Gram updates for clustered lasso ([`b973ebd`](https://github.com/jolars/shrinkage/commit/b973ebdcd29191bac5e1bae2ba58d879b26606b1))
- reuse full primal gradients in Gaussian hybrid fits ([`e5b82a6`](https://github.com/jolars/shrinkage/commit/e5b82a67c40507399d2d5680ffa8506e5b090cdd))
- use a 30% working-set trigger for coordinate solvers ([`276c585`](https://github.com/jolars/shrinkage/commit/276c5854c77d33e18d8c3c70f8256440bd71c93d))
- **python:** avoid double validation of design matrix ([`722fdfb`](https://github.com/jolars/shrinkage/commit/722fdfbf3b5e3d30923395f7be67fe07ea10bfc9))

## [0.4.0](https://github.com/jolars/shrinkage/compare/shrinkage-python-v0.3.1...shrinkage-python-v0.4.0) (2026-12-14)

### Breaking changes

- share the working-set solver loop ([`4276c8d`](https://github.com/jolars/shrinkage/commit/4276c8d66eac23f0f6724c6c95cdb4ecb7bbe033))
- support `zarrs` 0.23 ([`9bc2f9b`](https://github.com/jolars/shrinkage/commit/9bc2f9b8a3ef1f48448bc0d35654594e38647e5b))

### Features

- **python:** add cross-validation and plotting ([`25a0795`](https://github.com/jolars/shrinkage/commit/25a079554245d25348bf3007aa014311e2ac9141))
- support `zarrs` 0.23 ([`9bc2f9b`](https://github.com/jolars/shrinkage/commit/9bc2f9b8a3ef1f48448bc0d35654594e38647e5b))

### Bug Fixes

- preserve exact graph proximal cuts and frozen blocks ([`1bc643b`](https://github.com/jolars/shrinkage/commit/1bc643bf13401630865f19f2da8e7b2db9db7fdd))

### Performance Improvements

- fuse IRLS column summaries with LazyMatrix 0.13 ([`0c74437`](https://github.com/jolars/shrinkage/commit/0c74437ebbdabfce294ab1b20c6cbb4f1911f80f))

## [0.3.1](https://github.com/jolars/shrinkage/compare/shrinkage-python-v0.3.0...shrinkage-python-v0.3.1) (2026-11-11)

### Bug Fixes

- **docs:** use a dedicated Python overview ([`2827160`](https://github.com/jolars/shrinkage/commit/2827160dabdeb383f677a33d24bcdc86ab78b7bf))

## [0.3.0](https://github.com/jolars/shrinkage/compare/shrinkage-python-v0.2.0...shrinkage-python-v0.3.0) (2026-11-10)

### Breaking changes

- rename `Hybrid` to `HybridCoordinateDescent` ([`3c34886`](https://github.com/jolars/shrinkage/commit/3c348866f288534a0ddb94e9d6e8d0afbce99b95))
- support configurable GLM links ([`4f38932`](https://github.com/jolars/shrinkage/commit/4f38932f1b9473ec6269c7afb5570c46296b716c))

### Features

- **python:** bind Gaussian and logistic paths ([`4282b34`](https://github.com/jolars/shrinkage/commit/4282b34066d389093b170fd1919ef1adcfc821d0))
- support configurable GLM links ([`4f38932`](https://github.com/jolars/shrinkage/commit/4f38932f1b9473ec6269c7afb5570c46296b716c))
- upgrade to `lazymatrix` 0.10.0 ([`f283dec`](https://github.com/jolars/shrinkage/commit/f283decc1329dae6d6cfc2cdaa2b777c781061e0))
- **python:** add hybrid fitting and prediction ([`7bd8c6c`](https://github.com/jolars/shrinkage/commit/7bd8c6c5f3a3814551f8edf481d198914c912f13))
- add default working-set policies ([`3404fb2`](https://github.com/jolars/shrinkage/commit/3404fb2e3f092ed2e0e861d31a09c110c424a7aa))

### Performance Improvements

- accelerate dense Python lasso fits ([`3dd3c09`](https://github.com/jolars/shrinkage/commit/3dd3c095547f9893c429646a991323e870eb0d9a))
- share KKT and dual correlations ([`800af43`](https://github.com/jolars/shrinkage/commit/800af43f060265e31871411284e5dc283725942d))
- batch coordinate descent convergence checks ([`7eef81a`](https://github.com/jolars/shrinkage/commit/7eef81a7b5b92878c9adc488edc58ba6a0720cd1))

## [0.2.0](https://github.com/jolars/shrinkage/compare/shrinkage-python-v0.1.0...shrinkage-python-v0.2.0) (2026-10-23)

### Features

- **python:** add Gaussian lasso fitting ([`81d67ad`](https://github.com/jolars/shrinkage/commit/81d67ad88b68f37eb845da0b7e702d64076139d8))
- validate dense Python inputs ([`9d073c5`](https://github.com/jolars/shrinkage/commit/9d073c56575c758e67f8d8914c3ddf325dec1c77))
- scaffold Python bindings and shared docs ([`5d844d5`](https://github.com/jolars/shrinkage/commit/5d844d5b561157ca8f7a647fbbf79611892ac10f))

### Bug Fixes

- use typed memoryview in Python input test ([`70e6182`](https://github.com/jolars/shrinkage/commit/70e61827f3bda3e8969bdc082023819681b24d39))
