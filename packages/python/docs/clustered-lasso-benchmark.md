# Clustered lasso benchmark

Each marker shows the median fit time and relative duality gap from five cold
fits at the same iteration limit. Horizontal bars show the middle half of the
fit times. Both axes use logarithmic scales. The dashed line marks the common
accuracy target of $10^{-6}$.

## Gaussian regression

### AqSolDB

9,982 observations and 17 predictors. [Datamonger
dataset](https://datamonger.dev/datasets/harvard-dataverse/aqsoldb/1)

::: {.component name="lasso-benchmark" props='{"dataset":"clustered-aqsoldb"}'}

[Download the curve data](figures/clustered-lasso-curves.json) for the AqSolDB
comparison.

:::

### CT Slice Localization

53,500 observations and 379 predictors. [UCI
dataset](https://archive.ics.uci.edu/dataset/206/relative%2Blocation%2Bof%2Bct%2Bslices%2Bon%2Baxial%2Baxis)

::: {.component name="lasso-benchmark" props='{"dataset":"ct-slices"}'}

[Download the curve data](figures/clustered-lasso-curves.json) for the CT Slice
Localization comparison.

:::

## Logistic regression

### Adult (a9a)

32,561 observations and 123 predictors in the training split. [Datamonger
dataset](https://datamonger.dev/datasets/libsvm/a9a/1)

::: {.component name="lasso-benchmark" props='{"dataset":"adult-a9a"}'}

[Download the curve data](figures/clustered-lasso-curves.json) for the Adult
comparison.

:::

### IJCNN 2001 Challenge

49,990 observations and 22 predictors in the training split. [LIBSVM
dataset](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html#ijcnn1)

::: {.component name="lasso-benchmark" props='{"dataset":"ijcnn1"}'}

[Download the curve data](figures/clustered-lasso-curves.json) for the IJCNN
comparison.

:::

Datamonger registry 1.14.0 supplies the four version 1 datasets. All fits use
nonconstant predictors scaled to unit variance and a penalty on every signed
coefficient difference. The fusion weight per pair is the L1 weight divided by
the number of other predictors. Both weights are set together at one tenth of
the strength that gives zero coefficients. Gaussian fits use centered predictors
and responses. Logistic fits use a free intercept and preserve the sparse
designs.

OSQP forms the Gaussian objective from matrix cross-products, and PyLops uses a
thin QR factorization. Fit time includes those reductions, graph construction,
and CVXPY compilation where applicable. Dataset preparation, one warm-up per
solver, and independent duality gap checks are outside the timer. All fits use
one thread. The gap is divided by the null-model loss.
