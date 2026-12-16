# Clustered lasso benchmark

Each marker shows the median fit time and relative duality gap from five cold
fits at the same iteration limit. Horizontal bars show the middle half of the
fit times. Both axes use logarithmic scales. The dashed line marks the common
accuracy target of $10^{-6}$.

## Gaussian regression

### Diabetes

::: {.component name="lasso-benchmark" props='{"dataset":"diabetes"}'}

[Download the curve data](figures/clustered-lasso-curves.json) for the Diabetes
comparison.

:::

### Auto MPG

::: {.component name="lasso-benchmark" props='{"dataset":"auto-mpg"}'}

[Download the curve data](figures/clustered-lasso-curves.json) for the Auto MPG
comparison.

:::

## Logistic regression

### Breast Cancer Wisconsin

::: {.component name="lasso-benchmark" props='{"dataset":"breast-cancer"}'}

[Download the curve data](figures/clustered-lasso-curves.json) for the Breast
Cancer Wisconsin comparison.

:::

### Digits parity

::: {.component name="lasso-benchmark" props='{"dataset":"digits-parity"}'}

[Download the curve data](figures/clustered-lasso-curves.json) for the Digits
parity comparison.

:::

The fits use standardized nonconstant predictors and a penalty on every signed
coefficient difference. The fusion weight per pair is the L1 weight divided by
the number of other predictors. Both weights are set together at one tenth of
the strength that gives zero coefficients. Gaussian fits use centered responses,
and logistic fits use a free intercept. Digits parity classifies handwritten
digits as even or odd. Auto MPG uses complete cases and the six numeric
predictors other than origin. [Scikit-learn
datasets](https://scikit-learn.org/stable/datasets/toy_dataset.html) · [Auto
MPG](https://doi.org/10.24432/C5859H)

Fit time includes model setup, including graph construction and CVXPY
compilation for OSQP and Clarabel. Dataset preparation, one warm-up per solver,
and independent duality gap checks are outside the timer. All fits use one
thread. The gap is divided by the null-model loss.
