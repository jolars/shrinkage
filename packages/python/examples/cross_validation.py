"""Select, refit, and plot automatic and explicit cross-validation paths.

Run with the plotting extra installed. The figure is saved to
``cross_validation.png`` in the current directory.
"""

import matplotlib.pyplot as plt
import numpy as np

from shrinkage import (
    Binomial,
    ChainFusedLasso,
    CrossValidation,
    Gaussian,
    HybridCoordinateDescent,
    PathOptions,
    Problem,
    Slope,
)


def main() -> None:
    rng = np.random.default_rng(71)
    x = rng.normal(size=(90, 4))
    eta = 0.3 + x @ np.array([1.5, 1.5, -1.0, -1.0])
    gaussian = Gaussian(eta + rng.normal(scale=0.8, size=len(x)))
    probabilities = np.exp(-np.logaddexp(0.0, -eta))
    binomial = Binomial(rng.binomial(1, probabilities).astype(np.float64))
    solver = HybridCoordinateDescent()

    slope = Problem(x, gaussian, Slope([1.0, 0.7, 0.3, 0.1]))
    automatic = slope.cross_validate_regularization_path_with(
        solver,
        PathOptions(nlambda=24, lambda_min_ratio=0.01),
        cv=CrossValidation(n_folds=5, seed=71, selection_rule="one_standard_error"),
    )

    # Give the preference order explicitly when both strengths vary.
    chain_penalties = (
        ChainFusedLasso(0.2, 0.2),
        ChainFusedLasso(0.1, 0.08),
        ChainFusedLasso(0.04, 0.1),
        ChainFusedLasso(0.01, 0.02),
    )
    chain = Problem(x, binomial, chain_penalties[0])
    explicit = chain.cross_validate_path_with(
        solver, chain_penalties, cv=CrossValidation(n_folds=5, seed=71, stratified=True)
    )

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, title, result in zip(
        axes,
        ("Gaussian SLOPE", "Binomial chain fused lasso"),
        (automatic, explicit),
        strict=True,
    ):
        result.plot(ax=ax)
        ax.set_title(title)
        print(title, result.penalty, "predictions", result.fit.predict(x[:3]))
    figure.savefig("cross_validation.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
