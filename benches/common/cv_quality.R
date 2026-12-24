path_quality <- function(coefficients, lambdas, x, y, family) {
  # Recompute the objective and L1 optimality residual on the training scale.
  z <- sweep(x, 2, colMeans(x))
  scales <- sqrt(colMeans(z^2))
  z <- sweep(z, 2, scales, "/")
  stopifnot(nrow(coefficients) == ncol(x) + 1L, ncol(coefficients) == length(lambdas))
  vapply(seq_along(lambdas), function(i) {
    lambda <- lambdas[i]
    slopes <- coefficients[-1, i]
    beta <- slopes * scales
    eta <- drop(x %*% slopes) + coefficients[1, i]
    if (family == "gaussian") {
      residual <- eta - y
      loss <- mean(residual^2) / 2
    } else {
      residual <- plogis(eta) - y
      loss <- mean(pmax(eta, 0) - y * eta + log1p(exp(-abs(eta))))
    }
    gradient <- drop(crossprod(z, residual)) / length(y)
    violation <- ifelse(beta == 0, pmax(abs(gradient) - lambda, 0),
                        abs(gradient + lambda * sign(beta)))
    objective <- loss + lambda * sum(abs(beta))
    # Balance the intercept constraint by shrinking the larger sign group.
    # This also keeps binomial dual probabilities in [0, 1].
    positive <- pmax(residual, 0)
    negative <- pmax(-residual, 0)
    mass <- min(sum(positive), sum(negative))
    u <- if (mass > 0) {
      positive * (mass / sum(positive)) - negative * (mass / sum(negative))
    } else {
      numeric(length(y))
    }
    norm <- max(abs(crossprod(z, u))) / length(y)
    if (norm > lambda) u <- u * (lambda / norm)
    dual <- if (family == "gaussian") {
      -mean(u * y + u^2 / 2)
    } else {
      prob <- y + u
      stopifnot(all(prob >= 0 & prob <= 1))
      inside <- prob > 0 & prob < 1
      q <- prob[inside]
      -sum(q * log(q) + (1 - q) * log1p(-q)) / length(y)
    }
    gap <- objective - dual
    stopifnot(abs(mean(u)) < 1e-12, gap >= -1e-10)
    c(objective = objective, kkt = max(abs(mean(residual)), violation), gap = gap)
  }, numeric(3))
}
