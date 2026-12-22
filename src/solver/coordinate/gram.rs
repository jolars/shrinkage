use std::sync::Arc;
#[cfg(feature = "parallel")]
use std::sync::OnceLock;

use lazymatrix::{LazyMatrix, RawColumns};

use super::{ColumnSummary, Diagnostics, coordinate_violation};
use crate::solver::gram::{CrossProducts, GramKernel};

const REFRESH_INTERVAL: usize = 128;
const MAX_CACHED_CHECKS: usize = 16;

#[derive(Clone)]
pub(super) struct PendingGram {
    remaining_visits: usize,
    // Forks can reach their first sweep at different path points. Share the
    // build result, including an ineligible design, across their workspaces.
    #[cfg(feature = "parallel")]
    products: Arc<OnceLock<Option<Arc<CrossProducts>>>>,
}

impl PendingGram {
    pub(super) fn new(remaining_visits: usize) -> Self {
        Self {
            remaining_visits,
            #[cfg(feature = "parallel")]
            products: Arc::default(),
        }
    }

    pub(super) fn automatic(rows: usize, columns: usize, points: usize) -> Option<Self> {
        // Limit the automatic cache to 16 MiB per design, including an intercept.
        const MAX_BYTES: usize = 16 * 1024 * 1024;
        let size = columns.checked_add(1)?;
        if points < 8
            || columns == 0
            || columns >= rows
            || size.checked_mul(size)? > MAX_BYTES / size_of::<f64>()
        {
            return None;
        }

        // Building the triangle costs p(p+1)/2 column dots. A cached visit
        // touches p entries instead of n. Start immediately if a single
        // sweep per path point would repay the build. Otherwise wait for
        // evidence of more work before committing to the cache.
        let dots = columns * size / 2;
        let visits = (dots as f64 * rows as f64 / (rows - columns) as f64).ceil() as usize;
        let extra = visits.div_ceil(points).saturating_sub(columns);
        Some(Self::new(extra))
    }

    pub(super) fn ready(&self) -> bool {
        #[cfg(feature = "parallel")]
        if self.products.get().is_some() {
            return true;
        }
        self.remaining_visits == 0
    }

    pub(super) fn account_for_gap_checks(&mut self, columns: usize, points: usize) {
        // A warm start and its final certificate usually cost two full
        // scans of p columns. Estimate native Gram construction at half
        // the cost of the p(p+1)/2 individual column dots.
        if (columns + 1).div_ceil(4) <= points.saturating_mul(2) {
            self.remaining_visits = 0;
        }
    }

    pub(super) fn record_visits(&mut self, visits: usize) {
        self.remaining_visits = self.remaining_visits.saturating_sub(visits);
    }

    fn get_or_build(
        &self,
        build: impl FnOnce() -> Option<CrossProducts>,
    ) -> Option<Arc<CrossProducts>> {
        #[cfg(feature = "parallel")]
        {
            self.products.get_or_init(|| build().map(Arc::new)).clone()
        }
        #[cfg(not(feature = "parallel"))]
        {
            build().map(Arc::new)
        }
    }
}

pub(super) struct Gram {
    // The full symmetric matrix makes every coordinate update contiguous.
    // Parallel path workspaces share these design-only entries.
    products: Arc<CrossProducts>,
    pub(super) correlations: Vec<f64>,
    loss: f64,
    anchor: Option<Anchor>,
    last_refresh: usize,
    cached_checks: usize,
}

struct Anchor {
    parameters: Vec<f64>,
    correlations: Vec<f64>,
    loss: f64,
}

impl Gram {
    pub(super) fn new<M: RawColumns<f64>>(
        pending: &PendingGram,
        matrix: &LazyMatrix<M>,
        summaries: &[ColumnSummary],
        fit_intercept: bool,
        kernel: Option<GramKernel<M>>,
    ) -> Option<Self> {
        let products = pending.get_or_build(|| {
            CrossProducts::new(matrix, None, fit_intercept, kernel, |j| {
                let summary = &summaries[j];
                (summary.sum, summary.norm_squared)
            })
        })?;
        let correlations = vec![0.0; products.size()];
        Some(Self {
            products,
            correlations,
            loss: 0.0,
            anchor: None,
            last_refresh: 0,
            cached_checks: 0,
        })
    }

    #[cfg(feature = "parallel")]
    pub(super) fn fork(&self) -> Self {
        Self {
            products: Arc::clone(&self.products),
            correlations: vec![0.0; self.correlations.len()],
            loss: 0.0,
            anchor: None,
            last_refresh: 0,
            cached_checks: 0,
        }
    }

    pub(super) fn begin_point(&mut self) {
        self.last_refresh = 0;
    }

    #[cfg(feature = "parallel")]
    pub(super) fn discard_anchor(&mut self) {
        self.anchor = None;
    }

    pub(super) fn reanchor(
        &mut self,
        coefficients: &[f64],
        intercept: f64,
        correlations: &[f64],
        residual_mean: Option<f64>,
        loss: f64,
        iteration: usize,
    ) {
        let p = correlations.len();
        let size = self.correlations.len();
        let anchor = self.anchor.get_or_insert_with(|| Anchor {
            parameters: vec![0.0; size],
            correlations: vec![0.0; size],
            loss,
        });
        anchor.parameters[..p].copy_from_slice(coefficients);
        self.correlations[..correlations.len()].copy_from_slice(correlations);
        if let Some(mean) = residual_mean {
            anchor.parameters[p] = intercept;
            self.correlations[p] = mean;
        }
        anchor.correlations.copy_from_slice(&self.correlations);
        anchor.loss = loss;
        self.loss = loss;
        self.cached_checks = 0;
        self.last_refresh = iteration;
    }

    pub(super) fn refresh(
        &mut self,
        coefficients: &[f64],
        intercept: f64,
        iteration: usize,
    ) -> Option<()> {
        if iteration - self.last_refresh < REFRESH_INTERVAL {
            return self.anchor.as_ref().map(|_| ());
        }
        self.recompute(coefficients, intercept, iteration)
    }

    fn recompute(&mut self, coefficients: &[f64], intercept: f64, iteration: usize) -> Option<()> {
        let anchor = self.anchor.as_ref()?;

        // Recompute from the last row certificate using the change in the
        // parameters. This avoids accumulating sweep error or subtracting the
        // full fitted loss from the null loss near an exact fit.
        let changes = || {
            coefficients
                .iter()
                .copied()
                .chain((coefficients.len() < anchor.parameters.len()).then_some(intercept))
                .zip(&anchor.parameters)
                .map(|(value, &base)| value - base)
        };
        self.correlations.copy_from_slice(&anchor.correlations);
        for (j, change) in changes().enumerate() {
            if change != 0.0 {
                subtract_row(&mut self.correlations, self.products.row(j), change);
            }
        }
        self.loss = anchor.loss;
        for ((change, &before), &after) in
            changes().zip(&anchor.correlations).zip(&self.correlations)
        {
            self.loss -= change * (0.5 * before + 0.5 * after);
        }
        self.last_refresh = iteration;
        Some(())
    }

    pub(super) fn subtract(&mut self, j: usize, delta: f64) {
        let products = self.products.row(j);
        self.loss += delta * (0.5 * delta * products[j] - self.correlations[j]);
        subtract_row(&mut self.correlations, products, delta);
    }

    // Reconstruct from the last row check before accepting a point. Sweep
    // updates alone can accumulate drift, especially over a long warm path.
    pub(super) fn certificate(
        &mut self,
        beta: &[f64],
        lambda: f64,
        reference_loss: f64,
        rows: usize,
        tolerance: f64,
        iteration: usize,
    ) -> Option<(Diagnostics, f64)> {
        if self.cached_checks >= MAX_CACHED_CHECKS || lambda <= 0.0 || !reference_loss.is_normal() {
            return None;
        }
        self.recompute(beta, 0.0, iteration)?;
        let anchor = self.anchor.as_ref()?;
        let mut maximum = 0.0_f64;
        let mut kkt = 0.0_f64;
        let mut max_rms = 0.0_f64;
        let mut magnitude = (2.0 * reference_loss).sqrt();
        let mut norm = 0.0;
        for (j, (&b, &c)) in beta.iter().zip(&self.correlations).enumerate() {
            let rms = self.products.row(j)[j].sqrt();
            // Zero columns contribute neither a correlation nor a loss change.
            if rms == 0.0 && b == 0.0 && anchor.parameters[j] == 0.0 && c == 0.0 {
                continue;
            }
            if !c.is_finite() || !rms.is_normal() {
                return None;
            }
            maximum = maximum.max(c.abs());
            kkt = kkt.max(coordinate_violation(b, c, lambda));
            norm += b.abs();
            max_rms = max_rms.max(rms);
            magnitude += rms * (anchor.parameters[j].abs() + (b - anchor.parameters[j]).abs());
        }

        // Cauchy-Schwarz bounds the size of the dot products by the
        // column RMS times the residual scale before cancellation. Allow
        // for both the n-term row reductions and the p-term Gram update.
        let rounding = 8.0 * f64::EPSILON * (rows as f64 + beta.len() as f64);
        let uncertainty = rounding * magnitude * magnitude;
        let margin = rounding * magnitude * max_rms;
        if !margin.is_normal() || !self.loss.is_finite() || self.loss <= uncertainty {
            return None;
        }
        let scale = (lambda / (maximum + margin)).min(1.0);
        if !(scale / rows as f64).is_normal() {
            return None;
        }
        let objective = self.loss + lambda * norm;
        // For theta = scale * r / n, y' r / n = 2 F + beta' (X' r / n).
        // Evaluate P - D in its nonnegative Fenchel form near convergence.
        let mut gap = (1.0 - scale).powi(2) * self.loss;
        for (&b, &c) in beta.iter().zip(&self.correlations) {
            gap += (lambda * b.abs() - b * (scale * c)).max(0.0);
        }
        if !objective.is_finite() || !gap.is_finite() || gap + uncertainty >= tolerance {
            return None;
        }
        self.cached_checks += 1;
        Some((
            Diagnostics {
                objective,
                residual_loss: self.loss,
                kkt_violation: kkt,
                dual_objective: objective - gap,
                duality_gap: gap,
            },
            scale,
        ))
    }

    // This inexpensive estimate only guides working-set updates.
    pub(super) fn estimate_gap(&self, beta: &[f64], lambda: f64) -> Option<f64> {
        let p = beta.len();
        let mean = self.correlations.get(p).copied().unwrap_or(0.0);
        let intercept_loss = 0.5 * mean * mean;
        let centered_loss = self.loss - intercept_loss;
        if !centered_loss.is_finite() || centered_loss < 0.0 {
            return None;
        }
        let correlations = || {
            self.correlations[..p]
                .iter()
                .enumerate()
                .map(|(j, &correlation)| {
                    if self.correlations.len() > p {
                        correlation - mean * self.products.row(p)[j]
                    } else {
                        correlation
                    }
                })
        };
        let maximum = correlations().try_fold(0.0_f64, |maximum, correlation| {
            correlation
                .is_finite()
                .then(|| maximum.max(correlation.abs()))
        })?;
        let scale = (lambda / maximum).min(1.0);
        let slack: f64 =
            beta.iter()
                .zip(correlations())
                .try_fold(0.0, |sum, (&coefficient, correlation)| {
                    let slack = lambda * coefficient.abs() - scale * correlation * coefficient;
                    slack.is_finite().then(|| sum + slack.max(0.0))
                })?;
        let gap = (1.0 - scale).powi(2) * centered_loss + intercept_loss + slack;
        gap.is_finite().then_some(gap)
    }
}

// Reuse LazyMatrix's runtime-dispatched contiguous update without copying
// the cached row. Short rows stay in the inlined loop.
#[inline]
fn subtract_row(correlations: &mut [f64], row: &[f64], delta: f64) {
    #[cfg(feature = "faer_v0_24")]
    if row.len() >= 64 {
        use lazymatrix::RawColumn;
        faer::ColRef::from_slice(row).affine_add_to(-delta, 0.0, correlations);
        return;
    }
    for (correlation, &product) in correlations.iter_mut().zip(row) {
        *correlation -= delta * product;
    }
}

#[cfg(all(test, feature = "faer_v0_24"))]
mod tests {
    use crate::solver::coordinate::{Workspace, solve_with_workspace};
    use crate::{CoordinateDescent, Gaussian, L1, path::PathPoint};
    use lazymatrix::LazyMatrix;

    #[test]
    fn gram_certificate_reuses_the_row_anchor_and_returns_a_feasible_dual() {
        let n = 256;
        let x = faer::Mat::from_fn(n, 3, |i, j| {
            if j == 2 {
                0.0
            } else if i & (1 << j) == 0 {
                1.0
            } else {
                -1.0
            }
        });
        let y: Vec<_> = (0..n).map(|i| x[(i, 0)] - 0.5 * x[(i, 1)]).collect();
        let datafit = Gaussian::new(&y).fit_intercept(false);
        let matrix = LazyMatrix::from_column_parts(&x, None, None);
        let solver = CoordinateDescent::new().precompute_gram(true);
        let mut work = Workspace::new(&matrix, datafit, &solver, 50).unwrap();
        let fit = solve_with_workspace(
            &matrix,
            None,
            datafit,
            PathPoint::single(&L1::new(0.1)),
            &solver,
            &mut work,
        )
        .unwrap();
        let anchor = work.gram.as_ref().unwrap().anchor.as_ref().unwrap();
        assert_eq!(anchor.parameters, [0.0; 3]);
        assert!(fit.kkt_violation < 1e-12);
        for j in 0..3 {
            let dot: f64 = (0..n).map(|i| x[(i, j)] * fit.dual_certificate[i]).sum();
            assert!(dot.abs() <= 0.1);
        }
        let dual: f64 = y
            .iter()
            .zip(&fit.dual_certificate)
            .map(|(y, theta)| theta * (y - 0.5 * n as f64 * theta))
            .sum();
        assert!((dual - fit.dual_objective).abs() < 1e-13);
        assert!((fit.objective - dual - fit.duality_gap).abs() < 1e-13);
        assert!(fit.duality_gap <= fit.stopping_threshold);
    }

    #[test]
    fn gram_certification_refreshes_periodically_and_falls_back_near_exact_fits() {
        let x = faer::Mat::from_fn(128, 1, |i, _| if i % 2 == 0 { 1.0 } else { -1.0 });
        let y: Vec<_> = (0..128).map(|i| x[(i, 0)]).collect();
        let datafit = Gaussian::new(&y).fit_intercept(false);
        let matrix = LazyMatrix::from_column_parts(&x, None, None);
        let solver = CoordinateDescent::new().precompute_gram(true);
        let mut work = Workspace::new(&matrix, datafit, &solver, 50).unwrap();
        let mut solve = |lambda| {
            let fit = solve_with_workspace(
                &matrix,
                None,
                datafit,
                PathPoint::single(&L1::new(lambda)),
                &solver,
                &mut work,
            )
            .unwrap();
            assert!(fit.duality_gap <= fit.stopping_threshold);
            assert!((fit.coefficients[0] - (1.0 - lambda)).abs() < 1e-12);
            work.gram.as_ref().unwrap().cached_checks
        };
        for i in 1..=super::MAX_CACHED_CHECKS {
            assert_eq!(solve(0.5 - i as f64 * 0.01), i);
        }
        assert_eq!(solve(0.2), 0);
        assert_eq!(solve(0.1), 1);
        assert_eq!(solve(1e-10), 0);
    }
}
