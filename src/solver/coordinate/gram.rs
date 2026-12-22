use std::sync::Arc;
#[cfg(feature = "parallel")]
use std::sync::OnceLock;

use lazymatrix::{LazyMatrix, RawColumns};

use super::ColumnSummary;
use crate::solver::gram::{CrossProducts, GramKernel};

const REFRESH_INTERVAL: usize = 128;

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
        self.last_refresh = iteration;
    }

    pub(super) fn refresh(
        &mut self,
        coefficients: &[f64],
        intercept: f64,
        iteration: usize,
    ) -> Option<()> {
        let anchor = self.anchor.as_ref()?;
        if iteration - self.last_refresh < REFRESH_INTERVAL {
            return Some(());
        }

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
                for (correlation, &product) in
                    self.correlations.iter_mut().zip(self.products.row(j))
                {
                    *correlation -= change * product;
                }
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
        for (correlation, &product) in self.correlations.iter_mut().zip(products) {
            *correlation -= delta * product;
        }
    }

    // The estimate can guide the working set. Certification uses the rows.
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
