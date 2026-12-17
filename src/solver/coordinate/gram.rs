use std::sync::Arc;
#[cfg(feature = "parallel")]
use std::sync::OnceLock;

use lazymatrix::{LazyMatrix, RawColumns};

use super::ColumnSummary;
use crate::solver::gram::{CrossProducts, GramKernel};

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
            CrossProducts::new(matrix, fit_intercept, kernel, |j| {
                let summary = &summaries[j];
                (summary.sum, summary.norm_squared)
            })
        })?;
        let correlations = vec![0.0; products.size()];
        Some(Self {
            products,
            correlations,
            loss: 0.0,
        })
    }

    #[cfg(feature = "parallel")]
    pub(super) fn fork(&self) -> Self {
        Self {
            products: Arc::clone(&self.products),
            correlations: vec![0.0; self.correlations.len()],
            loss: 0.0,
        }
    }

    pub(super) fn reanchor(&mut self, correlations: &[f64], residual_mean: Option<f64>, loss: f64) {
        self.correlations[..correlations.len()].copy_from_slice(correlations);
        if let Some(mean) = residual_mean {
            self.correlations[correlations.len()] = mean;
        }
        self.loss = loss;
    }

    pub(super) fn subtract(&mut self, j: usize, delta: f64) {
        let products = self.products.row(j);
        self.loss += delta * (0.5 * delta * products[j] - self.correlations[j]);
        for (correlation, &product) in self.correlations.iter_mut().zip(products) {
            *correlation -= delta * product;
        }
    }

    // This estimate only schedules row checks. It is not a certificate and
    // cannot screen features or determine a returned fit's stopping status.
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
