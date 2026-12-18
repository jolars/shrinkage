//! Working-set checks for one fixed objective.

use crate::Termination;

pub(super) const COORDINATE_PROGRESS_FRACTION: f64 = 0.3;

pub(super) struct Limits {
    pub iterations: usize,
    pub tolerance: f64,
    pub stationarity: f64,
}

pub(super) struct Check<T> {
    pub value: f64,
    pub stationarity: f64,
    pub diagnostics: T,
}

#[derive(Clone, Copy)]
pub(super) struct CheckContext {
    pub iteration: usize,
    pub expand: bool,
    pub stalled: bool,
    pub termination: Option<Termination>,
}

pub(super) struct Outcome<T> {
    pub iteration: usize,
    pub termination: Termination,
    pub check: Check<T>,
}

pub(super) trait Kernel {
    type Error;
    type Diagnostics;

    /// Portion of the last wider check's violation allowed on the working set.
    const RESTRICTED_PROGRESS_FRACTION: f64 = 0.1;

    fn initial_check(&mut self) -> Result<bool, Self::Error> {
        Ok(true)
    }

    fn check_full(&mut self, iteration: usize) -> Result<Check<Self::Diagnostics>, Self::Error>;

    /// Apply screening and working-set changes from a full check. Return true
    /// to request a discovery check after the first update.
    fn update_set(
        &mut self,
        check: &Check<Self::Diagnostics>,
        context: CheckContext,
    ) -> Result<bool, Self::Error>;

    /// Perform one solver update and report whether it changed the iterate.
    fn advance(&mut self, iteration: usize) -> Result<bool, Self::Error>;

    fn check_working(
        &mut self,
        _iteration: usize,
        _moved: bool,
    ) -> Result<Option<f64>, Self::Error> {
        Ok(None)
    }

    /// Admit violations among the strong candidates, if a smaller check is useful.
    fn expand_strong(&mut self, _iteration: usize) -> Result<Option<f64>, Self::Error> {
        Ok(None)
    }

    fn full_check_due(&self, _iteration: usize, _moved: bool) -> bool {
        false
    }

    /// Check progress with information that suffices to continue the search.
    fn check_intermediate(
        &mut self,
        _iteration: usize,
        _tolerance: f64,
    ) -> Option<Check<Self::Diagnostics>> {
        None
    }

    fn budget_exhausted(&self) -> bool {
        false
    }
}

pub(super) fn solve<K: Kernel>(
    kernel: &mut K,
    limits: Limits,
) -> Result<Outcome<K::Diagnostics>, K::Error> {
    let mut request_check = kernel.initial_check()?;
    let mut restricted_done = false;
    let mut moved = false;
    let mut moved_step = true;
    let mut discover = false;
    let mut target = limits.stationarity;

    for iteration in 0..=limits.iterations {
        let exhausted = iteration == limits.iterations || kernel.budget_exhausted();
        let mut check_full =
            request_check || exhausted || kernel.full_check_due(iteration, moved_step);
        if request_check && restricted_done && moved && !exhausted {
            if let Some(stationarity) = kernel.expand_strong(iteration)? {
                target = limits
                    .stationarity
                    .max(K::RESTRICTED_PROGRESS_FRACTION * stationarity);
                moved = false;
                check_full = false;
            }
        }
        if check_full {
            let intermediate = if exhausted || !moved_step {
                None
            } else {
                kernel.check_intermediate(iteration, limits.tolerance)
            };
            let (check, termination) = match intermediate {
                Some(check) => (check, None),
                None => {
                    let check = kernel.check_full(iteration)?;
                    let termination = if check.value <= limits.tolerance {
                        Some(Termination::Converged)
                    } else if exhausted {
                        Some(Termination::IterationLimit)
                    } else {
                        None
                    };
                    (check, termination)
                }
            };
            let stalled = iteration > 0 && !moved;
            discover = kernel.update_set(
                &check,
                CheckContext {
                    iteration,
                    expand: restricted_done || stalled,
                    stalled,
                    termination,
                },
            )?;
            if let Some(termination) = termination {
                return Ok(Outcome {
                    iteration,
                    termination,
                    check,
                });
            }
            target = limits
                .stationarity
                .max(K::RESTRICTED_PROGRESS_FRACTION * check.stationarity);
            moved = false;
        }

        moved_step = kernel.advance(iteration)?;
        moved |= moved_step;
        let local = kernel.check_working(iteration + 1, moved_step)?;
        restricted_done = local.is_some_and(|value| value <= target);
        request_check =
            restricted_done || (local.is_some() && !moved) || (iteration == 0 && discover);
    }
    unreachable!("the iteration budget always triggers a full check")
}
