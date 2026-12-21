//! CPU limits and thread selection shared by the R and Python bindings.

use std::{env, num::NonZeroUsize};

/// Resolve the worker budget before [`super::Execution`] applies workload limits.
/// An explicit request overrides `SHRINKAGE_NUM_THREADS`. With neither set,
/// use half the available CPUs, rounded down and clamped to 1–8. A positive
/// `OMP_THREAD_LIMIT` and the optional host limit restrict the available CPU
/// count for both automatic and explicit requests.
///
/// # Errors
/// Returns an error if the selected environment budget is not a positive integer.
pub fn thread_budget(
    requested: Option<NonZeroUsize>,
    host_limit: Option<NonZeroUsize>,
) -> Result<NonZeroUsize, &'static str> {
    let available = std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
    let omp = env::var("OMP_THREAD_LIMIT")
        .ok()
        .and_then(|s| s.trim().parse().ok());
    resolve(available, host_limit, omp, requested, || {
        env::var_os("SHRINKAGE_NUM_THREADS")
    })
}

fn resolve(
    available: NonZeroUsize,
    host_limit: Option<NonZeroUsize>,
    omp: Option<NonZeroUsize>,
    requested: Option<NonZeroUsize>,
    configured: impl FnOnce() -> Option<std::ffi::OsString>,
) -> Result<NonZeroUsize, &'static str> {
    let limit = host_limit
        .into_iter()
        .chain(omp)
        .fold(available, NonZeroUsize::min);
    let threads = if let Some(n) = requested {
        n
    } else if let Some(value) = configured() {
        value
            .to_str()
            .and_then(|s| s.parse().ok())
            .ok_or("SHRINKAGE_NUM_THREADS must be a positive integer")?
    } else {
        NonZeroUsize::new((limit.get() / 2).clamp(1, 8)).unwrap()
    };
    Ok(threads.min(limit))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budgets_follow_cpu_limits_and_precedence() {
        for (cpus, host, omp, explicit, setting, expected) in [
            (1, 0, 0, 0, None, 1),
            (7, 0, 0, 0, None, 3),
            (32, 0, 0, 0, None, 8),
            (32, 2, 0, 0, None, 1),
            (32, 2, 0, 4, None, 2),
            (32, 2, 1, 0, Some("8"), 1),
            (32, 0, 6, 0, None, 3),
            (32, 0, 6, 10, Some("2"), 6),
            (32, 0, 0, 0, Some("12"), 12),
            (3, 0, 0, 0, Some("8"), 3),
            (3, 0, 0, 12, Some("invalid"), 3),
        ] {
            let nz = NonZeroUsize::new;
            let actual = resolve(nz(cpus).unwrap(), nz(host), nz(omp), nz(explicit), || {
                setting.map(Into::into)
            })
            .unwrap();
            assert_eq!(actual.get(), expected);
        }
    }

    #[test]
    fn invalid_environment_budgets_are_rejected() {
        for value in ["", "0", "-2", "1.5", "NaN"] {
            assert!(resolve(NonZeroUsize::MIN, None, None, None, || Some(value.into())).is_err());
        }
    }
}
