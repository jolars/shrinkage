//! Keep one idle pool per caller. Never hold a cache borrow while running a fit.

use std::{cell::Cell, process, thread};

use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};

thread_local! {
    static IDLE: Cache = const { Cache(Cell::new(None)) };
}

struct Cache(Cell<Option<Workers>>);

impl Drop for Cache {
    fn drop(&mut self) {
        // A child can exit without making a fit. Avoid dropping inherited
        // Rayon state even in that case. Never join from a TLS destructor.
        if let Some(workers) = self.0.take() {
            if workers.pid != process::id() {
                std::mem::forget(workers);
            }
        }
    }
}

struct Workers {
    pid: u32,
    pool: ThreadPool,
    handles: Vec<thread::JoinHandle<()>>,
}

impl Workers {
    fn new(threads: usize) -> Result<Self, ThreadPoolBuildError> {
        let mut handles = Vec::with_capacity(threads);
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .spawn_handler(|worker| {
                handles.push(thread::Builder::new().spawn(move || worker.run())?);
                Ok(())
            })
            .build()?;
        Ok(Self {
            pid: process::id(),
            pool,
            handles,
        })
    }

    fn shutdown(self) {
        // A forked child has no copies of the parent workers. Their inherited
        // Rayon state can contain locked mutexes and must never be touched.
        if self.pid != process::id() {
            std::mem::forget(self);
            return;
        }
        drop(self.pool);
        for handle in self.handles {
            let _ = handle.join();
        }
    }
}

/// Stop and join idle workers cached by the calling thread.
/// Call this before unloading a native extension that uses cached pools.
pub fn clear_thread_pool() {
    if let Some(workers) = IDLE.with(|idle| idle.0.take()) {
        workers.shutdown();
    }
}

pub(super) fn with_pool<T>(
    threads: usize,
    fit: impl FnOnce(&ThreadPool) -> T,
) -> Result<T, ThreadPoolBuildError> {
    let workers = match IDLE.with(|idle| idle.0.take()) {
        Some(idle) if idle.pid == process::id() && idle.pool.current_num_threads() == threads => {
            idle
        }
        other => {
            if let Some(idle) = other {
                idle.shutdown();
            }
            Workers::new(threads)?
        }
    };
    let result = fit(&workers.pool);
    // A nested fit may have returned another pool while this one was busy.
    if let Some(nested) = IDLE.with(|idle| idle.0.replace(Some(workers))) {
        nested.shutdown();
    }
    Ok(result)
}
