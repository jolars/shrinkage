//! Paired timings for scoped Rayon pools and repeated Gaussian lasso fits.

use std::{hint::black_box, num::NonZeroUsize, time::Instant};

use faer::Mat;
use shrinkage::{Lasso, Normalization, parallel::Execution};

#[path = "common/lasso.rs"]
mod accuracy;

fn measure(
    threads: NonZeroUsize,
    n: usize,
    p: usize,
    case: &str,
    batch: usize,
    work: impl Fn(&Execution<'_>),
) {
    let run = |reuse| {
        if reuse {
            Execution::with_pool(Some(threads), n * p, p, None, |execution| {
                work(execution);
                let start = Instant::now();
                for _ in 0..batch {
                    work(execution);
                }
                start.elapsed()
            })
            .unwrap()
        } else {
            let start = Instant::now();
            for _ in 0..batch {
                Execution::with_pool(Some(threads), n * p, p, None, &work).unwrap();
            }
            start.elapsed()
        }
    };
    for repeat in 0..11 {
        let mut times = [0.0; 2];
        for reuse in [repeat % 2 == 0, repeat % 2 != 0] {
            times[usize::from(reuse)] = run(reuse).as_secs_f64() * 1e6 / batch as f64;
        }
        let [fresh, reused] = times;
        println!(
            "{threads},{n},{p},{case},{repeat},{fresh:.3},{reused:.3},{:.3}",
            fresh - reused
        );
    }
}

fn main() {
    println!("threads,rows,features,case,repeat,fresh_us,reused_us,delta_us");
    let cpus = std::thread::available_parallelism().unwrap().get();
    for workers in [1, 2, 4, 8].into_iter().filter(|&t| t <= cpus) {
        let threads = NonZeroUsize::new(workers).unwrap();
        measure(threads, 2048, 128, "dispatch", 100, |execution| {
            black_box(execution.install(rayon::current_thread_index));
        });
        for (n, p) in [(2048, 128), (8192, 128)] {
            let mut state = 42_u64;
            let x = Mat::from_fn(n, p, |_, _| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                (state >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
            });
            let y: Vec<f64> = (0..n).map(|i| x[(i, 0)] - x[(i, 1)]).collect();
            let lambda = 0.1;
            let model = Lasso::new(lambda)
                .fit_intercept(false)
                .normalize(Normalization::None)
                .tolerance(accuracy::TOLERANCE);
            let fit = |execution: &Execution<'_>| {
                let matrix = execution.matrix(&x);
                execution.install(|| model.fit(&matrix, &y).unwrap())
            };
            Execution::with_pool(Some(threads), n * p, p, None, |execution| {
                assert_eq!(execution.is_parallel(), workers > 1);
                accuracy::verify(&x, &y, lambda, &fit(execution));
            })
            .unwrap();
            measure(threads, n, p, "fit", 10, |execution| {
                let _ = black_box(fit(execution));
            });
        }
    }
}
