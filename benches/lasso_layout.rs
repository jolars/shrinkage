//! Paired end-to-end comparisons of Gaussian coordinate descent by ndarray layout.

use std::{hint::black_box, time::Instant};

use ndarray::{Array2, CowArray, Ix2};
use shrinkage::{Lasso, Normalization, PrepareDesign};

#[path = "common/lasso.rs"]
mod accuracy;
use accuracy::{TOLERANCE, verify};

fn main() {
    println!("rows,features,points,layout,repeat,ms");
    for (n, p) in [(128, 16), (4096, 128), (512, 1024)] {
        let mut state = 42_u64;
        let x = Array2::from_shape_fn((n, p), |_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
        });
        let y: Vec<_> = x
            .rows()
            .into_iter()
            .map(|row| row.iter().take(8).sum::<f64>())
            .collect();
        let columns = x.t().as_standard_layout().into_owned().reversed_axes();
        let strengths: Vec<_> = (0..20).map(|i| 0.3 * 0.85_f64.powi(i)).collect();
        for points in [1, 20] {
            let model = Lasso::new(*strengths.last().unwrap())
                .fit_intercept(false)
                .normalize(Normalization::None)
                .tolerance(TOLERANCE);
            let run = |layout, check| {
                let design: CowArray<'_, f64, Ix2> = match layout {
                    "rows" => x.view().into(),
                    "columns" => columns.view().into(),
                    _ => model.prepare_design(&x),
                };
                if points == 1 {
                    let fit = black_box(model.fit(&design, &y).unwrap());
                    if check {
                        verify(&x, &y, *strengths.last().unwrap(), &fit);
                    }
                } else {
                    let path = black_box(model.fit_path(&design, &y, &strengths).unwrap());
                    if check {
                        for (fit, &lambda) in path.fits().iter().zip(&strengths) {
                            verify(&x, &y, lambda, fit);
                        }
                    }
                }
            };
            let mut layouts = ["rows", "columns", "copy"];
            for layout in layouts {
                run(layout, true);
            }
            for repeat in 0..9 {
                layouts.rotate_left(1);
                for layout in layouts {
                    let start = Instant::now();
                    run(layout, false);
                    let ms = start.elapsed().as_secs_f64() * 1000.0;
                    println!("{n},{p},{points},{layout},{repeat},{ms:.6}");
                }
            }
        }
    }
}
