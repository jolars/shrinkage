//! Cross-validation uses the same backend statistics and solver products as fitting.

#![cfg(feature = "faer_v0_24")]

#[path = "common/cv_matrix.rs"]
mod matrix;

use std::convert::Infallible;

use shrinkage::lazymatrix::{
    IndexedRowSource, IndexedRows, MatTransposeVecInto, MatVecInto, MatrixShape, RawColumn,
    RawColumns, VectorViewMut,
};
use shrinkage::{
    Binomial, ChainFusedLasso, ClusteredLasso, CrossValidation, FoldAssignments, Gaussian,
    HybridCoordinateDescent, L1, Lasso, Normalization, PathOptions, PenalizedProblem,
    ProximalGradient, ProximalVector, RowSubset, Slope, Termination,
};

const ROWS: [[f64; 3]; 8] = [
    [-2.0, 0.0, 1.0],
    [-1.0, 1.0, 0.0],
    [0.0, 0.0, 2.0],
    [1.0, -1.0, 0.0],
    [2.0, 0.0, 1.0],
    [3.0, 1.0, 0.0],
    [4.0, 0.0, -1.0],
    [0.0, 2.0, 0.0],
];
const Y: [f64; 8] = [-1.0, 0.0, 1.0, 3.0, 2.0, 4.0, 5.0, 1.0];
const BINARY: [f64; 8] = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0];

fn verify<M, V>(x: &M)
where
    M: RowSubset<Error = Infallible>
        + IndexedRowSource<f64>
        + MatVecInto<V>
        + MatTransposeVecInto<V>
        + Sync,
    M::Subset: MatVecInto<V> + MatTransposeVecInto<V>,
    V: ProximalVector + VectorViewMut<f64>,
{
    let reference =
        matrix::Matrix::from_rows(&ROWS.iter().map(|r| r.as_slice()).collect::<Vec<_>>());
    let cv = CrossValidation::new(FoldAssignments::new(vec![0, 1, 2, 0, 1, 2, 0, 1]).unwrap());
    let options = PathOptions::new().nlambda(3).lambda_min_ratio(0.2);
    let native = Lasso::new(1.0)
        .cross_validate_regularization_path(x, &Y, &options, &cv)
        .unwrap();
    let expected = Lasso::new(1.0)
        .cross_validate_regularization_path(&reference, &Y, &options, &cv)
        .unwrap();
    compare(native.mean_scores(), expected.mean_scores());
    #[cfg(feature = "parallel")]
    {
        let parallel = Lasso::new(1.0)
            .cross_validate_regularization_path_parallel(x, &Y, &options, &cv)
            .unwrap();
        assert_eq!(parallel.mean_scores(), native.mean_scores());
        assert_eq!(parallel.selected_index(), native.selected_index());
        assert_eq!(
            parallel.refit_path().lambdas(),
            native.refit_path().lambdas()
        );
    }
    for (a, b) in native.folds().iter().zip(expected.folds()) {
        compare(a.path().lambdas().unwrap(), b.path().lambdas().unwrap());
        compare(a.scores(), b.scores());
    }
    assert!(
        native
            .fit()
            .predict(&matrix::Matrix::empty(0, 3))
            .unwrap()
            .is_empty()
    );
    assert!(x.select_rows(&[1, 0]).is_err());
    assert!(x.select_rows(&[1, 1]).is_err());
    assert!(x.select_rows(&[ROWS.len()]).is_err());
    assert_eq!(x.select_rows(&[]).unwrap().nrows(), 0);
    for rows in [&[][..], &[1][..], &[0, 2, 5, 7][..]] {
        let selected = x.select_rows(rows).unwrap();
        assert_eq!(selected.nrows(), rows.len());
        assert_eq!(selected.ncols(), ROWS[0].len());
        for (j, _) in ROWS[0].iter().enumerate() {
            let mut values = vec![0.0; rows.len()];
            selected
                .raw_column(j)
                .for_each_stored(|i, value| values[i] += value);
            compare(
                &values,
                &rows.iter().map(|&i| ROWS[i][j]).collect::<Vec<_>>(),
            );
        }
    }
    verify_indexed::<M, V>(x);
    for fit_intercept in [false, true] {
        for normalization in [
            shrinkage::Normalization::None,
            shrinkage::Normalization::Standardize,
            shrinkage::Normalization::MinMax,
            shrinkage::Normalization::MaxAbs,
            shrinkage::Normalization::L1,
            shrinkage::Normalization::L2,
            shrinkage::Normalization::Custom {
                center: shrinkage::Centering::Median,
                scale: shrinkage::Scaling::QuantileRange {
                    range: shrinkage::QuantileRange::default(),
                    unit_variance: false,
                },
            },
        ] {
            let model = Lasso::new(1.0)
                .fit_intercept(fit_intercept)
                .normalize(normalization)
                .tolerance(1e-9);
            let result = model.cross_validate_path(x, &Y, &[0.3, 0.1], &cv).unwrap();
            for fold in result.folds() {
                let rows = (0..ROWS.len())
                    .filter(|i| !fold.validation_rows().contains(i))
                    .collect::<Vec<_>>();
                let training = x.select_rows(&rows).unwrap();
                let response = rows.iter().map(|&i| Y[i]).collect::<Vec<_>>();
                for (penalty, fit) in fold.path().iter() {
                    let cold = Lasso::new(penalty.lambda())
                        .fit_intercept(fit_intercept)
                        .normalize(normalization)
                        .tolerance(1e-9)
                        .fit(&training, &response)
                        .unwrap();
                    compare(&fit.predict(x).unwrap(), &cold.predict(x).unwrap());
                }
            }
        }
    }
    let native_solver = HybridCoordinateDescent::<V>::new().tolerance(1e-8);
    let reference_solver = HybridCoordinateDescent::<Vec<f64>>::new().tolerance(1e-8);
    macro_rules! check {
        ($family:ident, $response:expr, $penalty:expr) => {{
            let native = PenalizedProblem::new(x, $family::new($response), $penalty)
                .cross_validate_regularization_path_with(&native_solver, &options, &cv)
                .unwrap();
            let expected = PenalizedProblem::new(&reference, $family::new($response), $penalty)
                .cross_validate_regularization_path_with(&reference_solver, &options, &cv)
                .unwrap();
            compare(native.mean_scores(), expected.mean_scores());
            compare(native.fit().coefficients(), expected.fit().coefficients());
        }};
    }
    macro_rules! family {
        ($family:ident, $response:expr) => {
            check!($family, $response, ClusteredLasso::new(1.0, 0.2));
            check!($family, $response, ChainFusedLasso::new(1.0, 0.2));
            check!($family, $response, Slope::new(vec![1.0, 0.6, 0.2]));
        };
    }
    family!(Gaussian, &Y);
    family!(Binomial, &BINARY);
}

fn verify_indexed<M, V>(x: &M)
where
    M: RowSubset<Error = Infallible> + IndexedRowSource<f64>,
    V: ProximalVector + VectorViewMut<f64>,
{
    let rows = [0, 2, 5, 7];
    let selected = IndexedRows::new(x, &rows);
    let owned = x.select_rows(&rows).unwrap();
    let response = rows.iter().map(|&i| Y[i]).collect::<Vec<_>>();
    for intercept in [false, true] {
        for normalization in [
            Normalization::None,
            Normalization::Standardize,
            Normalization::Custom {
                center: shrinkage::Centering::Median,
                scale: shrinkage::Scaling::QuantileRange {
                    range: shrinkage::QuantileRange::default(),
                    unit_variance: false,
                },
            },
        ] {
            let model = Lasso::new(0.1)
                .fit_intercept(intercept)
                .normalize(normalization)
                .tolerance(1e-9);
            let expected = model.fit(&owned, &response).unwrap();
            let actual = model.fit(&selected, &response).unwrap();
            assert_eq!(actual.termination(), Termination::Converged);
            assert_eq!(
                actual.preprocessing().centers(),
                expected.preprocessing().centers()
            );
            compare(actual.coefficients(), expected.coefficients());
            compare(&actual.predict(x).unwrap(), &expected.predict(x).unwrap());
            let proximal = PenalizedProblem::new(
                &selected,
                Gaussian::new(&response).fit_intercept(intercept),
                L1::new(0.1),
            )
            .normalize(normalization)
            .fit_with(&ProximalGradient::<V>::new().tolerance(1e-9))
            .unwrap();
            assert_eq!(proximal.termination(), Termination::Converged);
            compare(&proximal.predict(x).unwrap(), &expected.predict(x).unwrap());
        }
    }
}

fn compare(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (&a, &b) in a.iter().zip(b) {
        assert!(
            (a - b).abs() < 1e-5 * (1.0 + a.abs() + b.abs()),
            "{a} != {b}"
        );
    }
}

#[test]
fn faer_dense_views_and_csc() {
    let dense = faer::Mat::from_fn(8, 3, |i, j| ROWS[i][j]);
    verify::<_, faer::Col<f64>>(&dense);
    verify::<_, faer::Col<f64>>(&dense.as_ref());
    let padded = faer::Mat::from_fn(5, 8, |j, i| match j {
        1..=3 => ROWS[i][j - 1],
        _ => f64::NAN,
    });
    let strided = padded.as_ref().submatrix(1, 0, 3, 8).transpose();
    verify::<_, faer::Col<f64>>(&strided);
    let triplets = ROWS
        .iter()
        .enumerate()
        .flat_map(|(i, row)| {
            row.iter().enumerate().filter_map(move |(j, &value)| {
                (value != 0.0).then_some(faer::sparse::Triplet::new(i, j, value))
            })
        })
        .collect::<Vec<_>>();
    let csc =
        faer::sparse::SparseColMat::<usize, f64>::try_new_from_triplets(8, 3, &triplets).unwrap();
    verify::<_, faer::Col<f64>>(&csc);
    verify::<_, faer::Col<f64>>(&csc.as_ref());
}
