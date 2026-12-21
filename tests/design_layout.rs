//! Storage preparation and reuse across solver families.

#[cfg(feature = "ndarray_v0_17")]
#[test]
fn coordinate_solvers_pack_only_strided_columns() {
    use ndarray::{Axis, array};
    use shrinkage::{
        CoordinateDescent, HybridCoordinateDescent, Irls, Lasso, PrepareDesign, ProximalGradient,
    };

    let rows = array![[1., 2.], [3., 4.], [5., 8.], [7., 6.]];
    let columns = CoordinateDescent::new().prepare_design(&rows);
    assert!(!columns.is_view());
    assert_eq!(columns, rows);
    assert_eq!(columns.strides(), &[1, 4]);
    assert!(Irls::new().prepare_design(&columns).is_view());
    let mut reversed = rows.view();
    reversed.invert_axis(Axis(0));
    let packed = HybridCoordinateDescent::<Vec<f64>>::new().prepare_design(&reversed);
    assert_eq!(packed, reversed);
    assert_eq!(packed.strides()[0], 1);
    let solver = ProximalGradient::<Vec<f64>>::new();
    assert!(!solver.prepare_design(&rows).is_view());
    assert!(
        !solver
            .clone()
            .screening(false)
            .prepare_design(&rows)
            .is_view()
    );
    assert!(
        !solver
            .clone()
            .working_sets(false)
            .prepare_design(&rows)
            .is_view()
    );
    let full = solver.screening(false).working_sets(false);
    assert!(full.prepare_design(&rows).is_view());
    let wide = ndarray::Array2::zeros((3, 5));
    assert!(!full.prepare_design(&wide).is_view());

    let model = Lasso::new(0.1);
    let y = [2., 4., 3., 6.];
    let path = model.fit_path(&columns, &y, &[0.2, 0.1]).unwrap();
    let reference = model.fit_path(&rows, &y, &[0.2, 0.1]).unwrap();
    for (a, b) in path.fits().iter().zip(reference.fits()) {
        assert!((a.objective() - b.objective()).abs() < 1e-10);
    }
}

#[cfg(feature = "sprs_v0_11")]
#[test]
fn coordinate_solvers_reuse_csc_and_convert_csr() {
    use shrinkage::{CoordinateDescent, Irls, Lasso, PrepareDesign, ProximalGradient};
    let rows = sprs::CsMat::new((3, 2), vec![0, 1, 1, 2], vec![1, 0], vec![2., 3.]);
    let columns = CoordinateDescent::new().prepare_design(rows.clone());
    assert_eq!(columns.as_inner(), &rows.to_csc());
    let data = columns.as_inner().data().as_ptr();
    let reused = Irls::new().prepare_design(columns.into_inner());
    assert_eq!(data, reused.as_inner().data().as_ptr());
    let fit = Lasso::new(0.1).fit(&reused, &[1., 2., 3.]).unwrap();
    assert_eq!(fit.termination(), shrinkage::Termination::Converged);
    let solver = ProximalGradient::<Vec<f64>>::new();
    let prepared = solver.prepare_design(rows);
    let problem = shrinkage::PenalizedProblem::new(
        &prepared,
        shrinkage::Gaussian::new(&[1., 2., 3.]),
        shrinkage::Ridge::new(0.1),
    );
    let fit = problem.fit_with(&solver).unwrap();
    assert_eq!(fit.termination(), shrinkage::Termination::Converged);
}
