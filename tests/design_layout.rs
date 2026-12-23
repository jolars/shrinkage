//! Storage preferences used by language bindings.

use shrinkage::{
    CoordinateDescent, DesignLayout, HybridCoordinateDescent, Irls, Lasso, ProximalGradient,
};

#[test]
fn coordinate_solvers_prefer_contiguous_columns() {
    assert!(CoordinateDescent::new().prefers_column_major(4, 2));
    assert!(Irls::new().prefers_column_major(4, 2));
    assert!(HybridCoordinateDescent::<Vec<f64>>::new().prefers_column_major(4, 2));
    assert!(Lasso::new(0.1).prefers_column_major(4, 2));
}

#[test]
fn only_full_proximal_products_allow_row_major_tall_designs() {
    let solver = ProximalGradient::<Vec<f64>>::new();
    assert!(solver.prefers_column_major(4, 2));
    assert!(solver.clone().screening(false).prefers_column_major(4, 2));
    assert!(
        solver
            .clone()
            .working_sets(false)
            .prefers_column_major(4, 2)
    );
    let full = solver.screening(false).working_sets(false);
    assert!(!full.prefers_column_major(4, 2));
    assert!(full.prefers_column_major(3, 5));
    assert!(full.prefers_column_major(3, 3));
}
