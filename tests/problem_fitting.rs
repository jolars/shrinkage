//! Default and explicitly configured solvers share the typed fitting API.

#[allow(dead_code)]
#[path = "common/matrix.rs"]
mod matrix;

use matrix::Matrix;
use shrinkage::{
    Automatic, Binomial, CoordinateDescent, CoordinatePenalty, Explicit, FitError, Gaussian, Irls,
    IrlsFit, L1, LassoFit, PathOptions, PathPenalty, Penalty, PenaltyMaximum, Problem, Ridge,
};

#[test]
fn gaussian_lasso_uses_the_same_default_for_single_and_path_fits() {
    let x = Matrix::from_rows(&[&[-1.0], &[0.0], &[1.0]]);
    let problem = Problem::new(&x, Gaussian::new(&[-2.0, 0.0, 2.0]));
    let penalty = L1::new(0.25);
    let solver = CoordinateDescent::new();
    let configured = problem.with_solver(&solver);

    let fit: LassoFit = problem.fit(&penalty).unwrap();
    assert_eq!(
        fit.coefficients(),
        configured.fit(&penalty).unwrap().coefficients()
    );

    let explicit = problem
        .fit_path(Explicit::new(vec![penalty, L1::new(1.0), penalty]))
        .unwrap();
    let strengths: Vec<_> = explicit.penalties().iter().map(L1::lambda).collect();
    assert_eq!(strengths, [0.25, 1.0, 0.25]);

    let options = PathOptions::new().nlambda(3).early_stopping(false);
    let automatic = problem.fit_path(Automatic::new(penalty, options)).unwrap();
    let configured = configured
        .fit_path(Automatic::new(penalty, options))
        .unwrap();
    assert_eq!(automatic.lambdas(), configured.lambdas());
    assert_eq!(automatic.maximum_penalty(), configured.maximum_penalty());
    assert_eq!(
        automatic.maximum_penalty(),
        Some(problem.maximum_penalty(&penalty).unwrap())
    );
    for (a, b) in automatic.fits().iter().zip(configured.fits()) {
        assert_eq!(a.coefficients(), b.coefficients());
    }
}

#[test]
fn binomial_ridge_defaults_to_irls_and_can_override_the_solver() {
    let x = Matrix::from_rows(&[&[-1.0], &[0.0], &[1.0], &[2.0]]);
    let problem = Problem::new(&x, Binomial::new(&[0.0, 0.0, 1.0, 1.0]));
    let penalty = Ridge::new(0.2);

    let fit: IrlsFit = problem.fit(&penalty).unwrap();
    let proximal = problem
        .with_solver(&shrinkage::ProximalGradient::<Vec<f64>>::new().tolerance(1e-8))
        .fit(&penalty)
        .unwrap();
    assert!((fit.coefficients()[0] - proximal.coefficients()[0]).abs() < 1e-5);
}

struct CoordinateOnly(Ridge);

impl Penalty for CoordinateOnly {
    type Error = FitError;

    fn value(&self, coefficients: &[f64]) -> Result<f64, FitError> {
        self.0.value(coefficients)
    }
}

impl CoordinatePenalty for CoordinateOnly {
    fn minimize_coordinate(&self, j: usize, linear: f64, curvature: f64) -> Result<f64, FitError> {
        self.0.minimize_coordinate(j, linear, curvature)
    }

    fn coordinate_violation(&self, j: usize, value: f64, gradient: f64) -> Result<f64, FitError> {
        self.0.coordinate_violation(j, value, gradient)
    }
}

struct RidgeTemplate;

impl PathPenalty for RidgeTemplate {
    type AtStrength = CoordinateOnly;

    fn maximum_penalty(&self, gradient: &[f64]) -> Result<PenaltyMaximum, FitError> {
        Ridge::new(0.0).maximum_penalty(gradient)
    }

    fn path_anchor(&self, gradient: &[f64]) -> Result<f64, FitError> {
        Ridge::new(0.0).path_anchor(gradient)
    }

    fn at_strength(&self, lambda: f64) -> Result<CoordinateOnly, FitError> {
        Ridge::new(0.0).at_strength(lambda).map(CoordinateOnly)
    }
}

#[test]
fn irls_accepts_a_template_that_generates_coordinate_only_penalties() {
    let x = Matrix::from_rows(&[&[-1.0], &[0.0], &[1.0]]);
    let problem = Problem::new(&x, Gaussian::new(&[-2.0, 0.0, 2.0]));
    let solver = Irls::new();
    let configured = problem.with_solver(&solver);
    let options = PathOptions::new().nlambda(3).early_stopping(false);
    let automatic = configured
        .fit_path(Automatic::new(RidgeTemplate, options))
        .unwrap();
    let explicit = configured
        .fit_path(Explicit::new(
            automatic
                .lambdas()
                .unwrap()
                .iter()
                .map(|&lambda| CoordinateOnly(Ridge::new(lambda)))
                .collect(),
        ))
        .unwrap();
    assert_eq!(automatic.maximum_penalty(), Some(PenaltyMaximum::Unbounded));
    for (a, b) in automatic.fits().iter().zip(explicit.fits()) {
        assert_eq!(a.coefficients(), b.coefficients());
    }
}
