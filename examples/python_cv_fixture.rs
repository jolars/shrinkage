//! Generate cross-validation parity fixtures from typed Rust results.

#[allow(dead_code)]
#[path = "common/python.rs"]
mod python;

use ndarray::{Array1, Array2, ShapeBuilder};
use serde_json::{Value, json};
use shrinkage::cross_validation::ValidationFit;
use shrinkage::{
    Binomial, ChainFusedLasso, ClusteredLasso, CrossValidation, CrossValidationFit, FitError,
    FoldAssignments, Gaussian, HybridCoordinateDescent, PathOptions, PenalizedProblem,
    ProximalGradient, SelectionRule, Slope, ValidationMetric,
};

fn snapshot<F: ValidationFit, P>(
    result: &CrossValidationFit<F, P>,
    x: &Array2<f64>,
    record: impl Fn(&P) -> Value,
) -> Result<Value, FitError> {
    Ok(json!({
        "fold_scores": result.folds().iter().map(|fold| fold.scores()).collect::<Vec<_>>(),
        "mean_scores": result.mean_scores(),
        "standard_errors": result.standard_errors(),
        "relative_strengths": result.relative_strengths(),
        "fold_lambdas": result.folds().iter().map(|fold| fold.path().lambdas()).collect::<Vec<_>>(),
        "refit_lambdas": result.refit_path().lambdas(),
        "refit_penalties": result.refit_path().penalties().iter().map(record).collect::<Vec<_>>(),
        "minimum_index": result.minimum_index(),
        "one_standard_error_index": result.one_standard_error_index(),
        "selected_index": result.selected_index(),
        "predictions": result.fit().predict(x)?,
    }))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rows = [
        [-2.0, 0.0, 1.0],
        [-1.0, 1.0, 0.0],
        [0.0, 0.0, 2.0],
        [1.0, -1.0, 0.0],
        [2.0, 0.0, 1.0],
        [3.0, 1.0, 0.0],
        [4.0, 0.0, -1.0],
        [0.0, 2.0, 0.0],
    ];
    let x = Array2::from_shape_fn((rows.len(), 3).f(), |(i, j)| rows[i][j]);
    let gaussian = [-1.0, 0.0, 1.0, 3.0, 2.0, 4.0, 5.0, 1.0];
    let binomial = [0.1, 0.7, 0.25, 0.6, 0.45, 0.7, 0.85, 0.9];
    let fold_ids = vec![0, 0, 1, 1, 2, 2, 0, 1];
    let cv = CrossValidation::new(FoldAssignments::new(fold_ids.clone())?);
    let options = PathOptions::new().nlambda(3).lambda_min_ratio(0.15);
    let hybrid = HybridCoordinateDescent::<Array1<f64>>::new();
    let proximal = ProximalGradient::<Array1<f64>>::new();
    let mut cases = Vec::new();

    macro_rules! evaluate {
        ($family:expr, $datafit:expr, $metric_name:expr, $metric:expr, $base:expr, $points:expr, $record:expr) => {{
            let points = $points;
            let record = $record;
            let problem = PenalizedProblem::new(&x, $datafit, $base);
            let explicit_cv = cv
                .clone()
                .metric($metric)
                .selection_rule(SelectionRule::OneStandardError);
            macro_rules! evaluate_with {
                ($solver:expr, $name:expr) => {{
                    let explicit = problem.cross_validate_path_with(&$solver, points.clone(), &explicit_cv)?;
                    let automatic = problem.cross_validate_regularization_path_with(&$solver, &options, &cv)?;
                    cases.push(json!({
                        "family": $family,
                        "solver": $name,
                        "base_penalty": record(problem.penalty()),
                        "explicit_penalties": points.iter().map(record).collect::<Vec<_>>(),
                        "explicit_metric": $metric_name,
                        "explicit": snapshot(&explicit, &x, record)?,
                        "automatic": snapshot(&automatic, &x, record)?,
                    }));
                }};
            }
            evaluate_with!(hybrid, "hybrid");
            evaluate_with!(proximal, "proximal_gradient");
        }};
    }
    macro_rules! penalties {
        ($family:expr, $datafit:expr, $metric_name:expr, $metric:expr) => {{
            evaluate!(
                $family, $datafit, $metric_name, $metric,
                ClusteredLasso::new(1.0, 0.25),
                vec![ClusteredLasso::new(0.5, 0.15), ClusteredLasso::new(0.2, 0.2), ClusteredLasso::new(0.04, 0.02)],
                |p: &ClusteredLasso| json!({"kind": "clustered_lasso", "l1": p.l1(), "fusion": p.fusion()})
            );
            evaluate!(
                $family, $datafit, $metric_name, $metric,
                ChainFusedLasso::new(1.0, 0.25).with_weights(vec![1.0, 0.0]),
                vec![
                    ChainFusedLasso::new(0.5, 0.15),
                    ChainFusedLasso::new(0.2, 0.2).with_weights(vec![0.0, 2.0]),
                    ChainFusedLasso::new(0.04, 0.02).with_weights(vec![1.5, 1.0]),
                ],
                |p: &ChainFusedLasso| json!({"kind": "chain_fused_lasso", "l1": p.l1(), "fusion": p.fusion(), "weights": p.weights()})
            );
            evaluate!(
                $family, $datafit, $metric_name, $metric,
                Slope::new(vec![1.0, 0.65, 0.3]),
                vec![Slope::new(vec![0.6, 0.5, 0.3]), Slope::new(vec![0.4, 0.17, 0.11]), Slope::new(vec![0.06, 0.04, 0.0])],
                |p: &Slope| json!({"kind": "slope", "weights": p.weights()})
            );
        }};
    }
    penalties!(
        "gaussian",
        Gaussian::new(&gaussian),
        "mae",
        ValidationMetric::MeanAbsoluteError
    );
    penalties!(
        "binomial",
        Binomial::new(&binomial),
        "deviance",
        ValidationMetric::BinomialDeviance
    );

    let fixture = json!({
        "generator": "cargo run --locked --example python_cv_fixture --features ndarray_v0_17",
        "x": rows,
        "gaussian_y": gaussian,
        "binomial_y": binomial,
        "fold_ids": fold_ids,
        "options": {"nlambda": 3, "lambda_min_ratio": 0.15},
        "cases": cases,
    });
    if std::env::args().any(|arg| arg == "--check") {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("packages/python/tests/fixtures/cross_validation_rust.json");
        let committed: Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        python::assert_close(&fixture, &committed);
    } else {
        println!("{}", serde_json::to_string_pretty(&fixture)?);
    }
    Ok(())
}
