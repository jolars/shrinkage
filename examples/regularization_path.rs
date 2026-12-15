//! Automatic paths across solvers and explicit independent fusion strengths.

use faer::{Col, Mat};
use shrinkage::{
    Automatic, Binomial, ChainFusedLasso, ClusteredLasso, ElasticNet, ErasedPathPenalty, Explicit,
    Gaussian, HybridCoordinateDescent, L1, MatrixDesign, PathDatafit, PathOptions, Problem,
    ProximalGradient, RuntimeDesign, Slope, Termination,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = Mat::from_fn(6, 2, |i, j| if j == 0 { i as f64 } else { (i % 2) as f64 });
    let y = [1.0, 3.0, 4.0, 7.0, 8.0, 11.0];
    let options = PathOptions::new().nlambda(5).lambda_min_ratio(0.01);
    let problem = Problem::new(&x, Gaussian::new(&y));
    let lasso = problem.fit_path(Automatic::new(L1::new(0.0), options))?;
    for ((_, fit), lambda) in lasso.iter().zip(lasso.lambdas().unwrap()) {
        assert_eq!(fit.termination(), Termination::Converged);
        println!(
            "lasso lambda={lambda:.4}, coefficients={:?}",
            fit.coefficients()
        );
    }
    let solver = ProximalGradient::<Col<f64>>::new();
    let net = problem
        .with_solver(&solver)
        .fit_path(Automatic::new(ElasticNet::from_alpha(0.0, 0.5), options))?;
    for (penalty, fit) in net.iter() {
        assert_eq!(fit.termination(), Termination::Converged);
        println!(
            "elastic net l1={:.4}, l2={:.4}, objective={:.4}",
            penalty.l1(),
            penalty.l2(),
            fit.objective()
        );
    }
    let binary = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let runtime = Problem::new(
        Box::new(MatrixDesign::<_, Col<f64>>::new(&x)) as Box<dyn RuntimeDesign>,
        Box::new(Binomial::new(&binary)) as Box<dyn PathDatafit>,
    );
    let logistic = runtime
        .with_solver(&ProximalGradient::new().max_iterations(100_000))
        .fit_path(Automatic::new(
            ErasedPathPenalty::new(L1::new(0.0)),
            options,
        ))?;
    for (fit, lambda) in logistic.fits().iter().zip(logistic.lambdas().unwrap()) {
        assert_eq!(fit.termination(), Termination::Converged);
        println!(
            "binomial lambda={lambda:.4}, intercept={:.4}",
            fit.intercept()
        );
    }
    let hybrid = HybridCoordinateDescent::<Col<f64>>::new();
    macro_rules! show_hybrid {
        ($family:literal, $datafit:expr, $name:literal, $penalty:expr) => {{
            let path = Problem::new(&x, $datafit)
                .with_solver(&hybrid)
                .fit_path(Automatic::new($penalty, PathOptions::new()))?;
            assert!(
                path.fits()
                    .iter()
                    .all(|fit| fit.termination() == Termination::Converged)
            );
            println!(
                "{} {}: {} points, {:?}, null deviance={:.4}",
                $family,
                $name,
                path.len(),
                path.termination(),
                path.null_deviance().unwrap()
            );
        }};
    }
    show_hybrid!(
        "Gaussian",
        Gaussian::new(&y),
        "clustered lasso",
        ClusteredLasso::new(1.0, 0.2)
    );
    show_hybrid!(
        "Gaussian",
        Gaussian::new(&y),
        "chain fused lasso",
        ChainFusedLasso::new(1.0, 0.2)
    );
    show_hybrid!(
        "Gaussian",
        Gaussian::new(&y),
        "SLOPE",
        Slope::new(vec![1.0, 0.5])
    );
    show_hybrid!(
        "Binomial",
        Binomial::new(&binary),
        "clustered lasso",
        ClusteredLasso::new(1.0, 0.2)
    );
    show_hybrid!(
        "Binomial",
        Binomial::new(&binary),
        "chain fused lasso",
        ChainFusedLasso::new(1.0, 0.2)
    );
    show_hybrid!(
        "Binomial",
        Binomial::new(&binary),
        "SLOPE",
        Slope::new(vec![1.0, 0.5])
    );
    let paired = problem.with_solver(&hybrid).fit_path(Explicit::new(vec![
        ClusteredLasso::new(0.1, 0.3),
        ClusteredLasso::new(0.01, 0.05),
        ClusteredLasso::new(0.02, 0.1),
    ]))?;
    assert_eq!(paired.len(), 3);
    Ok(())
}
