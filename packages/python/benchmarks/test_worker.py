"""Check working-set adapters against an independently evaluated solution."""

from types import SimpleNamespace

import numpy as np
import pytest
from lasso import LassoWorker, evaluate_solution


@pytest.mark.parametrize("method", ["skglm", "celer"])
def test_worker_fits_the_shared_objective_without_changing_inputs(method, tmp_path):
    x = np.asfortranarray([[1.0, 0.0], [0.0, 1.0]])
    y = np.array([2.0, -1.0])
    original_x, original_y = x.copy(), y.copy()
    np.savez(tmp_path / "data.npz", x=x, y=y, alpha=0.25)
    context = SimpleNamespace(
        observation_control={"iterations": 3}, dataset_dir=tmp_path
    )
    worker = LassoWorker(method)
    state = worker.prepare(context)
    output = worker.execute(state, context)
    beta = worker.result(output, context)["coefficients"]
    np.testing.assert_allclose(beta, [1.5, -0.5])
    assert evaluate_solution(x, y, 0.25, beta).metrics["relative_gap"] <= 1e-8
    np.testing.assert_array_equal(state[0], original_x)
    np.testing.assert_array_equal(state[1], original_y)
    statistics = worker.statistics(output, context)
    assert statistics["implementation"] == method
    assert statistics["iteration_limit"] == 3
    assert statistics["iterations"] <= 3
    assert statistics["matrix_shape"] == [2, 2]
    if method == "skglm":
        assert "numba" in statistics["software"]["packages"]
    else:
        assert output.get_params()["tol"] == 0.0
