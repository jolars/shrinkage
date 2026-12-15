"""Check the materializer against a small registered regression task."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from lasso import load_data, materialize


def test_materializer_selects_and_standardizes_the_registered_task(
    tmp_path, monkeypatch
):
    reference = "example:data@1"
    task = {
        "name": "default",
        "type": "regression",
        "features": ["second", "first", "constant"],
        "target": "response",
    }
    data = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "first": [2.0, 3.0, 7.0],
            "second": [3.0, 4.0, 0.0],
            "constant": [1.0, 1.0, 1.0],
            "response": [2.0, 3.0, 4.0],
        }
    )
    info = SimpleNamespace(
        dataset_id=reference,
        registry_release="1.14.0",
        registry_index_sha256="registry digest",
        artifact_digests={"data": "artifact digest"},
        verification="decoded",
        canonical_digest="decoded digest",
        citations=(),
    )
    monkeypatch.setattr(
        "lasso.data_info", lambda *args, **kwargs: SimpleNamespace(tasks=(task,))
    )
    monkeypatch.setattr(
        "lasso.fetch_data",
        lambda *args, **kwargs: SimpleNamespace(data=data, info=info),
    )
    result = materialize(
        SimpleNamespace(
            parameters={"dataset_ref": reference, "alpha_fraction": 0.1},
            output_dir=tmp_path,
            runtime={"caches": {}},
        )
    )
    x, y, alpha = load_data(tmp_path)
    expected = data[["second", "first"]].to_numpy()
    expected = (expected - expected.mean(axis=0)) / expected.std(axis=0)
    np.testing.assert_allclose(x[:, :2], expected)
    np.testing.assert_array_equal(x[:, 2], 0)
    np.testing.assert_array_equal(y, [-1.0, 0.0, 1.0])
    assert x.flags.f_contiguous
    np.testing.assert_allclose(alpha, 0.1 * np.abs(x.T @ y).max() / len(y))
    assert result.data["dataset_id"] == reference
    assert result.data["artifact_digests"] == {"data": "artifact digest"}
