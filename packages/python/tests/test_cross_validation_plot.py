"""Check plotted values and the example against an installed package."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from shrinkage import (
    CrossValidation,
    CrossValidationFit,
    Gaussian,
    HybridCoordinateDescent,
    HybridFit,
    PathOptions,
    Problem,
    Slope,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


def problem() -> Problem:
    x = np.tile([[-1.0], [1.0]], (3, 1))
    y = x[:, 0] * np.repeat([0.2, 0.6, 1.0], 2)
    return Problem(
        x, Gaussian(y, fit_intercept=False), Slope([1.0]), normalization="none"
    )


class OptionalDependencyTests(unittest.TestCase):
    @unittest.skipIf(HAS_MATPLOTLIB, "requires the base installation")
    def test_cv_fits_before_matplotlib_is_installed(self) -> None:
        cv = problem().cross_validate_path_with(
            HybridCoordinateDescent(), [Slope([0.25])]
        )
        self.assertTrue(np.isfinite(cv.mean_scores).all())
        with self.assertRaisesRegex(ImportError, r"Install shrinkage\[plot\]"):
            cv.plot()


@unittest.skipUnless(HAS_MATPLOTLIB, "requires the plot extra")
class PlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import matplotlib

        matplotlib.use("Agg")

    def assert_data(
        self,
        ax: Axes,
        x: npt.NDArray[np.float64],
        cv: CrossValidationFit[HybridFit],
    ) -> None:
        from matplotlib.container import ErrorbarContainer

        container = ax.containers[0]
        assert isinstance(container, ErrorbarContainer)
        line, _, bars = container.lines
        assert line is not None
        np.testing.assert_array_equal(line.get_xdata(), x)
        np.testing.assert_array_equal(line.get_ydata(), cv.mean_scores)
        segments = np.asarray(bars[0].get_segments())
        np.testing.assert_array_equal(
            segments[:, :, 0], np.repeat(x[:, None], 2, axis=1)
        )
        np.testing.assert_allclose(
            segments[:, 0, 1], cv.mean_scores - cv.standard_errors
        )
        np.testing.assert_allclose(
            segments[:, 1, 1], cv.mean_scores + cv.standard_errors
        )

    def test_explicit_plot_preserves_candidates_and_both_selection_markers(
        self,
    ) -> None:
        from matplotlib import pyplot as plt

        cv = problem().cross_validate_path_with(
            HybridCoordinateDescent(),
            [Slope([0.25]), Slope([0.0]), Slope([0.25])],
            cv=CrossValidation(
                fold_ids=[0, 0, 1, 1, 2, 2], selection_rule="one_standard_error"
            ),
        )
        figure, ax = plt.subplots()
        self.addCleanup(plt.close, figure)
        self.assertIs(cv.plot(ax=ax), ax)
        self.assert_data(ax, np.arange(3, dtype=np.float64), cv)
        self.assertEqual(ax.get_xscale(), "linear")
        self.assertEqual(ax.get_xlabel(), "Candidate index (selection order)")
        self.assertEqual(ax.get_ylabel(), "Mean squared error")
        minimum, one_se = ax.lines[-2:]
        np.testing.assert_array_equal(minimum.get_xdata(), [cv.minimum_index] * 2)
        np.testing.assert_array_equal(
            one_se.get_xdata(), [cv.one_standard_error_index] * 2
        )
        self.assertEqual(minimum.get_label(), "Minimum error")
        self.assertEqual(one_se.get_label(), "1 SE (refit)")

    def test_automatic_plot_uses_relative_strengths_in_descending_order(self) -> None:
        from matplotlib import pyplot as plt

        cv = problem().cross_validate_regularization_path_with(
            HybridCoordinateDescent(),
            PathOptions(nlambda=4, lambda_min_ratio=0.1),
            cv=CrossValidation(fold_ids=[0, 0, 1, 1, 2, 2], metric="mae"),
        )
        strengths = cv.relative_strengths
        assert strengths is not None
        ax = cv.plot()
        self.addCleanup(plt.close, ax.get_figure(root=True))
        self.assert_data(ax, strengths, cv)
        self.assertEqual(ax.get_xscale(), "log")
        self.assertTrue(ax.xaxis.get_inverted())
        self.assertEqual(ax.get_xlabel(), "Relative penalty strength")
        self.assertEqual(ax.get_ylabel(), "Mean absolute error")

    def test_single_candidate_with_zero_anchor_marks_both_rules(self) -> None:
        from matplotlib import pyplot as plt

        x = np.zeros((6, 1))
        cv = Problem(
            x, Gaussian(np.ones(6)), Slope([1])
        ).cross_validate_regularization_path_with(
            HybridCoordinateDescent(),
            PathOptions(nlambda=1),
            cv=CrossValidation(n_folds=3),
        )
        np.testing.assert_array_equal(cv.refit_path.lambdas, [0.0])
        ax = cv.plot()
        self.addCleanup(plt.close, ax.get_figure(root=True))
        self.assert_data(ax, np.array([1.0]), cv)
        markers = [line for line in ax.lines if "refit" in str(line.get_label())]
        self.assertEqual(len(markers), 1)
        np.testing.assert_array_equal(markers[0].get_xdata(), [1.0, 1.0])
        self.assertEqual(markers[0].get_label(), "Minimum error (refit) and 1 SE")

    def test_example_renders_with_the_installed_package(self) -> None:
        example = (
            Path(__file__).resolve().parents[1] / "examples" / "cross_validation.py"
        )
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-I", str(example)],
                cwd=directory,
                env={**os.environ, "MPLBACKEND": "Agg"},
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(len(result.stdout.splitlines()), 2)
            png = Path(directory, "cross_validation.png").read_bytes()
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
