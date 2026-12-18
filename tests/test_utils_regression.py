"""Tests for insitupy.utils._regression — LOWESS/confidence interval helpers."""

import warnings

import numpy as np
import pytest

from insitupy.utils._regression import confidence_intervals, lowess, lowess_prediction, smooth_fit


class TestConfidenceIntervals:
    def test_stores_lower_and_upper(self):
        # Must store both bounds exactly as provided
        lower = np.array([1.0, 2.0, 3.0])
        upper = np.array([4.0, 5.0, 6.0])
        ci = confidence_intervals(lower, upper)
        np.testing.assert_array_equal(ci.lower, lower)
        np.testing.assert_array_equal(ci.upper, upper)


class TestLowessPrediction:
    def test_stores_values_stderr_smooths(self):
        # All three attributes must be accessible after construction
        values = np.array([1.0, 2.0, 3.0])
        stderr = np.array([0.1, 0.1, 0.1])
        smooths = np.ones((3, 10))
        pred = lowess_prediction(values, stderr, smooths)
        np.testing.assert_array_equal(pred.values, values)
        np.testing.assert_array_equal(pred.stderr, stderr)
        np.testing.assert_array_equal(pred.smooths, smooths)

    def test_confidence_normal_approx_shape(self):
        # Normal-approximation CI must return lower/upper with same length as values
        n_points = 5
        values = np.linspace(0, 1, n_points)
        stderr = np.full(n_points, 0.1)
        rng = np.random.default_rng(0)
        smooths = rng.normal(0, 0.1, (n_points, 50))
        pred = lowess_prediction(values, stderr, smooths)
        ci = pred.confidence(alpha=0.05, percentile_method=False)
        assert isinstance(ci, confidence_intervals)
        assert ci.lower.shape == (n_points,)
        assert ci.upper.shape == (n_points,)

    def test_confidence_lower_le_upper(self):
        # Lower bound must not exceed upper bound at any point
        n_points = 5
        rng = np.random.default_rng(1)
        smooths = rng.normal(0, 0.5, (n_points, 100))
        stderr = np.nanstd(smooths, axis=1)
        pred = lowess_prediction(np.zeros(n_points), stderr, smooths)
        ci = pred.confidence(alpha=0.05)
        assert np.all(ci.lower <= ci.upper)

    def test_confidence_percentile_method(self):
        # Percentile method must also return lower <= upper
        n_points = 4
        rng = np.random.default_rng(2)
        smooths = rng.normal(1.0, 0.2, (n_points, 100))
        pred = lowess_prediction(np.ones(n_points), np.zeros(n_points), smooths)
        ci = pred.confidence(alpha=0.05, percentile_method=True)
        assert np.all(ci.lower <= ci.upper)


class TestLowessClass:
    def _make_linear_data(self, n=50, seed=42):
        rng = np.random.default_rng(seed)
        x = np.linspace(0, 10, n)
        y = 2.0 * x + 1.0 + rng.normal(0, 0.5, n)
        return x, y

    def test_predict_raises_if_not_fitted(self):
        # Calling predict before fit must raise RuntimeError
        x, y = self._make_linear_data()
        model = lowess(x, y)
        with pytest.raises(RuntimeError):
            model.predict(np.linspace(0, 10, 10))

    def test_fit_sets_fitted_flag(self):
        # After fit(), self.fitted must be True
        x, y = self._make_linear_data()
        model = lowess(x, y)
        model.fit()
        assert model.fitted is True

    def test_predict_returns_lowess_prediction(self):
        # predict() must return a lowess_prediction instance
        x, y = self._make_linear_data()
        model = lowess(x, y)
        model.fit()
        result = model.predict(np.linspace(1, 9, 20), stderror=False)
        assert isinstance(result, lowess_prediction)

    def test_predict_output_length_matches_newdata(self):
        # Output values must have the same length as the prediction grid
        x, y = self._make_linear_data()
        model = lowess(x, y)
        model.fit()
        newdata = np.linspace(1, 9, 15)
        result = model.predict(newdata, stderror=False)
        assert len(result.values) == len(newdata)

    def test_predict_with_stderror_returns_smooths(self):
        # When stderror=True, the smooths array must have shape (n_pred, K)
        x, y = self._make_linear_data()
        model = lowess(x, y)
        model.fit()
        K = 10
        newdata = np.linspace(1, 9, 8)
        result = model.predict(newdata, stderror=True, K=K)
        assert result.smooths is not None
        assert result.smooths.shape[0] == len(newdata)
        assert result.smooths.shape[1] == K

    def test_lowess_tracks_linear_trend(self):
        # LOWESS on a clean linear signal must approximate the line closely
        x = np.linspace(0, 10, 60)
        y = 3.0 * x  # perfect linear signal
        model = lowess(x, y)
        model.fit()
        newdata = np.linspace(1, 9, 9)
        result = model.predict(newdata, stderror=False)
        expected = 3.0 * newdata
        # Allow 20% relative error for LOWESS approximation
        np.testing.assert_allclose(result.values, expected, rtol=0.2)

class TestSmoothFit:
    @staticmethod
    def _data():
        rng = np.random.default_rng(0)
        x = np.linspace(0, 10, 200)
        y = np.sin(x) + rng.normal(0, 0.1, 200)
        return x, y

    def test_lowess_with_defaults_does_not_raise(self):
        # GitHub #170: loess_bootstrap=True (default) must not be applied to LOWESS
        x, y = self._data()
        df = smooth_fit(x, y, method="lowess", K=10)
        assert len(df) == 98
        assert np.isfinite(df["std"]).all()

    def test_nsteps_none_predicts_at_unique_x(self):
        # GitHub #171: nsteps=None used to raise UnboundLocalError
        x, y = self._data()
        x = np.append(x, x[:5])  # duplicates must collapse
        y = np.append(y, y[:5])
        df = smooth_fit(x, y, nsteps=None, stderr=False)
        np.testing.assert_array_equal(df["x"].to_numpy(), np.unique(x))

    @pytest.mark.parametrize("method,bootstrap", [("loess", True), ("loess", False), ("lowess", True)])
    def test_std_is_a_nonnegative_float_column(self, method, bootstrap):
        x, y = self._data()
        df = smooth_fit(x, y, method=method, loess_bootstrap=bootstrap, K=10)
        assert df["std"].dtype == float
        assert np.isfinite(df["std"]).all()
        assert (df["std"] >= 0).all()
        assert (df["conf_lower"] <= df["conf_upper"]).all()
        if method == "loess" and not bootstrap:
            # analytic CI is centred on the prediction
            assert (df["conf_lower"] <= df["y_pred"]).all()
            assert (df["y_pred"] <= df["conf_upper"]).all()

    @pytest.mark.parametrize("method", ["loess", "lowess"])
    def test_no_stderr_gives_nan_columns(self, method):
        x, y = self._data()
        df = smooth_fit(x, y, method=method, stderr=False)
        for col in ["std", "conf_lower", "conf_upper"]:
            assert df[col].isna().all()

    def test_predict_does_not_change_global_numpy_error_state(self):
        x, y = self._data()
        model = lowess(x, y)
        model.fit()
        before = np.geterr()
        model.predict(np.linspace(1, 9, 5), stderror=True, K=5)
        assert np.geterr() == before

    def test_nsteps_below_two_raises(self):
        x, y = self._data()
        with pytest.raises(ValueError, match="nsteps"):
            smooth_fit(x, y, nsteps=1)

    def test_internal_caller_settings_emit_no_warning(self):
        # loess_bootstrap=False with stderr=True is what the plotting code uses on purpose
        x, y = self._data()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            smooth_fit(x, y, loess_bootstrap=False, nsteps=100)


class TestSmoothFitRandomState:
    @staticmethod
    def _data():
        rng = np.random.default_rng(1)
        x = rng.uniform(0, 10, 300)
        return x, np.sin(x) + rng.normal(0, 0.3, 300)

    @pytest.mark.parametrize("method", ["loess", "lowess"])
    def test_same_seed_gives_identical_band(self, method):
        # the band comes from a bootstrap; a seed must make it reproducible
        if method == "loess":
            pytest.importorskip("skmisc")
        x, y = self._data()
        a = smooth_fit(x, y, method=method, K=20, random_state=0)
        b = smooth_fit(x, y, method=method, K=20, random_state=0)
        np.testing.assert_array_equal(a["conf_lower"], b["conf_lower"])
        c = smooth_fit(x, y, method=method, K=20, random_state=1)
        assert not np.array_equal(a["conf_lower"], c["conf_lower"])

    def test_unseeded_still_runs(self):
        pytest.importorskip("skmisc")
        x, y = self._data()
        res = smooth_fit(x, y, K=10, random_state=None)
        assert res["conf_lower"].notna().all()
