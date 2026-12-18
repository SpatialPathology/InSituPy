import contextlib
import logging
from typing import Literal

import numpy as np
import pandas as pd
import scipy
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess as sm_lowess

logger = logging.getLogger(__name__)


class confidence_intervals:
    '''
    Class to store confidence intervals of lowess prediction.
    '''
    def __init__(self, lower, upper):
        self.lower = lower
        self.upper = upper

class lowess_prediction:
    '''
    Class to store results from lowess prediction.
    '''
    def __init__(self, values, stderr, smooths):
        self.values = values
        self.stderr = stderr
        self.smooths = smooths

    def confidence(self, alpha=0.05, percentile_method=False):
        """Compute confidence intervals from bootstrap smooths.

        Args:
            alpha: Significance level; ``1 - alpha`` is the confidence level.
            percentile_method: If True, use the 2.5 / 97.5 percentiles of the
                bootstrap smooths.  Otherwise use the normal-approximation CI.

        Returns:
            A :class:`confidence_intervals` object with ``lower`` and ``upper``
            bound arrays.
        """
        if percentile_method:
            # use 2.5 and 97.5% percentiles to calculate the 95% confidence interval
            # This approach is mentioned here: https://acclab.github.io/bootstrap-confidence-intervals.html
            # However I am not sure if it is also valid for low numbers of bootstrapping cycles.
            lower = np.nanpercentile(self.smooths, 2.5, axis=1) #2.5 percent
            upper = np.nanpercentile(self.smooths, 97.5, axis=1) # 97.5 percent
        else:
            # calculate 95% CI use formula for confidence interval
            self.smooths_mean = np.nanmean(self.smooths, axis=1)
            lower, upper = stats.norm.interval(1-alpha, loc=self.smooths_mean, scale=self.stderr)

        return confidence_intervals(lower, upper)


class lowess:
    '''
    Function to perform LOWESS regression and optionally calculate the confidence intervals using bootstrapping.

    Adapted from: https://james-brennan.github.io/posts/lowess_conf/
    '''
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.fitted = False

    def predict(self, newdata, stderror=False, verbose=False, K=100, rng=None, **kwargs):
        """Predict LOWESS values at *newdata* points, optionally with bootstrap standard errors.

        Args:
            newdata: X-coordinates at which to evaluate the fitted LOWESS curve.
            stderror: If True, compute bootstrap standard errors (runs ``K``
                bootstrap replicates via :meth:`calc_stderror`).
            verbose: If False (default), suppress NumPy division-by-NaN warnings.
            K: Number of bootstrap replicates when *stderror* is True.
            rng: ``numpy.random.Generator`` used for the bootstrap resampling. If None, a fresh
                unseeded generator is used.
            **kwargs: Forwarded to :meth:`calc_stderror`.

        Returns:
            A :class:`lowess_prediction` with the interpolated values, optional
            standard errors, and optional bootstrap smooths.

        Raises:
            RuntimeError: If :meth:`fit` has not been called first.
        """
        # make sure the fit() function was run before
        if not self.fitted:
            raise RuntimeError("Values have not been fitted yet. Run .fit() first.")

        # regularly sample it onto the grid (statsmodel does not provide the solution on interpolated values)
        # for the statistics later it is important that the same grid of x values is used
        # suppress runtime error for division by nan (only inside this call)
        ctx = contextlib.nullcontext() if verbose else np.errstate(invalid='ignore')
        with ctx:
            values = scipy.interpolate.interp1d(self.pred_x, self.pred_y,
                                                fill_value='extrapolate')(newdata)

            if stderror:
                self.calc_stderror(newdata, K=K, rng=rng, **kwargs)
            else:
                self.stderr = None
                self.bootstrap_result = None

        return lowess_prediction(values, self.stderr, self.bootstrap_result)

    def bootstrap(self, x, y, newdata, sample_frac=0.5, rng=None):
        """Run one LOWESS bootstrap replicate on a random subsample of ``(x, y)``.

        Args:
            x: Full x-coordinate array.
            y: Full y-coordinate array.
            newdata: X-coordinates at which to evaluate the replicate curve.
            sample_frac: Fraction of observations to include in each subsample.
            rng: ``numpy.random.Generator`` for the resampling. If None, an unseeded one is created.

        Returns:
            A 1-D array of LOWESS values evaluated at *newdata*.
        """
        if rng is None:
            rng = np.random.default_rng()
        samples = rng.choice(len(x), int(len(x)*sample_frac), replace=True)

        y_s = y[samples]
        x_s = x[samples]
        y_sm = sm_lowess(y_s, x_s, frac=self.frac, it=5,
                         return_sorted = False)
        # regularly sample it onto the grid (statsmodel does not provide the solution on interpolated values)
        # for the statistics later it is important that the same grid of x values is used
        return scipy.interpolate.interp1d(x_s, y_sm, fill_value='extrapolate')(newdata)

    def calc_stderror(self, newdata, sample_frac=0.5, K=100, rng=None, **kwargs):
        '''
        Interesting input on topic from:
            - https://acclab.github.io/bootstrap-confidence-intervals.html
            - https://stackoverflow.com/questions/28242593/correct-way-to-obtain-confidence-interval-with-scipy
        '''
        if rng is None:
            rng = np.random.default_rng()
        # calculate confidence interval using bootstrapping approach
        self.bootstrap_result = np.stack([self.bootstrap(self.x, self.y, newdata, sample_frac=sample_frac, rng=rng, **kwargs) for k in range(K)]).T

        # calc mean and stderr of smooths
        self.stderr = np.nanstd(self.bootstrap_result, axis=1, ddof=0) # OR std

    def fit(self, frac=0.3, **kwargs):
        """Fit a LOWESS regression using statsmodels.

        Args:
            frac: Smoothing span as a fraction of the data (0–1).  Smaller
                values produce a less-smooth fit.
            **kwargs: Forwarded to :func:`~statsmodels.nonparametric.smoothers_lowess.lowess`.
        """
        self.pred_x, self.pred_y = sm_lowess(endog=self.y, exog=self.x, frac=frac,
                               it=3, return_sorted=True, **kwargs).T

        # save that object was fitted
        self.fitted = True
        self.frac = frac # save frac setting for functions run later


class bootstrap_loess:
    '''
    Class to calculate standard error and confidence intervals of LOESS regression using bootstrapping.
    '''
    def __init__(self,
                 loess_object
                 ):
        self.x = loess_object.inputs.x
        self.y = loess_object.inputs.y

    def _single_bootstrap_loess(self, newdata, sample_frac=0.5, assert_minmax: bool = True, rng=None):
        try:
            from skmisc.loess import loess
        except ImportError:
            raise ImportError("This function requires the scikit-misc package to perform LOESS regression, please install it with `pip install scikit-misc`.")

        # get indices of max and min in x
        max_id = np.argmax(self.x)
        min_id = np.argmin(self.x)

        # subsample data
        if rng is None:
            rng = np.random.default_rng()
        samples = rng.choice(len(self.x), int(len(self.x)*sample_frac), replace=False)

        if assert_minmax:
            # make sure that the minimum and maximum values stay
            if max_id not in samples:
                samples = np.append(samples, max_id)
            if min_id not in samples:
                samples = np.append(samples, min_id)

        # do subsampling
        y_s = self.y[samples]
        x_s = self.x[samples]

        # fit on subsampled data and predict for new data using LOESS
        ls = loess(x_s, y_s)
        pred = ls.predict(newdata)
        return pred.values

    def calc_loess_stderror_by_bootstrap(self, newdata, sample_frac=0.5, K=100, rng=None, **kwargs):
        '''
        Interesting input on topic from:
            - https://acclab.github.io/bootstrap-confidence-intervals.html
            - https://stackoverflow.com/questions/28242593/correct-way-to-obtain-confidence-interval-with-scipy
        '''
        if rng is None:
            rng = np.random.default_rng()
        # calculate confidence interval using bootstrapping approach
        self.bootstrap_result = np.stack([self._single_bootstrap_loess(newdata, sample_frac=sample_frac, rng=rng, **kwargs) for k in range(K)]).T

        # calc mean and stderr of smooths
        self.stderr = np.nanstd(self.bootstrap_result, axis=1, ddof=0) # OR std

    def confidence(self, alpha=0.05, percentile_method=False):
        """Compute confidence intervals from LOESS bootstrap replicates.

        Args:
            alpha: Significance level; ``1 - alpha`` is the confidence level.
            percentile_method: If True, use the 2.5 / 97.5 percentiles of the
                bootstrap results.  Otherwise use the normal-approximation CI.

        Returns:
            A :class:`confidence_intervals` object with ``lower`` and ``upper``
            bound arrays.
        """
        if percentile_method:
            # use 2.5 and 97.5% percentiles to calculate the 95% confidence interval
            # This approach is mentioned here: https://acclab.github.io/bootstrap-confidence-intervals.html
            # However I am not sure if it is also valid for low numbers of bootstrapping cycles.
            lower = np.nanpercentile(self.bootstrap_result, 2.5, axis=1) #2.5 percent
            upper = np.nanpercentile(self.bootstrap_result, 97.5, axis=1) # 97.5 percent
        else:
            # calculate 95% CI use formula for confidence interval
            self.smooths_mean = np.nanmean(self.bootstrap_result, axis=1)
            lower, upper = stats.norm.interval(1-alpha, loc=self.smooths_mean, scale=self.stderr)

        return confidence_intervals(lower, upper)


def smooth_fit(xs: np.ndarray, ys: np.ndarray,
               xmin: float | None = None,
               xmax: float | None = None,
               nsteps: int = 100,
               method: Literal["lowess", "loess"] = "loess",
               stderr: bool = True,
               loess_bootstrap: bool = True,
               K: int = 100,
               random_state: int | np.random.Generator | None = None) -> pd.DataFrame:
    """
    Smooths a curve using LOESS or LOWESS methods.

    This function performs curve fitting using either the `skmisc.loess` or
    `statsmodels.nonparametric.smoothers_lowess.sm_lowess` methods. Points
    outside the specified `xmin` and `xmax` range are excluded.
    Adapted from https://github.com/almaan/ST-mLiver.

    Args:
        xs (np.ndarray): The x values.
        ys (np.ndarray): The y values.
        xmin (Optional[float]): Minimum x value to include in the fit. Defaults to None.
        xmax (Optional[float]): Maximum x value to include in the fit. Defaults to None.
        nsteps (Optional[int]): Number of grid points between `xmin` and `xmax` at which the fit is predicted
            (the first and last grid point are dropped). Must be at least 2. Defaults to 100. If None, the fit is
            predicted at the unique input x values, which can be slow and memory-heavy for very many points.
        method (Literal["lowess", "loess"]): The smoothing method to use. Options are "loess" or "lowess". Defaults to "loess".
        stderr (bool): Whether to calculate standard errors of the prediction. Defaults to True.
        loess_bootstrap (bool): Whether to use bootstrapping for LOESS standard error calculation. Only applies to
            `method="loess"`; LOWESS always uses bootstrapping. Defaults to True.
        K (int): Number of bootstrapping cycles for the standard error. Used by LOWESS and by the LOESS
            bootstrap (`loess_bootstrap=True`). Defaults to 100.
        random_state (Optional[Union[int, np.random.Generator]]): Seed or generator for the bootstrap
            resampling (passed to `numpy.random.default_rng`). Use an int for a reproducible confidence band.
            Defaults to None (unseeded).

    Returns:
        pd.DataFrame: A DataFrame containing the predicted y values and associated standard errors (column `std`,
        NaN if `stderr=False`) and confidence intervals.
    """
    rng = np.random.default_rng(random_state)

    # assure the input are numpy arrays
    xs = np.array(xs)
    ys = np.array(ys)

    # check method
    if method == "loess":
        use_loess = True
        try:
            from skmisc.loess import loess
        except ImportError:
            raise ImportError("This function requires the scikit-misc package to perform LOESS regression, please install it with `pip install scikit-misc`.")
    elif method == "lowess":
        use_loess = False
    else:
        raise ValueError('Invalid `method`. Expected is one of: ["loess", "lowess"]')

    # bootstrapping of the standard error is only implemented for LOESS
    use_bootstrap = use_loess and loess_bootstrap
    if use_loess and stderr and not loess_bootstrap:
        logger.debug(
            "LOESS with `stderr=True` and `loess_bootstrap=False` uses the analytic standard error, "
            "which can be slow and memory-heavy for a high number of data points."
        )

    if nsteps is not None and nsteps < 2:
        raise ValueError("`nsteps` must be None or at least 2.")

    # sort x values
    srt = np.argsort(xs)
    xs = xs[srt]
    ys = ys[srt]

    # determine min and max x values and select x inside this range
    if xmin is None:
        xmin = xs.min()
    if xmax is None:
        xmax = xs.max()

    keep = (xs >= xmin) & (xs <= xmax)
    xs = xs[keep]
    ys = ys[keep]

    # generate loess class object
    if use_loess:
        ls = loess(xs, ys)
    else:
        ls = lowess(xs, ys)

    # fit loess class to data
    ls.fit()

    # if stepsize is given determine xs to fit the data on
    if nsteps is not None:
        xs_pred = np.linspace(xmin, xmax, nsteps)
        xs_pred = xs_pred[(xs_pred < xs.max()) & (xs_pred > xs.min())]
    else:
        # predict at the unique input x values
        xs_pred = np.unique(xs)

    # predict on data
    if use_loess:
        if use_bootstrap:
            pred =  ls.predict(xs_pred, stderror=False)
        else:
            pred =  ls.predict(xs_pred, stderror=stderr)
    else:
        pred =  ls.predict(xs_pred, stderror=stderr, K=K, rng=rng)

    # get predicted values
    ys_hat = pred.values

    if stderr:
        # calculate confidence intervals and standard error if that was not calculated before
        if use_bootstrap:
            bl = bootstrap_loess(ls)
            bl.calc_loess_stderror_by_bootstrap(newdata=xs_pred, K=K, rng=rng)
            conf = bl.confidence()
            stderr_values = bl.stderr
        else:
            stderr_values = pred.stderr
            conf = pred.confidence()

        # retrieve upper and lower confidence intervals
        lower = conf.lower
        upper = conf.upper
    else:
        stderr_values = np.nan
        lower = np.nan
        upper = np.nan

    df = pd.DataFrame({
        'x': xs_pred,
        #'y': ys,
        'y_pred': ys_hat,
        'std': stderr_values,
        'conf_lower': lower,
        'conf_upper': upper
    })

    #return (xs,ys,ys_hat,stderr)
    return df
