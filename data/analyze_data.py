import numpy as np
import pandas as pd
from scipy.stats import spearmanr, linregress
from statsmodels.tsa.seasonal import STL
import pymannkendall as mk
from scipy.optimize import curve_fit


def detect_seasonality_type(series, period, window_size=None, alpha=0.05):
    """
    Detect whether seasonal amplitude changes proportionally
    with the level of a time series.

    Returns:
        'multiplicative' or 'additive'
    """

    series = pd.Series(series).dropna().astype(float)

    if window_size is None:
        window_size = period * 2

    if len(series) < 2 * period + window_size:
        raise ValueError("Not enough observations for decomposition.")

    # STL decomposition
    decomposition = STL(
        series,
        period=period,
        robust=True
    ).fit()

    trend = decomposition.trend
    seasonal = decomposition.seasonal

    amplitudes = []
    levels = []

    # Calculate seasonal amplitude in rolling windows
    for start in range(0, len(series) - window_size + 1, window_size):

        end = start + window_size

        seasonal_window = seasonal.iloc[start:end]
        trend_window = trend.iloc[start:end]

        amplitude = (
            seasonal_window.max() - seasonal_window.min()
        ) / 2

        level = trend_window.median()

        if np.isfinite(amplitude) and np.isfinite(level):
            amplitudes.append(amplitude)
            levels.append(level)

    if len(amplitudes) < 5:
        raise ValueError(
            "Not enough windows for a reliable statistical test."
        )

    # Test association between level and seasonal amplitude
    correlation, p_value = spearmanr(levels, amplitudes)

    # Require a significant positive relationship
    if correlation > 0 and p_value < alpha:
        return "multiplicative"

    return "additive"


def detect_trend_type(series, period=None, alpha=0.05, saturation_threshold=0.10):
    """
    Classify a time series trend as:
        'linear', 'logistic', or 'flat'

    Uses STL, Mann-Kendall testing, Sen's slope,
    and logistic curve fitting.
    """

    series = pd.Series(series).dropna().astype(float)

    if len(series) < 30:
        raise ValueError("At least 30 observations are recommended.")

    # 1. Extract trend
    if period is not None:
        trend = STL(
            series,
            period=period,
            robust=True
        ).fit().trend.values
    else:
        trend = series.values

    trend = np.asarray(trend)
    trend = trend[np.isfinite(trend)]

    if len(trend) < 20:
        raise ValueError("Insufficient trend observations.")

    x = np.arange(len(trend))

    # 2. Test for significant monotonic trend
    mk_result = mk.original_test(trend)

    if mk_result.p >= alpha:
        return "flat"

    # 3. Fit linear trend
    linear_fit = linregress(x, trend)

    linear_predictions = (
        linear_fit.intercept +
        linear_fit.slope * x
    )

    linear_sse = np.sum(
        (trend - linear_predictions) ** 2
    )

    # 4. Fit logistic trend
    def logistic(x, lower, upper, rate, midpoint):
        return (
            lower +
            (upper - lower) /
            (1 + np.exp(-rate * (x - midpoint)))
        )

    try:
        initial_guess = [
            np.min(trend),
            np.max(trend),
            0.01,
            np.median(x)
        ]

        bounds = (
            [-np.inf, -np.inf, -np.inf, -np.inf],
            [np.inf, np.inf, np.inf, np.inf]
        )

        params, _ = curve_fit(
            logistic,
            x,
            trend,
            p0=initial_guess,
            bounds=bounds,
            maxfev=20000
        )

        logistic_predictions = logistic(x, *params)

        logistic_sse = np.sum(
            (trend - logistic_predictions) ** 2
        )

        # Require evidence of saturation:
        # The fitted midpoint should lie within the observed period.
        midpoint = params[3]

        logistic_valid = (
            x.min() < midpoint < x.max()
            and np.isfinite(logistic_sse)
        )

    except (RuntimeError, ValueError):
        logistic_sse = np.inf
        logistic_valid = False

    # 5. Compare models using BIC
    n = len(trend)

    linear_bic = (
        n * np.log(max(linear_sse / n, 1e-12))
        + 2 * np.log(n)
    )

    logistic_bic = (
        n * np.log(max(logistic_sse / n, 1e-12))
        + 4 * np.log(n)
    )

    # 6. Check whether logistic is substantially better
    if (
        logistic_valid
        and logistic_bic < linear_bic - 6
    ):
        return "logistic"

    return "linear"