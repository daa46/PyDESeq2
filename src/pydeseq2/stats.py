"""Robust summary statistics and smoothing."""

from collections.abc import Mapping
from math import ceil
from math import floor

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.stats import norm  # type: ignore


def trimmed_mean(x: np.ndarray, trim: float = 0.1, **kwargs) -> float | np.ndarray:
    """Return trimmed mean.

    Compute the mean after trimming data of its smallest and largest quantiles.

    Parameters
    ----------
    x
        Data whose mean to compute.
    trim
        Fraction of data to trim at each end.
    **kwargs
        Keyword arguments, useful to pass axis.

    Returns
    -------
    Trimmed mean.
    """
    assert trim <= 0.5
    if "axis" in kwargs:
        axis = kwargs["axis"]
        s = np.sort(x, axis=axis)
        n = x.shape[axis]
        ntrim = floor(n * trim)
        return np.take(s, np.arange(ntrim, n - ntrim), axis).mean(axis)
    else:
        n = len(x)
        s = np.sort(x)
        ntrim = floor(n * trim)
        return s[ntrim : n - ntrim].mean()


def mean_absolute_deviation(x: np.ndarray) -> float:
    """
    Compute a scaled estimator of the mean absolute deviation.

    Used in :meth:`pydeseq2.dds.DeseqDataSet.fit_dispersion_prior()`.

    Parameters
    ----------
    features
        1D array whose MAD to compute.

    Returns
    -------
    Mean absolute deviation estimator.
    """
    center = np.median(x)
    return np.median(np.abs(x - center)) / norm.ppf(0.75)


def fit_low_df_dispersion_prior(log_residuals: np.ndarray, residual_df: int) -> np.float64:
    r"""Estimate the dispersion-prior variance at low residual degrees of freedom.

    For one to three residual degrees of freedom, the usual MAD-squared minus
    trigamma estimator is biased downward. Following the simulation estimator
    described by Love et al. (2014), this function matches observed log
    dispersion residuals to

    .. math::

        \log(X) + Z - \log(\nu),\quad
        X \sim \chi^2_\nu,\quad Z \sim N(0, \sigma_d^2),

    where ``nu`` is the residual degrees of freedom. Candidate prior variances
    are evaluated by histogram KL divergence and the objective is smoothed by
    local quadratic regression before minimization.

    A local ``RandomState`` provides a stable legacy NumPy random stream and
    never reads or mutates NumPy's global random state. The estimator uses
    10,000 draws for each of 200 candidate variances from 0 to 8, histogram
    breaks every 0.5 from -10 to 10, a local-regression span of 0.2, and a
    1,000-point minimization grid. Its result is bounded below by 0.25.

    Parameters
    ----------
    log_residuals
        Log gene-wise dispersion minus log fitted dispersion for eligible genes.
    residual_df
        Residual degrees of freedom; must be 1, 2, or 3.

    Returns
    -------
    Estimated dispersion-prior variance.

    Raises
    ------
    ValueError
        If ``residual_df`` is outside 1--3 or no residual lies in (-10, 10).
    """
    if residual_df not in (1, 2, 3):
        raise ValueError("residual_df must be 1, 2, or 3")

    breaks = np.arange(-10.0, 10.5, 0.5)
    observed = np.asarray(log_residuals, dtype=float)
    observed = observed[np.isfinite(observed) & (observed > breaks[0]) & (observed < breaks[-1])]
    if observed.size == 0:
        raise ValueError("no finite log residual lies in (-10, 10)")

    observed_counts = np.histogram(observed, bins=breaks)[0]
    bin_width = breaks[1] - breaks[0]
    observed_density = observed_counts / (observed_counts.sum() * bin_width)

    variance_grid = np.linspace(0.0, 8.0, 200)
    kl_divergences = np.empty_like(variance_grid)
    rng = np.random.RandomState(2)
    for idx, variance in enumerate(variance_grid):
        simulated = (
            np.log(rng.chisquare(residual_df, 10_000))
            + rng.normal(0.0, np.sqrt(variance), 10_000)
            - np.log(residual_df)
        )
        simulated = simulated[(simulated > breaks[0]) & (simulated < breaks[-1])]
        simulated_counts = np.histogram(simulated, bins=breaks)[0]
        simulated_density = simulated_counts / (simulated_counts.sum() * bin_width)

        combined = np.concatenate((observed_density, simulated_density))
        small = combined[combined > 0].min()
        kl_divergences[idx] = np.sum(
            observed_density * (np.log(observed_density + small) - np.log(simulated_density + small))
        )

    fine_grid = np.linspace(0.0, 8.0, 1_000)
    smoothed_kl = np.empty_like(fine_grid)
    n_neighbors = int(np.ceil(0.2 * variance_grid.size))
    for idx, point in enumerate(fine_grid):
        distances = np.abs(variance_grid - point)
        bandwidth = np.partition(distances, n_neighbors - 1)[n_neighbors - 1]
        weights = np.clip(1.0 - (distances / bandwidth) ** 3, 0.0, None) ** 3
        centered = variance_grid - point
        design = np.column_stack((np.ones_like(centered), centered, centered**2))
        sqrt_weights = np.sqrt(weights)
        coefficients = np.linalg.lstsq(
            design * sqrt_weights[:, None],
            kl_divergences * sqrt_weights,
            rcond=None,
        )[0]
        smoothed_kl[idx] = coefficients[0]

    return np.maximum(fine_grid[np.argmin(smoothed_kl)], 0.25)


def lowess(features: np.ndarray, targets: np.ndarray, frac: float = 2.0 / 3.0, iter: int = 3):
    """Run lowess smoothing: Robust locally weighted regression.

    The lowess function fits a nonparametric regression curve to a scatterplot.
    The arrays features and targets contain an equal number of elements; each pair (features[i], targets[i]) defines a data point in the scatterplot.
    The function returns the estimated (smooth) values of targets.
    The smoothing span is given by frac.
    A larger value for frac will result in a smoother curve.
    The number of robustifying iterations is given by iter.
    The function will run faster with a smaller number of iterations.

    Parameters
    ----------
    features
        A 1D array of data points.
    targets
        A 1D array of target values (with the same shape as features).
    frac
        The fraction of the data used when estimating each y-value.
    iter
        The number of robustifying iterations.

    Returns
    -------
    Estimated (smooth) values of targets.
    """
    n = len(features)
    r = int(ceil(frac * n))
    h = np.maximum(np.array([np.sort(np.abs(features - features[i]))[r] for i in range(n)]), 1e-12)
    w = np.clip(np.abs(np.nan_to_num((features[:, None] - features[None, :]) / h)), 0.0, 1.0)
    w = (1 - w**3) ** 3
    yest = np.zeros(n)
    delta = np.ones(n)
    for _ in range(iter):
        for i in range(n):
            weights = delta * w[:, i]
            b = np.array([np.sum(weights * targets), np.sum(weights * targets * features)])
            A = np.array(
                [
                    [np.sum(weights), np.sum(weights * features)],
                    [np.sum(weights * features), np.sum(weights * features * features)],
                ]
            )
            beta = np.linalg.lstsq(A, b, rcond=None)[0]
            yest[i] = beta[0] + beta[1] * features[i]

        residuals = targets - yest
        s = np.median(np.abs(residuals))
        if s == 0:
            delta = (np.abs(residuals) > 0).astype(float)
        else:
            delta = np.clip(residuals / (6.0 * s), -1, 1)
        delta = (1 - delta**2) ** 2

    return yest


def fit_local_regression(
    features: np.ndarray, targets: np.ndarray, weights: np.ndarray, frac: float = 0.7, cut: float = 0.8
) -> dict[str, np.ndarray]:
    """Fit a local quadratic regression curve, as the locfit R package does by default.

    The curve is fitted at vertices, each time with a weighted quadratic regression centered on the vertex.
    The regression uses tricube kernel weights whose bandwidth is the distance of the vertex to its ``frac * n``-th nearest data point.
    Vertices are added by bisecting the range of the features, until neighbouring vertices are closer than ``cut`` times their smallest bandwidth.

    Parameters
    ----------
    features
        A 1D array of data points.
    targets
        A 1D array of target values (with the same shape as features).
    weights
        A 1D array of prior weights (with the same shape as features).
    frac
        The fraction of the data used when fitting at each vertex.
    cut
        The largest distance between neighbouring vertices, relative to their smallest bandwidth.

    Returns
    -------
    The ``vertices``, the ``values`` and ``slopes`` of the fit at the vertices, and the ``curvature`` of a quadratic fitted to all data points, which :func:`pydeseq2.stats.predict_local_regression` uses.
    """
    n_neighbors = int(frac * len(features))
    fits: dict[float, tuple[float, float, float]] = {}

    def bandwidth(vertex: float) -> float:
        if vertex not in fits:
            distances = np.abs(features - vertex)
            width = np.partition(distances, n_neighbors - 1)[n_neighbors - 1]
            kernel = np.sqrt(weights * np.clip(1 - (distances / width) ** 3, 0, None) ** 3)
            design = np.vander(features - vertex, 3, increasing=True)
            beta = np.linalg.lstsq(design * kernel[:, None], targets * kernel, rcond=None)[0]
            fits[vertex] = (beta[0], beta[1], width)
        return fits[vertex][2]

    def grow(left: float, right: float) -> None:
        if right - left > cut * min(bandwidth(left), bandwidth(right)):
            middle = (left + right) / 2
            grow(left, middle)
            grow(middle, right)

    grow(features.min(), features.max())
    vertices = np.array(sorted(fits))
    values, slopes, _ = np.array([fits[vertex] for vertex in vertices]).T
    curvature = np.polynomial.polynomial.polyfit(features, targets, 2, w=np.sqrt(weights))[2]
    return {"vertices": vertices, "values": values, "slopes": slopes, "curvature": curvature}


def predict_local_regression(fit: Mapping[str, np.ndarray], features: np.ndarray) -> np.ndarray:
    """Predict targets from a local regression curve fitted with :func:`pydeseq2.stats.fit_local_regression`.

    Between the vertices, predictions are interpolated with cubic Hermite polynomials.
    Outside of the vertices, the deviation from the quadratic fitted to all data points is extrapolated linearly, as in locfit.

    Parameters
    ----------
    fit
        The output of :func:`pydeseq2.stats.fit_local_regression`.
    features
        A 1D array of data points to predict the targets of.

    Returns
    -------
    Predicted values of targets.
    """
    vertices, values, slopes = fit["vertices"], fit["values"], fit["slopes"]
    predictions = CubicHermiteSpline(vertices, values, slopes)(features)
    for edge, outside in ((0, features < vertices[0]), (-1, features > vertices[-1])):
        distances = features[outside] - vertices[edge]
        predictions[outside] = values[edge] + slopes[edge] * distances + fit["curvature"] * distances**2
    return predictions
