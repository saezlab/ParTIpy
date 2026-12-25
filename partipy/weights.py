from typing import Literal, overload

import numpy as np


def _estimate_residual_scale(l2_norm: np.ndarray, epsilon: float = 1e-6) -> float:
    """Estimate a high-breakdown, scale-equivariant residual scale for polytope residuals."""
    if l2_norm.size == 0:
        return max(float(epsilon), 1e-12)
    q85 = float(np.quantile(l2_norm, 0.85))
    floor = max(float(epsilon), 0.1 * q85)
    ext_mask = (l2_norm > floor) & (l2_norm <= max(q85, floor))
    if bool(np.any(ext_mask)):
        scale = float(np.median(l2_norm[ext_mask]))
    else:
        scale = q85
    return max(scale, float(epsilon), 1e-12)


@overload
def compute_bisquare_weights(
    R: np.ndarray,
    epsilon: float = ...,
    *,
    return_loss: Literal[False] = ...,
    scale: float | None = ...,
) -> np.ndarray: ...


@overload
def compute_bisquare_weights(
    R: np.ndarray,
    epsilon: float = ...,
    *,
    return_loss: Literal[True],
    scale: float | None = ...,
) -> tuple[np.ndarray, float]: ...


def compute_bisquare_weights(
    R: np.ndarray,
    epsilon: float = 1e-6,
    *,
    return_loss: bool = False,
    scale: float | None = None,
) -> np.ndarray | tuple[np.ndarray, float]:
    """
    Compute Tukey's bisquare (biweight) weights for robust estimation based on Euclidean residual magnitudes.

    For each data point, the Euclidean (l2) norm of the residual vector is computed.
    A robust scale parameter is estimated from the residual distribution, and the
    cutoff threshold is set to ``c = 6 * scale``. Points with ``||r_i||_2 < c`` receive
    weights ``(1 - (||r_i||_2 / c)^2)^2``; points with ``||r_i||_2 >= c`` receive weight 0.

    References
    ----------
    Eugster, M.J.A., Leisch, F. (2011).
    Weighted and robust archetypal analysis.
    Computational Statistics & Data Analysis, 55(3), 1215-1225.
    https://doi.org/10.1016/j.csda.2010.10.017

    Fox, J., Weisberg, 2013.
    Robust Regression.
    http://users.stat.umn.edu/~sandy/courses/8053/handouts/robust.pdf

    Parameters
    ----------
    R : np.ndarray
        Residual matrix of shape (n_samples, n_features), where each row corresponds
        to the residual vector of a data point.
    epsilon : float, default ``1e-6``
        Minimum scale floor to prevent division by zero on exact zero-residual fits.
    return_loss : bool, default ``False``
        If ``True``, also return the associated Tukey bisquare M-estimator objective value.

    Returns
    -------
    W : np.ndarray or tuple[np.ndarray, float]
        Weight vector of shape (n_samples,) with values in [0, 1], and optionally
        the scalar M-estimator loss when ``return_loss=True``.
    """
    R_arr = np.asarray(R)
    out_dtype = np.float32 if R_arr.dtype == np.float32 else np.float64
    R64 = np.asarray(R_arr, dtype=np.float64)
    l2_norm = np.sqrt(np.sum(np.square(R64), axis=1))
    s = (
        _estimate_residual_scale(l2_norm, epsilon=epsilon)
        if scale is None
        else max(float(scale), float(epsilon), 1e-12)
    )
    c = 6.0 * s
    scaled = l2_norm / c
    W64 = np.zeros_like(l2_norm)
    inlier_mask = scaled < 1.0
    one_minus_u = 1.0 - np.square(scaled[inlier_mask])
    W64[inlier_mask] = np.square(one_minus_u)
    W = W64.astype(out_dtype, copy=False)
    if not return_loss:
        return W
    c_sq_third = (c * c) / 3.0
    loss_vec = np.full(l2_norm.shape, c_sq_third, dtype=np.float64)
    loss_vec[inlier_mask] = c_sq_third * (1.0 - np.power(one_minus_u, 3))
    return W, float(np.sum(loss_vec))


@overload
def compute_huber_weights(
    R: np.ndarray,
    epsilon: float = ...,
    *,
    return_loss: Literal[False] = ...,
    scale: float | None = ...,
) -> np.ndarray: ...


@overload
def compute_huber_weights(
    R: np.ndarray,
    epsilon: float = ...,
    *,
    return_loss: Literal[True],
    scale: float | None = ...,
) -> tuple[np.ndarray, float]: ...


def compute_huber_weights(
    R: np.ndarray,
    epsilon: float = 1e-6,
    *,
    return_loss: bool = False,
    scale: float | None = None,
) -> np.ndarray | tuple[np.ndarray, float]:
    """
    Compute Huber weights for robust estimation based on Euclidean residual magnitudes.

    For each data point, the Euclidean (l2) norm of the residual vector is computed.
    A robust scale parameter ``sigma_hat`` is estimated from the residual distribution,
    and the threshold parameter is set to ``delta = 1.345 * sigma_hat``. Points with
    ``||r_i||_2 <= delta`` receive weight 1, while those above ``delta`` receive weight
    ``delta / ||r_i||_2``.

    References
    ----------
    Huber, P.J. (1964). Robust Estimation of a Location Parameter.
    The Annals of Mathematical Statistics, 35(1), 73-101.
    https://doi.org/10.1214/aoms/1177703732

    Chen, Y., Mairal, J., Harchaoui, Z. (2014).
    Fast and Robust Archetypal Analysis for Representation Learning.
    IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 1478-1485.
    https://doi.org/10.1109/CVPR.2014.192

    Parameters
    ----------
    R : np.ndarray
        Residual matrix of shape (n_samples, n_features), where each row corresponds
        to the residual vector of a data point.
    epsilon : float, default ``1e-6``
        Minimum scale floor to prevent division by zero on exact zero-residual fits.
    return_loss : bool, default ``False``
        If ``True``, also return the associated Huber M-estimator objective value.

    Returns
    -------
    W : np.ndarray or tuple[np.ndarray, float]
        Weight vector of shape (n_samples,) with values in (0, 1], and optionally
        the scalar M-estimator loss when ``return_loss=True``.
    """
    R_arr = np.asarray(R)
    out_dtype = np.float32 if R_arr.dtype == np.float32 else np.float64
    R64 = np.asarray(R_arr, dtype=np.float64)
    l2_norm = np.sqrt(np.sum(np.square(R64), axis=1))
    s = (
        _estimate_residual_scale(l2_norm, epsilon=epsilon)
        if scale is None
        else max(float(scale), float(epsilon), 1e-12)
    )
    sigma_hat = s / 0.6745
    delta = 1.345 * sigma_hat
    W64 = np.ones_like(l2_norm)
    outlier_mask = l2_norm > delta
    W64[outlier_mask] = delta / l2_norm[outlier_mask]
    W = W64.astype(out_dtype, copy=False)
    if not return_loss:
        return W
    loss_vec = np.where(outlier_mask, 2.0 * delta * l2_norm - delta * delta, l2_norm * l2_norm)
    return W, float(np.sum(loss_vec))
