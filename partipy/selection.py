import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, pinvh


def _invert_SPD_mtx(mtx: np.ndarray) -> np.ndarray:
    try:
        c, lower = cho_factor(mtx)
        identity = np.eye(mtx.shape[0], dtype=mtx.dtype)
        return cho_solve((c, lower), identity)
    except LinAlgError:
        return pinvh(mtx)


def _compute_covariance_efficiency(X: np.ndarray, X_tilde: np.ndarray) -> float:
    n_features = X.shape[1]
    X_cov = np.atleast_2d(np.cov(X, rowvar=False, bias=True)).astype(np.float64)
    X_tilde_cov = np.atleast_2d(np.cov(X_tilde, rowvar=False, bias=True)).astype(np.float64)
    assert X_cov.shape == (n_features, n_features)
    assert X_tilde_cov.shape == (n_features, n_features)
    try:
        c, lower = cho_factor(X_cov)
        effic = float(np.trace(cho_solve((c, lower), X_tilde_cov)))
    except LinAlgError:
        effic = float(np.trace(X_tilde_cov @ pinvh(X_cov)))
    return max(effic, float(np.finfo(np.float64).eps))


def compute_IC_approx(X: np.ndarray, X_tilde: np.ndarray, n_archetypes: int) -> float:
    """
    Compute approximate information-theoretic criterion to assess goodness-of-fit.

    Reference: Suleman, A., 2017. Validation of archetypal analysis, 2017 IEEE International Conference on Fuzzy Systems (FUZZ-IEEE), pp. 1-6. https://doi.org/10.1109/FUZZ-IEEE.2017.8015385
    (see Equation 13)

    Parameters
    ----------
    X : np.ndarray
        Data matrix of shape (n_samples, n_features).
    X_tilde : np.ndarray
        Approximation of data matrix by archetypal analysis, i.e. ``X_tilde = A B X = A Z``.
    n_archetypes : int
        Number of archetypes.

    Returns
    -------
    IC : float
        Approximate information criterion value.
    """
    assert X.shape == X_tilde.shape
    n_samples, n_features = X.shape
    diff = np.asarray(X, dtype=np.float64) - np.asarray(X_tilde, dtype=np.float64)
    mse = max(float(np.sum(diff * diff)) / float(n_samples * n_features), float(np.finfo(np.float64).tiny))
    effic = _compute_covariance_efficiency(X=X, X_tilde=X_tilde)
    IC = float(np.log(mse) + 2.0 * ((2 * n_archetypes - 1) / effic))
    return IC


def compute_IC(X: np.ndarray, X_tilde: np.ndarray, n_archetypes: int) -> float:
    """
    Compute information-theoretic criterion to assess goodness-of-fit.

    Reference: Suleman, A., 2017. Validation of archetypal analysis, 2017 IEEE International Conference on Fuzzy Systems (FUZZ-IEEE), pp. 1-6. https://doi.org/10.1109/FUZZ-IEEE.2017.8015385
    (see Equation 12)

    Parameters
    ----------
    X : np.ndarray
        Data matrix of shape (n_samples, n_features).
    X_tilde : np.ndarray
        Approximation of data matrix by archetypal analysis, i.e. ``X_tilde = A B X = A Z``.
    n_archetypes : int
        Number of archetypes.

    Returns
    -------
    IC : float
        Information criterion value.
    """
    assert X.shape == X_tilde.shape
    n_samples, n_features = X.shape
    diff = np.asarray(X, dtype=np.float64) - np.asarray(X_tilde, dtype=np.float64)
    mse = max(float(np.sum(diff * diff)) / float(n_samples * n_features), float(np.finfo(np.float64).tiny))
    effic = _compute_covariance_efficiency(X=X, X_tilde=X_tilde)
    K_mu = n_samples * (n_archetypes - 1)
    K_beta = n_archetypes * (n_samples - 1)
    IC = float(np.log(mse) + 2.0 * ((K_mu + K_beta + 1) / (n_samples * effic)))
    return IC
