"""
Optimize the archetypal analysis objective by block coordiante descent.

a) Regularized Nonnegative Least Squares
- Paper: A. Cutler and L. Breiman, “Archetypal analysis,” Technometrics, vol. 36, no. 4, pp. 338-347, 1994, doi: 10.1080/00401706.1994.10485840.


b) Projected Gradients (PCHA)
- Paper: M. Mørup and L. K. Hansen, “Archetypal analysis for machine learning and data mining,” Neurocomputing, vol. 80, pp. 54-63, Mar. 2012, doi: 10.1016/j.neucom.2011.06.033.


c) Adapted Frank-Wolfe algorithm
- Paper: C. Bauckhage, K. Kersting, F. Hoppe, and C. Thurau, “Archetypal analysis as an autoencoder,” presented at the Workshop “New Challenges in Neural Computation” (NC2) 2015, 2015. Accessed: Feb. 10, 2025. [Online]. Available: https://publica.fraunhofer.de/handle/publica/393337


Code adapted from
a) https://github.com/nichohelmut/football_results/blob/master/clustering/clustering.py
b) https://github.com/atmguille/archetypal-analysis (by Guillermo García Cobo)
"""

import numpy as np
from numba import jit, prange
from scipy.optimize import nnls

from .schema import LAMBDA


def _inspect_array(arr: np.ndarray) -> dict:
    """
    Return key properties of a NumPy array.

    Parameters
    ----------
    arr : np.ndarray
        The array to inspect.

    Returns
    -------
    dict
        Dictionary containing dtype, ndim, layout, writeability, and alignment.
    """
    layout = "C" if arr.flags["C_CONTIGUOUS"] else "F" if arr.flags["F_CONTIGUOUS"] else "A"
    return {
        "dtype": str(arr.dtype),
        "ndim": arr.ndim,
        "layout": layout,
        "read_only": not arr.flags["WRITEABLE"],
        "aligned": arr.flags["ALIGNED"],
    }


@jit(nopython=True, cache=True, fastmath=True)  # pragma: no cover
def _compute_RSS_AZ(X, A, Z):
    diff = X - np.dot(A, Z)
    return np.sum(diff * diff)


@jit(nopython=True, cache=True, fastmath=True)  # pragma: no cover
def _compute_RSS_ABX(X, A, B, WX):
    diff = WX - np.dot(A, np.dot(B, X))
    return np.sum(diff * diff)


@jit(nopython=True, cache=True, fastmath=True)  # pragma: no cover
def _compute_RSS_ABXalpha(X, A, B, WX, alpha):
    alpha_B = alpha[:, None] * B
    diff = WX - np.dot(A, np.dot(alpha_B, X))
    return np.sum(diff * diff)


@jit(nopython=True, cache=True, fastmath=True)  # pragma: no cover
def _step_and_normalize_rows(prev_M: np.ndarray, G: np.ndarray, mu: np.float32) -> np.ndarray:
    n_rows, n_cols = prev_M.shape
    out = np.empty_like(prev_M)
    for i in range(n_rows):
        row_sum = np.float32(0.0)
        for j in range(n_cols):
            val = prev_M[i, j] - mu * G[i, j]
            if val > np.float32(0.0):
                out[i, j] = val
                row_sum += val
            else:
                out[i, j] = np.float32(0.0)
        if row_sum > np.float32(0.0):
            inv_sum = np.float32(1.0) / row_sum
            for j in range(n_cols):
                out[i, j] *= inv_sum
        else:
            for j in range(n_cols):
                out[i, j] = prev_M[i, j]
    return out


def _center_XZ_for_simplex_A(X: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Translate X and Z by the float64 centroid of Z (invariant on the probability simplex)."""
    Z64 = np.asarray(Z, dtype=np.float64)
    z_mean = Z64.mean(axis=0, keepdims=True)
    X_c = np.ascontiguousarray(np.asarray(X, dtype=np.float64) - z_mean, dtype=np.float32)
    Z_c = np.ascontiguousarray(Z64 - z_mean, dtype=np.float32)
    return X_c, Z_c


def _compute_A_regularized_nnls(
    X: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray | None = None,
    derivative_max_iter: int | np.int32 | None = None,
    line_search_max_iter: int | np.int32 | None = None,
    rel_tol_ls: float | np.float32 | None = None,
    rel_tol_conv: float | np.float32 | None = None,
) -> np.ndarray:
    del A, derivative_max_iter, line_search_max_iter, rel_tol_ls, rel_tol_conv
    Z64 = np.asarray(Z, dtype=np.float64)
    z_mean = Z64.mean(axis=0, keepdims=True)
    X64 = np.asarray(X, dtype=np.float64) - z_mean
    Z_c64 = Z64 - z_mean
    # huge_constant is added as a new column to account for simplex sum-to-one constraint
    X_padded = np.hstack([X64, np.full((X64.shape[0], 1), LAMBDA, dtype=np.float64)])
    Zt_padded = np.vstack([Z_c64.T, np.full((1, Z_c64.shape[0]), LAMBDA, dtype=np.float64)])

    # Use non-negative least squares to solve the optimization problem
    A_out = np.array(
        [nnls(A=Zt_padded, b=X_padded[n, :], maxiter=5 * Zt_padded.shape[1])[0] for n in range(X64.shape[0])]
    )
    return A_out.astype(np.float32)


def _compute_B_regularized_nnls(
    X: np.ndarray,
    WX: np.ndarray,
    A: np.ndarray,
    B: np.ndarray | None = None,
    alpha: np.ndarray | None = None,
    derivative_max_iter: int | np.int32 | None = None,
    line_search_max_iter: int | np.int32 | None = None,
    rel_tol_ls: float | np.float32 | None = None,
    rel_tol_conv: float | np.float32 | None = None,
) -> np.ndarray:
    del derivative_max_iter, line_search_max_iter, rel_tol_ls, rel_tol_conv
    assert (WX.shape[0] == A.shape[0]) and (WX.shape[1] == X.shape[1])
    if B is not None:
        assert (B.shape[0] == A.shape[1]) and (B.shape[1] == X.shape[0])

    X64 = np.asarray(X, dtype=np.float64)
    Z = np.linalg.lstsq(a=np.asarray(A, dtype=np.float64), b=np.asarray(WX, dtype=np.float64), rcond=None)[0]
    Z_padded = np.hstack([Z, np.full((Z.shape[0], 1), LAMBDA, dtype=np.float64)])
    ones_row = np.full((1, X64.shape[0]), LAMBDA, dtype=np.float64)
    if alpha is None:
        Xt_padded = np.vstack([X64.T, ones_row])
        B_out = np.array(
            [nnls(A=Xt_padded, b=Z_padded[k, :], maxiter=5 * Xt_padded.shape[1])[0] for k in range(Z.shape[0])]
        )
    else:
        B_rows = []
        for k in range(Z.shape[0]):
            Xt_padded_k = np.vstack([float(alpha[k]) * X64.T, ones_row])
            B_rows.append(nnls(A=Xt_padded_k, b=Z_padded[k, :], maxiter=5 * Xt_padded_k.shape[1])[0])
        B_out = np.array(B_rows)
    return B_out.astype(np.float32)


def _compute_A_projected_gradients(
    X: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray,
    derivative_max_iter: int | np.int32 = 80,
    line_search_max_iter: int | np.int32 = 20,
    rel_tol_ls: float | np.float32 = 0.0,
    rel_tol_conv: float | np.float32 = 1e-4,
) -> np.ndarray:
    """Updates the A matrix given the data matrix X and the archetypes Z.

    A is the matrix that provides the best convex approximation of X by Z.

    Parameters
    ----------
    X : numpy 2d-array
        Data matrix with shape (n_samples, n_features).

    Z : numpy 2d-array
        Archetypes matrix with shape (n_archetypes, n_features).

    A : numpy 2d-array
        A matrix with shape (n_samples, n_archetypes).

    derivative_max_iter: int
        Maximum number of steps for optimization

    Returns
    -------
    A : numpy 2d-array
        Updated A matrix with shape (n_samples, n_archetypes).
    """
    # check and other things
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)

    # ensure correct data type for parameters
    derivative_max_iter = np.int32(derivative_max_iter)
    line_search_max_iter = np.int32(line_search_max_iter)
    rel_tol_ls = np.float32(rel_tol_ls)
    rel_tol_conv = np.float32(rel_tol_conv)

    X_c, Z_c = _center_XZ_for_simplex_A(X, Z)
    A_arr = np.ascontiguousarray(A, dtype=np.float32)

    # optimize A
    A = _compute_A_projected_gradients_jit(
        X=X_c,
        Z=Z_c,
        A=A_arr,
        derivative_max_iter=derivative_max_iter,
        line_search_max_iter=line_search_max_iter,
        rel_tol_ls=rel_tol_ls,
        rel_tol_conv=rel_tol_conv,
    )
    return A


@jit(nopython=True, cache=True, fastmath=True)  # pragma: no cover
def _sum_sq_f64(M: np.ndarray) -> np.float64:
    acc = np.float64(0.0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = np.float64(M[i, j])
            acc += v * v
    return acc


@jit(nopython=True, cache=True, fastmath=True)  # pragma: no cover
def _centered_mean_sq_f64(M: np.ndarray) -> np.float64:
    n_rows = M.shape[0]
    n_cols = M.shape[1]
    if n_rows == 0 or n_cols == 0:
        return np.float64(0.0)
    inv_n = np.float64(1.0) / np.float64(n_rows)
    acc = np.float64(0.0)
    for j in range(n_cols):
        s = np.float64(0.0)
        for i in range(n_rows):
            s += np.float64(M[i, j])
        mean_j = s * inv_n
        for i in range(n_rows):
            d = np.float64(M[i, j]) - mean_j
            acc += d * d
    return acc / np.float64(n_rows * n_cols)


@jit(nopython=True, cache=True, fastmath=True)  # pragma: no cover
def _compute_A_projected_gradients_jit(
    X: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray,
    derivative_max_iter: np.int32,
    line_search_max_iter: np.int32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    # terms that can be pre-computed
    XZT = np.dot(X, Z.T)
    ZZT = np.dot(Z, Z.T)

    k_arch = ZZT.shape[0]
    c_trace = np.float64(0.0)
    sum_all = np.float64(0.0)
    for i in range(k_arch):
        c_trace += np.float64(ZZT[i, i])
        for j in range(k_arch):
            sum_all += np.float64(ZZT[i, j])
    mean_z_sq = (c_trace - sum_all / np.float64(max(k_arch, 1))) / np.float64(max(k_arch, 1))
    mu = np.float32(1.0)
    if mean_z_sq > 1e3 or (mean_z_sq > 1e-35 and mean_z_sq < 0.1):
        mu = np.float32(min(max(1.0 / mean_z_sq, 1e-30), 1e30))
    min_mu = np.float32(1e-35)
    rss_floor = np.float32(min(max(1e-9 * _sum_sq_f64(X), 1e-35), 1e30))

    for _ in range(derivative_max_iter):
        # make sure to multiply things in the right order to keep matrix sizes minimal
        G = np.float32(2.0) * (np.dot(A, ZZT) - XZT)  # G has shape N x K
        G = G - np.sum(A * G, axis=1)[:, None]  # chain rule of projection
        # G *= np.sign(np.maximum(A, 0))  # chain rule of ReLU, not necessary since the corresponding elements in A are set to 0

        # line search for optimal step size
        prev_RSS = _compute_RSS_AZ(X=X, A=A, Z=Z)
        prev_A = A
        accepted = False
        accepted_mu = mu
        ls_bound = prev_RSS * (np.float32(1.0) + rel_tol_ls)
        for _ in range(line_search_max_iter):
            A = _step_and_normalize_rows(prev_M=prev_A, G=G, mu=mu)
            RSS = _compute_RSS_AZ(X=X, A=A, Z=Z)
            if RSS <= ls_bound:
                accepted_mu = mu
                mu *= np.float32(1.2)
                accepted = True
                break
            else:
                mu *= np.float32(0.5)
                if mu < min_mu:
                    break

        if not accepted:
            A = prev_A
            if mu < min_mu:
                break
            continue

        # check for convergence (guarding against symmetric quadratic-valley overshoot)
        denom = prev_RSS if prev_RSS > rss_floor else rss_floor
        if (np.abs(prev_RSS - RSS) / denom) < rel_tol_conv:
            half_mu = np.float32(0.5) * accepted_mu
            if half_mu >= min_mu:
                A_half = _step_and_normalize_rows(prev_M=prev_A, G=G, mu=half_mu)
                RSS_half = _compute_RSS_AZ(X=X, A=A_half, Z=Z)
                if RSS_half < RSS and (np.abs(prev_RSS - RSS_half) / denom) >= rel_tol_conv:
                    A = A_half
                    mu = half_mu
                    continue
            break
    return A


def _compute_B_projected_gradients(
    X: np.ndarray,
    WX: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    alpha: np.ndarray = None,  # type: ignore[assignment]
    derivative_max_iter: int | np.int32 = 40,
    line_search_max_iter: int | np.int32 = 40,
    rel_tol_ls: float | np.float32 = 0.0,
    rel_tol_conv: float | np.float32 = 1e-4,
) -> np.ndarray:
    """Updates the B matrix given the data matrix X and the A matrix.

    Parameters
    ----------
    X : numpy 2d-array
        Data matrix with shape (n_samples, n_features).

    WX : numpy 2d-array, default None
        Weighted data matrix with shape (n_samples, n_features).

    A : numpy 2d-array
        A matrix with shape (n_samples, n_archetypes).

    B : numpy 2d-array
        B matrix with shape (n_archetypes, n_samples).

    alpha : numpy 1d-array
        alpha vector with shape (n_archetypes,)

    derivative_max_iter: int
        Maximum number of steps for gradient descent

    line_search_max_iter: int
        Maximum number of line search iterations

    Returns
    -------
    B : numpy 2d-array
        Updated B matrix with shape (n_archetypes, n_samples).
    """
    # checks
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)

    # ensure correct data type for parameters
    derivative_max_iter = np.int32(derivative_max_iter)
    line_search_max_iter = np.int32(line_search_max_iter)
    rel_tol_ls = np.float32(rel_tol_ls)
    rel_tol_conv = np.float32(rel_tol_conv)

    # checks
    assert (WX.shape[0] == A.shape[0]) and (B.shape[1] == X.shape[0]) and (WX.shape[1] == X.shape[1])

    if alpha is None:
        B = _compute_B_projected_gradients_jit(
            X=X,
            WX=WX,
            A=A,
            B=B,
            derivative_max_iter=derivative_max_iter,
            line_search_max_iter=line_search_max_iter,
            rel_tol_ls=rel_tol_ls,
            rel_tol_conv=rel_tol_conv,
        )
    else:
        B = _compute_alpha_B_projected_gradients_jit(
            X=X,
            WX=WX,
            A=A,
            B=B,
            alpha=alpha,
            derivative_max_iter=derivative_max_iter,
            line_search_max_iter=line_search_max_iter,
            rel_tol_ls=rel_tol_ls,
            rel_tol_conv=rel_tol_conv,
        )
    return B


@jit(nopython=True, cache=True, fastmath=True)  # pragma: no cover
def _compute_B_projected_gradients_jit(
    X: np.ndarray,
    WX: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    derivative_max_iter: np.int32,
    line_search_max_iter: np.int32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    # initialize learning rates
    x_var = _centered_mean_sq_f64(X)
    mu = np.float32(1.0)
    if x_var > 1e2 or (x_var > 1e-35 and x_var < 0.1):
        mu = np.float32(min(max(1.0 / x_var, 1e-30), 1e30))
    min_mu = np.float32(1e-35)
    rss_floor = np.float32(min(max(1e-9 * _sum_sq_f64(WX), 1e-35), 1e30))

    # terms that can be pre-computed
    AT_WX_XT = np.dot(np.dot(A.T, WX), X.T)
    AT_A = np.dot(A.T, A)

    ND = np.float32(WX.shape[0] * WX.shape[1])

    for _ in range(derivative_max_iter):
        # make sure to multiply things in the right order to keep matrix sizes minimal
        G = np.float32(2.0) * (np.dot(np.dot(AT_A, np.dot(B, X)), X.T) - AT_WX_XT)  # G has shape K x N
        G /= ND  # normalize the gradient
        G = G - np.sum(B * G, axis=1)[:, None]  # chain rule of projection

        # line search for optimal step size
        prev_RSS = _compute_RSS_ABX(X=X, A=A, B=B, WX=WX)
        prev_B = B
        accepted = False
        ls_bound = prev_RSS * (np.float32(1.0) + rel_tol_ls)
        for _ in range(line_search_max_iter):
            B = _step_and_normalize_rows(prev_M=prev_B, G=G, mu=mu)
            RSS = _compute_RSS_ABX(X=X, A=A, B=B, WX=WX)
            if RSS <= ls_bound:
                mu *= np.float32(1.2)
                accepted = True
                break
            else:
                mu *= np.float32(0.5)
                if mu < min_mu:
                    break

        if not accepted:
            B = prev_B
            if mu < min_mu:
                break
            continue

        # check for convergence
        denom = prev_RSS if prev_RSS > rss_floor else rss_floor
        if (np.abs(prev_RSS - RSS) / denom) < rel_tol_conv:
            break
    return B


@jit(nopython=True, cache=True, fastmath=True)  # pragma: no cover
def _compute_alpha_B_projected_gradients_jit(
    X: np.ndarray,
    WX: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    alpha: np.ndarray,
    derivative_max_iter: np.int32,
    line_search_max_iter: np.int32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    # initialize learning rates
    x_var = _centered_mean_sq_f64(X)
    mu = np.float32(1.0)
    if x_var > 1e2 or (x_var > 1e-35 and x_var < 0.1):
        mu = np.float32(min(max(1.0 / x_var, 1e-30), 1e30))
    min_mu = np.float32(1e-35)
    rss_floor = np.float32(min(max(1e-9 * _sum_sq_f64(WX), 1e-35), 1e30))

    # terms that can be pre-computed
    alpha_A = alpha[None, :] * A
    AT_WX_XT = np.dot(np.dot(alpha_A.T, WX), X.T)
    alpha_AT_A_alpha = np.dot(alpha_A.T, alpha_A)

    ND = np.float32(WX.shape[0] * WX.shape[1])

    for _ in range(derivative_max_iter):
        # make sure to multiply things in the right order to keep matrix sizes minimal
        G = np.float32(2.0) * (np.dot(np.dot(alpha_AT_A_alpha, np.dot(B, X)), X.T) - AT_WX_XT)  # G has shape K x N
        G /= ND
        G = G - np.sum(B * G, axis=1)[:, None]  # chain rule of projection

        # line search for optimal step size
        prev_RSS = _compute_RSS_ABXalpha(X=X, A=A, B=B, WX=WX, alpha=alpha)
        prev_B = B
        accepted = False
        ls_bound = prev_RSS * (np.float32(1.0) + rel_tol_ls)
        for _ in range(line_search_max_iter):
            B = _step_and_normalize_rows(prev_M=prev_B, G=G, mu=mu)
            RSS = _compute_RSS_ABXalpha(X=X, A=A, B=B, WX=WX, alpha=alpha)
            if RSS <= ls_bound:
                mu *= np.float32(1.2)
                accepted = True
                break
            else:
                mu *= np.float32(0.5)
                if mu < min_mu:
                    break

        if not accepted:
            B = prev_B
            if mu < min_mu:
                break
            continue

        # check for convergence
        denom = prev_RSS if prev_RSS > rss_floor else rss_floor
        if (np.abs(prev_RSS - RSS) / denom) < rel_tol_conv:
            break
    return B


@jit(nopython=True, cache=True, fastmath=True)  # pragma: no cover
def _add_argmins_per_row(mtx, argmins, mu):
    for idx in range(len(argmins)):
        mtx[idx, argmins[idx]] += mu
    return mtx


# NOTE: can lead to kernel crashed in Jupyter notebooks...
@jit(nopython=True, cache=True, fastmath=True)  # pragma: no cover
def _add_argmins_per_row_p(mtx, argmins, mu):
    for idx in prange(len(argmins)):
        mtx[idx, argmins[idx]] += mu
    return mtx


def _compute_A_frank_wolfe(
    X: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray,
    derivative_max_iter: int | np.int32 = 80,
    line_search_max_iter: int | np.int32 = 20,
    rel_tol_ls: float | np.float32 = 0.0,
    rel_tol_conv: float | np.float32 = 1e-4,
) -> np.ndarray:
    # check and other things
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)

    # ensure correct data type for parameters
    derivative_max_iter = np.int32(derivative_max_iter)
    line_search_max_iter = np.int32(line_search_max_iter)
    rel_tol_ls = np.float32(rel_tol_ls)
    rel_tol_conv = np.float32(rel_tol_conv)

    X_c, Z_c = _center_XZ_for_simplex_A(X, Z)
    A_arr = np.ascontiguousarray(A, dtype=np.float32)

    # optimize A
    A = _compute_A_frank_wolfe_jit(
        X=X_c,
        Z=Z_c,
        A=A_arr,
        derivative_max_iter=derivative_max_iter,
        line_search_max_iter=line_search_max_iter,
        rel_tol_ls=rel_tol_ls,
        rel_tol_conv=rel_tol_conv,
    )
    return A


@jit(nopython=True, cache=True, fastmath=True)  # pragma: no cover
def _compute_A_frank_wolfe_jit(
    X: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray,
    derivative_max_iter: np.int32,
    line_search_max_iter: np.int32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    # terms that can be pre-computed
    XZT = np.dot(X, Z.T)
    ZZT = np.dot(Z, Z.T)

    for iter in range(derivative_max_iter):
        # frank wolfe step size
        mu = np.float32(2 / (iter + 2))

        # compute the gradient
        G = np.float32(2.0) * (np.dot(A, ZZT) - XZT)  # G has shape N x K

        # for each sample, get the archetype column with the most negative gradient
        argmins = np.argmin(G, axis=1)

        # line search
        prev_RSS = _compute_RSS_AZ(X=X, A=A, Z=Z)
        prev_A = A
        accepted = False
        ls_bound = prev_RSS * (np.float32(1.0) + rel_tol_ls)
        for _ in range(line_search_max_iter):
            A = (np.float32(1.0) - mu) * prev_A
            A = _add_argmins_per_row(mtx=A, argmins=argmins, mu=mu)
            RSS = _compute_RSS_AZ(X=X, A=A, Z=Z)
            if RSS <= ls_bound:
                accepted = True
                break
            else:
                mu *= np.float32(0.5)

        if not accepted:
            A = prev_A
            break

        # check for convergence
        if (np.abs(prev_RSS - RSS) / (prev_RSS + 1e-9)) < rel_tol_conv:
            break
    return A


def _compute_B_frank_wolfe(
    X: np.ndarray,
    WX: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    alpha: np.ndarray = None,  # type: ignore[assignment]
    derivative_max_iter: int | np.int32 = 80,
    line_search_max_iter: int | np.int32 = 40,
    rel_tol_ls: float | np.float32 = 0.0,
    rel_tol_conv: float | np.float32 = 1e-4,
) -> np.ndarray:
    """Updates the B matrix given the data matrix X and the A matrix.

    Parameters
    ----------
    X : numpy 2d-array
        Data matrix with shape (n_samples, n_features).

    WX : numpy 2d-array, default None
        Weighted data matrix with shape (n_samples, n_features).

    A : numpy 2d-array
        A matrix with shape (n_samples, n_archetypes).

    B : numpy 2d-array
        B matrix with shape (n_archetypes, n_samples).

    alpha : numpy 1d-array
        alpha vector with shape (n_archetypes,)

    derivative_max_iter: int
        Maximum number of steps for gradient descent

    line_search_max_iter: int
        Maximum number of line search iterations

    Returns
    -------
    B : numpy 2d-array
        Updated B matrix with shape (n_archetypes, n_samples).
    """
    # checks
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)

    # ensure correct data type for parameters
    derivative_max_iter = np.int32(derivative_max_iter)
    line_search_max_iter = np.int32(line_search_max_iter)
    rel_tol_ls = np.float32(rel_tol_ls)
    rel_tol_conv = np.float32(rel_tol_conv)

    # checks
    assert (WX.shape[0] == A.shape[0]) and (B.shape[1] == X.shape[0]) and (WX.shape[1] == X.shape[1])

    if alpha is None:
        B = _compute_B_frank_wolfe_jit(
            X=X,
            WX=WX,
            A=A,
            B=B,
            derivative_max_iter=derivative_max_iter,
            line_search_max_iter=line_search_max_iter,
            rel_tol_ls=rel_tol_ls,
            rel_tol_conv=rel_tol_conv,
        )
    else:
        B = _compute_alpha_B_frank_wolfe_jit(
            X=X,
            WX=WX,
            A=A,
            B=B,
            alpha=alpha,
            derivative_max_iter=derivative_max_iter,
            line_search_max_iter=line_search_max_iter,
            rel_tol_ls=rel_tol_ls,
            rel_tol_conv=rel_tol_conv,
        )
    return B


@jit(nopython=True, cache=True, fastmath=True)  # pragma: no cover
def _compute_B_frank_wolfe_jit(
    X: np.ndarray,
    WX: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    derivative_max_iter: np.int32,
    line_search_max_iter: np.int32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    # terms that can be pre-computed
    AT_WX_XT = np.dot(np.dot(A.T, WX), X.T)
    AT_A = np.dot(A.T, A)

    for iter in range(derivative_max_iter):
        # frank wolfe step size
        mu = np.float32(2 / (iter + 2))

        # compute the gradient
        G = np.float32(2.0) * (np.dot(np.dot(AT_A, np.dot(B, X)), X.T) - AT_WX_XT)  # G has shape K x N

        # for each archetype, get the sample column with the most negative gradient
        argmins = np.argmin(G, axis=1)

        # line search for optimal step size
        prev_RSS = _compute_RSS_ABX(X=X, A=A, B=B, WX=WX)
        prev_B = B
        accepted = False
        ls_bound = prev_RSS * (np.float32(1.0) + rel_tol_ls)
        for _ in range(line_search_max_iter):
            B = (np.float32(1.0) - mu) * prev_B
            B = _add_argmins_per_row(mtx=B, argmins=argmins, mu=mu)
            RSS = _compute_RSS_ABX(X=X, A=A, B=B, WX=WX)
            if RSS <= ls_bound:
                accepted = True
                break
            else:
                mu *= np.float32(0.5)

        if not accepted:
            B = prev_B
            break

        # check for convergence
        if (np.abs(prev_RSS - RSS) / (prev_RSS + 1e-9)) < rel_tol_conv:
            break
    return B


@jit(nopython=True, cache=True, fastmath=True)  # pragma: no cover
def _compute_alpha_B_frank_wolfe_jit(
    X: np.ndarray,
    WX: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    alpha: np.ndarray,
    derivative_max_iter: np.int32,
    line_search_max_iter: np.int32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    # terms that can be pre-computed
    alpha_A = alpha[None, :] * A
    AT_WX_XT = np.dot(np.dot(alpha_A.T, WX), X.T)
    AT_A = np.dot(alpha_A.T, alpha_A)

    for iter in range(derivative_max_iter):
        # frank wolfe step size
        mu = np.float32(2 / (iter + 2))

        # compute the gradient
        G = np.float32(2.0) * (np.dot(np.dot(AT_A, np.dot(B, X)), X.T) - AT_WX_XT)  # G has shape K x N

        # for each archetype, get the sample column with the most negative gradient
        argmins = np.argmin(G, axis=1)

        # line search for optimal step size
        prev_RSS = _compute_RSS_ABXalpha(X=X, A=A, B=B, WX=WX, alpha=alpha)
        prev_B = B
        accepted = False
        ls_bound = prev_RSS * (np.float32(1.0) + rel_tol_ls)
        for _ in range(line_search_max_iter):
            B = (np.float32(1.0) - mu) * prev_B
            B = _add_argmins_per_row(mtx=B, argmins=argmins, mu=mu)
            RSS = _compute_RSS_ABXalpha(X=X, A=A, B=B, WX=WX, alpha=alpha)
            if RSS <= ls_bound:
                accepted = True
                break
            else:
                mu *= np.float32(0.5)

        if not accepted:
            B = prev_B
            break

        # check for convergence
        if (np.abs(prev_RSS - RSS) / (prev_RSS + 1e-9)) < rel_tol_conv:
            break
    return B


def _compute_alpha(
    X: np.ndarray,
    WX: np.ndarray,
    B: np.ndarray,
    A: np.ndarray,
    alpha: np.ndarray,
    delta: float | np.float32,
    derivative_max_iter: int | np.int32 = 1,
    line_search_max_iter: int | np.int32 = 10,
    rel_tol_ls: float | np.float32 = 0.0,
    rel_tol_conv: float | np.float32 = 1e-4,
) -> np.ndarray:
    """Updates the alpha vector given the data matrix X, B, and A."""
    # check and other things
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)

    # ensure correct data type for parameters
    delta = np.float32(delta)
    derivative_max_iter = np.int32(derivative_max_iter)
    line_search_max_iter = np.int32(line_search_max_iter)
    rel_tol_ls = np.float32(rel_tol_ls)
    rel_tol_conv = np.float32(rel_tol_conv)

    # checks
    assert (WX.shape[0] == A.shape[0]) and (B.shape[1] == X.shape[0]) and (WX.shape[1] == X.shape[1])

    # optimize alpha
    alpha = _compute_alpha_jit(
        X=X,
        WX=WX,
        B=B,
        A=A,
        alpha=alpha,
        delta=delta,
        derivative_max_iter=derivative_max_iter,
        line_search_max_iter=line_search_max_iter,
        rel_tol_ls=rel_tol_ls,
        rel_tol_conv=rel_tol_conv,
    )
    return alpha


@jit(nopython=True, cache=True, fastmath=True)  # pragma: no cover
def _compute_alpha_jit(
    X: np.ndarray,
    WX: np.ndarray,
    B: np.ndarray,
    A: np.ndarray,
    alpha: np.ndarray,
    delta: np.float32,
    derivative_max_iter: np.int32,
    line_search_max_iter: np.int32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    # terms that can be pre-computed
    AT_A = np.dot(A.T, A)
    B_X = np.dot(B, X)
    AT_WX = np.dot(A.T, WX)

    bx_var = _sum_sq_f64(B_X) / np.float64(max(B_X.size, 1))
    mu = np.float32(1.0)
    if bx_var > 1e2 or (bx_var > 1e-35 and bx_var < 0.1):
        mu = np.float32(min(max(1.0 / bx_var, 1e-30), 1e30))
    min_mu = np.float32(1e-35)
    rss_floor = np.float32(min(max(1e-9 * _sum_sq_f64(WX), 1e-35), 1e30))

    ND = np.float32(WX.shape[0] * WX.shape[1])

    for _ in range(derivative_max_iter):
        alpha_B_X = alpha[:, None] * B_X
        # compute the gradient wrt alpha
        G_alpha = np.float32(2.0) * np.sum((np.dot(AT_A, alpha_B_X) - AT_WX) * B_X, axis=1)

        G_alpha /= ND

        # same as above, but computing the full matrix is slower:
        # G_alpha = np.float32(2.0) * np.diag(np.dot(AT_A, np.dot(alpha_B_X, B_X.T)) - np.dot(AT_WX, B_X.T))  # G has shape K

        # line search for optimal step size
        prev_RSS = _compute_RSS_ABXalpha(X=X, A=A, B=B, WX=WX, alpha=alpha)
        prev_alpha = alpha
        accepted = False
        ls_bound = prev_RSS * (np.float32(1.0) + rel_tol_ls)
        for _ in range(line_search_max_iter):
            alpha = prev_alpha - mu * G_alpha
            # projection step
            alpha[alpha < (1 - delta)] = 1 - delta
            alpha[alpha > (1 + delta)] = 1 + delta
            RSS = _compute_RSS_ABXalpha(X=X, A=A, B=B, WX=WX, alpha=alpha)
            if RSS <= ls_bound:
                mu *= np.float32(1.2)
                accepted = True
                break
            else:
                mu *= np.float32(0.5)
                if mu < min_mu:
                    break

        if not accepted:
            alpha = prev_alpha
            if mu < min_mu:
                break
            continue

        # check for convergence
        denom = prev_RSS if prev_RSS > rss_floor else rss_floor
        if (np.abs(prev_RSS - RSS) / denom) < rel_tol_conv:
            break
    return alpha
