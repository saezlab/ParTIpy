"""
Optimize the archetypal analysis objective by block coordinate descent.

a) Regularized Nonnegative Least Squares
- Paper: A. Cutler and L. Breiman, “Archetypal analysis,” Technometrics, vol. 36, no. 4, pp. 338-347, 1994, doi: 10.1080/00401706.1994.10485840.

b) Projected Gradients (PCHA)
- Paper: M. Mørup and L. K. Hansen, “Archetypal analysis for machine learning and data mining,” Neurocomputing, vol. 80, pp. 54-63, Mar. 2012, doi: 10.1016/j.neucom.2011.06.033.

c) Adapted Frank-Wolfe algorithm
- Paper: C. Bauckhage, K. Kersting, F. Hoppe, and C. Thurau, “Archetypal analysis as an autoencoder,” presented at the Workshop “New Challenges in Neural Computation” (NC2) 2015, 2015. Accessed: Feb. 10, 2025. [Online]. Available: https://publica.fraunhofer.de/handle/publica/393337

d) Active-Set Simplex Quadratic Programming
- Paper: Y. Chen, J. Mairal, and Z. Harchaoui, “Fast and robust archetypal analysis for representation learning,” in 2014 IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 1478-1485, 2014, doi: 10.1109/CVPR.2014.192.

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


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _sum_sq_2d_f64(M: np.ndarray) -> np.float64:
    n_rows, n_cols = M.shape
    acc = np.float64(0.0)
    for i in range(n_rows):
        row_acc = np.float64(0.0)
        for j in range(n_cols):
            v = np.float64(M[i, j])
            row_acc += v * v
        acc += row_acc
    return acc


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_RSS_AZ(X: np.ndarray, A: np.ndarray, Z: np.ndarray) -> np.float32:
    """Compute ||X - A @ Z||_F^2 in L1-cached row blocks without allocating N x D temporaries."""
    n_samples = X.shape[0]
    n_features = X.shape[1]
    block_size = 512
    acc = np.float64(0.0)
    for start in range(0, n_samples, block_size):
        end = start + block_size
        if end > n_samples:
            end = n_samples
        AZ_block = np.dot(A[start:end], Z)
        rows = end - start
        for i in range(rows):
            row_acc = np.float64(0.0)
            for d in range(n_features):
                diff = np.float64(X[start + i, d]) - np.float64(AZ_block[i, d])
                row_acc += diff * diff
            acc += row_acc
    return np.float32(acc)


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_RSS_ABX(X: np.ndarray, A: np.ndarray, B: np.ndarray, WX: np.ndarray) -> np.float32:
    Z = np.dot(B, X)
    return _compute_RSS_AZ(WX, A, Z)


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_RSS_ABXalpha(X: np.ndarray, A: np.ndarray, B: np.ndarray, WX: np.ndarray, alpha: np.ndarray) -> np.float32:
    Z = alpha[:, None] * np.dot(B, X)
    return _compute_RSS_AZ(WX, A, Z)


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _step_and_normalize_rows(prev_M: np.ndarray, G: np.ndarray, mu: np.float32) -> np.ndarray:
    out = np.empty_like(prev_M)
    _step_and_normalize_rows_into(prev_M, G, mu, out)
    return out


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _step_and_normalize_rows_into(prev_M: np.ndarray, G: np.ndarray, mu: np.float32, out: np.ndarray) -> None:
    n_rows, n_cols = prev_M.shape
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


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _eval_quad_A(A: np.ndarray, XZT: np.ndarray, ZZT64: np.ndarray) -> np.float64:
    """Evaluate <A^T A, Z Z^T> - 2 <A, X Z^T> in float64 without N x D allocations."""
    ATA = np.dot(A.T, A)
    k_dim = ZZT64.shape[0]
    quad = np.float64(0.0)
    for r in range(k_dim):
        for c in range(k_dim):
            quad += np.float64(ATA[r, c]) * ZZT64[r, c]
    n_rows = A.shape[0]
    lin = np.float64(0.0)
    for i in range(n_rows):
        row_lin = np.float64(0.0)
        for k in range(k_dim):
            row_lin += np.float64(A[i, k]) * np.float64(XZT[i, k])
        lin += row_lin
    return quad - np.float64(2.0) * lin


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _project_grad_A_inplace(A: np.ndarray, H: np.ndarray, XZT: np.ndarray) -> None:
    """Transform H = A @ ZZT in-place into tangent-projected gradient G = 2*(H - XZT) - <A, G>."""
    n_rows, n_cols = A.shape
    for i in range(n_rows):
        dot_ag = np.float32(0.0)
        for j in range(n_cols):
            g_ij = np.float32(2.0) * (H[i, j] - XZT[i, j])
            H[i, j] = g_ij
            dot_ag += A[i, j] * g_ij
        for j in range(n_cols):
            H[i, j] -= dot_ag


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _project_grad_rows_inplace(M: np.ndarray, G: np.ndarray) -> None:
    """Project row-wise gradient G onto simplex tangent space of M in-place: G -= sum_j(M*G)."""
    n_rows, n_cols = M.shape
    for i in range(n_rows):
        dot_mg = np.float32(0.0)
        for j in range(n_cols):
            dot_mg += M[i, j] * G[i, j]
        for j in range(n_cols):
            G[i, j] -= dot_mg


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _eval_quad_Z(Z: np.ndarray, AT_A64: np.ndarray, AT_WX64: np.ndarray) -> np.float64:
    """Evaluate <A^T A Z, Z> - 2 <A^T WX, Z> in O(K^2 D) float64 operations."""
    k_dim, d_dim = Z.shape
    quad = np.float64(0.0)
    for k1 in range(k_dim):
        for k2 in range(k_dim):
            a_12 = AT_A64[k1, k2]
            dot_zz = np.float64(0.0)
            for d in range(d_dim):
                dot_zz += np.float64(Z[k1, d]) * np.float64(Z[k2, d])
            quad += a_12 * dot_zz
    lin = np.float64(0.0)
    for k1 in range(k_dim):
        for d in range(d_dim):
            lin += AT_WX64[k1, d] * np.float64(Z[k1, d])
    return quad - np.float64(2.0) * lin


def _compute_A_regularized_nnls(
    X: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray | None = None,
) -> np.ndarray:
    X_padded = np.hstack([X, (LAMBDA * np.ones(X.shape[0]))[:, None]])
    Zt_padded = np.vstack([Z.T, LAMBDA * np.ones(Z.shape[0])])

    A_out = np.array(
        [nnls(A=Zt_padded, b=X_padded[n, :], maxiter=5 * Zt_padded.shape[1])[0] for n in range(X.shape[0])]
    )
    return A_out.astype(np.float32)


def _compute_B_regularized_nnls(
    X: np.ndarray,
    WX: np.ndarray,
    A: np.ndarray,
    B: np.ndarray | None = None,
    alpha: np.ndarray | None = None,
) -> np.ndarray:
    assert (WX.shape[0] == X.shape[0]) and (WX.shape[1] == X.shape[1])

    Z = np.linalg.lstsq(a=A, b=WX, rcond=None)[0]
    Z_padded = np.hstack([Z, (LAMBDA * np.ones(Z.shape[0]))[:, None]])
    Xt_padded = np.vstack([X.T, LAMBDA * np.ones(X.shape[0])])
    if alpha is None:
        B_out = np.array(
            [nnls(A=Xt_padded, b=Z_padded[k, :], maxiter=5 * Xt_padded.shape[1])[0] for k in range(Z.shape[0])]
        )
    else:
        B_out = np.array(
            [
                nnls(A=Xt_padded / alpha[k], b=Z_padded[k, :], maxiter=5 * Xt_padded.shape[1])[0]
                for k in range(Z.shape[0])
            ]
        )
        B_out /= alpha[:, None]
    return B_out.astype(np.float32)


def _compute_A_projected_gradients(
    X: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray,
    derivative_max_iter: int | np.int32 = 80,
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
    derivative_max_iter : int
        Maximum number of steps for optimization.

    Returns
    -------
    A : numpy 2d-array
        Updated A matrix with shape (n_samples, n_archetypes).
    """
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)

    derivative_max_iter = np.int32(derivative_max_iter)
    rel_tol_ls = np.float32(rel_tol_ls)
    rel_tol_conv = np.float32(rel_tol_conv)

    return _compute_A_projected_gradients_jit(
        X=X, Z=Z, A=A, derivative_max_iter=derivative_max_iter, rel_tol_ls=rel_tol_ls, rel_tol_conv=rel_tol_conv
    )


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_A_projected_gradients_jit(
    X: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray,
    derivative_max_iter: np.int32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    mu = np.float32(1.0)
    min_mu = np.float32(1e-6)

    XZT = np.dot(X, Z.T)
    ZZT = np.dot(Z, Z.T)
    ZZT64 = ZZT.astype(np.float64)
    norm_X_sq = _sum_sq_2d_f64(X)

    A_curr = A.copy()
    A_cand = np.empty_like(A_curr)
    prev_q = _eval_quad_A(A_curr, XZT, ZZT64)
    prev_RSS = max(norm_X_sq + prev_q, np.float64(0.0))
    rel_tol_ls64 = np.float64(rel_tol_ls)
    rel_tol_conv64 = np.float64(rel_tol_conv)

    for _ in range(derivative_max_iter):
        # H starts as A @ ZZT (N x K), then becomes tangent-projected gradient G in-place
        H = np.dot(A_curr, ZZT)
        _project_grad_A_inplace(A_curr, H, XZT)

        accepted = False
        cand_q = prev_q
        q_bound = prev_q + rel_tol_ls64 * prev_RSS
        for _ in range(20):
            _step_and_normalize_rows_into(A_curr, H, mu, A_cand)
            cand_q = _eval_quad_A(A_cand, XZT, ZZT64)
            if cand_q <= q_bound:
                mu *= np.float32(1.2)
                accepted = True
                break
            else:
                mu *= np.float32(0.5)
                if mu < min_mu:
                    break

        if not accepted:
            break

        A_curr, A_cand = A_cand, A_curr
        cand_RSS = max(norm_X_sq + cand_q, np.float64(0.0))
        delta_RSS = abs(prev_q - cand_q)
        prev_q = cand_q
        denom = prev_RSS + np.float64(1e-9)
        prev_RSS = cand_RSS
        if (delta_RSS / denom) < rel_tol_conv64:
            break
    return A_curr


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
    WX : numpy 2d-array
        Weighted data matrix with shape (n_samples, n_features).
    A : numpy 2d-array
        A matrix with shape (n_samples, n_archetypes).
    B : numpy 2d-array
        B matrix with shape (n_archetypes, n_samples).
    alpha : numpy 1d-array
        Alpha vector with shape (n_archetypes,).
    derivative_max_iter : int
        Maximum number of steps for gradient descent.
    line_search_max_iter : int
        Maximum number of line search iterations.

    Returns
    -------
    B : numpy 2d-array
        Updated B matrix with shape (n_archetypes, n_samples).
    """
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)
    assert (WX.shape[0] == X.shape[0]) and (WX.shape[1] == X.shape[1])

    derivative_max_iter = np.int32(derivative_max_iter)
    rel_tol_ls = np.float32(rel_tol_ls)
    rel_tol_conv = np.float32(rel_tol_conv)

    if alpha is None:
        return _compute_B_projected_gradients_core_jit(
            X=X,
            WX=WX,
            eff_A=A,
            B=B,
            derivative_max_iter=derivative_max_iter,
            line_search_max_iter=np.int32(20),
            min_mu=np.float32(1e-6),
            rel_tol_ls=rel_tol_ls,
            rel_tol_conv=rel_tol_conv,
        )
    else:
        eff_A = np.ascontiguousarray(alpha[None, :] * A, dtype=np.float32)
        return _compute_B_projected_gradients_core_jit(
            X=X,
            WX=WX,
            eff_A=eff_A,
            B=B,
            derivative_max_iter=derivative_max_iter,
            line_search_max_iter=np.int32(line_search_max_iter),
            min_mu=np.float32(1e-9),
            rel_tol_ls=rel_tol_ls,
            rel_tol_conv=rel_tol_conv,
        )


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_B_projected_gradients_core_jit(
    X: np.ndarray,
    WX: np.ndarray,
    eff_A: np.ndarray,
    B: np.ndarray,
    derivative_max_iter: np.int32,
    line_search_max_iter: np.int32,
    min_mu: np.float32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    mu = np.float32(1.0)

    AT_A = np.dot(eff_A.T, eff_A)
    AT_WX = np.dot(eff_A.T, WX)
    AT_A64 = AT_A.astype(np.float64)
    AT_WX64 = AT_WX.astype(np.float64)
    norm_WX_sq = _sum_sq_2d_f64(WX)

    scale_grad = np.float32(2.0) / np.float32(X.shape[0] * X.shape[1])

    B_curr = B.copy()
    B_cand = np.empty_like(B_curr)
    Z_curr = np.dot(B_curr, X)
    prev_q = _eval_quad_Z(Z_curr, AT_A64, AT_WX64)
    prev_RSS = max(norm_WX_sq + prev_q, np.float64(0.0))
    rel_tol_ls64 = np.float64(rel_tol_ls)
    rel_tol_conv64 = np.float64(rel_tol_conv)

    for _ in range(derivative_max_iter):
        M = scale_grad * (np.dot(AT_A, Z_curr) - AT_WX)  # K x D
        G = np.dot(M, X.T)  # K x N
        _project_grad_rows_inplace(B_curr, G)

        accepted = False
        cand_q = prev_q
        Z_cand = Z_curr
        q_bound = prev_q + rel_tol_ls64 * prev_RSS
        for _ in range(line_search_max_iter):
            _step_and_normalize_rows_into(B_curr, G, mu, B_cand)
            Z_cand = np.dot(B_cand, X)
            cand_q = _eval_quad_Z(Z_cand, AT_A64, AT_WX64)
            if cand_q <= q_bound:
                mu *= np.float32(1.2)
                accepted = True
                break
            else:
                mu *= np.float32(0.5)
                if mu < min_mu:
                    break

        if not accepted:
            break

        B_curr, B_cand = B_cand, B_curr
        Z_curr = Z_cand
        cand_RSS = max(norm_WX_sq + cand_q, np.float64(0.0))
        delta_RSS = abs(prev_q - cand_q)
        prev_q = cand_q
        denom = prev_RSS + np.float64(1e-9)
        prev_RSS = cand_RSS
        if (delta_RSS / denom) < rel_tol_conv64:
            break
    return B_curr


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _add_argmins_per_row(mtx, argmins, mu):
    for idx in range(len(argmins)):
        mtx[idx, argmins[idx]] += mu
    return mtx


# NOTE: can lead to kernel crashes in Jupyter notebooks...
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
    rel_tol_ls: float | np.float32 = 0.0,
    rel_tol_conv: float | np.float32 = 1e-4,
) -> np.ndarray:
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)

    derivative_max_iter = np.int32(derivative_max_iter)
    rel_tol_ls = np.float32(rel_tol_ls)
    rel_tol_conv = np.float32(rel_tol_conv)

    return _compute_A_frank_wolfe_jit(
        X=X, Z=Z, A=A, derivative_max_iter=derivative_max_iter, rel_tol_ls=rel_tol_ls, rel_tol_conv=rel_tol_conv
    )


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_A_frank_wolfe_jit(
    X: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray,
    derivative_max_iter: np.int32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    """Fused zero-allocation Away-Step Frank-Wolfe for A with exact per-row line search."""
    XZT = np.dot(X, Z.T)
    ZZT = np.dot(Z, Z.T)
    ZZT64 = ZZT.astype(np.float64)
    norm_X_sq = _sum_sq_2d_f64(X)

    A_curr = A.copy()
    n_rows, k_dim = A_curr.shape
    h_row = np.empty(k_dim, dtype=np.float64)

    curr_RSS = max(norm_X_sq + _eval_quad_A(A_curr, XZT, ZZT64), np.float64(0.0))
    rel_tol_conv64 = np.float64(rel_tol_conv)

    for _ in range(derivative_max_iter):
        total_drop = np.float64(0.0)
        for i in range(n_rows):
            dot_ah = np.float64(0.0)
            dot_a_half_g = np.float64(0.0)
            min_half_g = np.float64(1e300)
            max_half_g = np.float64(-1e300)
            j_min = 0
            j_max = -1
            for k in range(k_dim):
                hk = np.float64(0.0)
                for l in range(k_dim):
                    hk += np.float64(A_curr[i, l]) * ZZT64[l, k]
                h_row[k] = hk
                half_gk = hk - np.float64(XZT[i, k])
                ak = np.float64(A_curr[i, k])
                dot_ah += ak * hk
                dot_a_half_g += ak * half_gk
                if half_gk < min_half_g:
                    min_half_g = half_gk
                    j_min = k
                if ak > np.float64(0.0) and half_gk > max_half_g:
                    max_half_g = half_gk
                    j_max = k

            gap_fw = np.float64(2.0) * (dot_a_half_g - min_half_g)
            a_jmax = np.float64(A_curr[i, j_max]) if j_max >= 0 else np.float64(1.0)
            gap_away = (
                np.float64(2.0) * (max_half_g - dot_a_half_g)
                if (j_max >= 0 and a_jmax < np.float64(1.0 - 1e-12))
                else np.float64(-1.0)
            )

            if gap_fw <= np.float64(1e-12) and gap_away <= np.float64(1e-12):
                continue

            if gap_fw >= gap_away:
                # Standard Frank-Wolfe step towards e_{j_min}
                curv = ZZT64[j_min, j_min] - np.float64(2.0) * h_row[j_min] + dot_ah
                if curv > np.float64(1e-15):
                    mu_opt = gap_fw / (np.float64(2.0) * curv)
                    if mu_opt > np.float64(1.0):
                        mu_opt = np.float64(1.0)
                else:
                    mu_opt = np.float64(1.0)

                drop_i = mu_opt * gap_fw - (mu_opt * mu_opt) * curv
                if drop_i <= np.float64(0.0):
                    continue

                if mu_opt >= np.float64(1.0):
                    for k in range(k_dim):
                        A_curr[i, k] = np.float32(0.0)
                    A_curr[i, j_min] = np.float32(1.0)
                else:
                    one_minus_mu = np.float32(np.float64(1.0) - mu_opt)
                    mu_f32 = np.float32(mu_opt)
                    for k in range(k_dim):
                        A_curr[i, k] *= one_minus_mu
                    A_curr[i, j_min] += mu_f32
                total_drop += drop_i
            else:
                # Away step away from active vertex e_{j_max}: d = a_i - e_{j_max}
                curv = ZZT64[j_max, j_max] - np.float64(2.0) * h_row[j_max] + dot_ah
                mu_max = a_jmax / (np.float64(1.0) - a_jmax)
                if curv > np.float64(1e-15):
                    mu_opt = gap_away / (np.float64(2.0) * curv)
                    if mu_opt > mu_max:
                        mu_opt = mu_max
                else:
                    mu_opt = mu_max

                drop_i = mu_opt * gap_away - (mu_opt * mu_opt) * curv
                if drop_i <= np.float64(0.0):
                    continue

                if mu_opt >= mu_max - np.float64(1e-12):
                    # Drop vertex j_max cleanly to exact zero and renormalize
                    A_curr[i, j_max] = np.float32(0.0)
                    row_s = np.float32(0.0)
                    for k in range(k_dim):
                        row_s += A_curr[i, k]
                    if row_s > np.float32(0.0):
                        inv_s = np.float32(1.0) / row_s
                        for k in range(k_dim):
                            A_curr[i, k] *= inv_s
                    else:
                        A_curr[i, j_min] = np.float32(1.0)
                else:
                    one_plus_mu = np.float32(np.float64(1.0) + mu_opt)
                    mu_f32 = np.float32(mu_opt)
                    for k in range(k_dim):
                        A_curr[i, k] *= one_plus_mu
                    val_j = A_curr[i, j_max] - mu_f32
                    A_curr[i, j_max] = val_j if val_j > np.float32(0.0) else np.float32(0.0)
                total_drop += drop_i

        denom = curr_RSS + np.float64(1e-9)
        curr_RSS = max(curr_RSS - total_drop, np.float64(0.0))
        if (total_drop / denom) < rel_tol_conv64:
            break
    return A_curr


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
    WX : numpy 2d-array
        Weighted data matrix with shape (n_samples, n_features).
    A : numpy 2d-array
        A matrix with shape (n_samples, n_archetypes).
    B : numpy 2d-array
        B matrix with shape (n_archetypes, n_samples).
    alpha : numpy 1d-array
        Alpha vector with shape (n_archetypes,).
    derivative_max_iter : int
        Maximum number of steps for gradient descent.
    line_search_max_iter : int
        Maximum number of line search iterations.

    Returns
    -------
    B : numpy 2d-array
        Updated B matrix with shape (n_archetypes, n_samples).
    """
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)
    assert (WX.shape[0] == X.shape[0]) and (WX.shape[1] == X.shape[1])

    derivative_max_iter = np.int32(derivative_max_iter)
    rel_tol_ls = np.float32(rel_tol_ls)
    rel_tol_conv = np.float32(rel_tol_conv)

    eff_A = A if alpha is None else np.ascontiguousarray(alpha[None, :] * A, dtype=np.float32)
    return _compute_B_frank_wolfe_core_jit(
        X=X,
        WX=WX,
        eff_A=eff_A,
        B=B,
        derivative_max_iter=derivative_max_iter,
        rel_tol_conv=rel_tol_conv,
    )


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _row_argmins_2d(G: np.ndarray, out_argmins: np.ndarray) -> None:
    n_rows, n_cols = G.shape
    for r in range(n_rows):
        best_idx = 0
        best_val = G[r, 0]
        for c in range(1, n_cols):
            val = G[r, c]
            if val < best_val:
                best_val = val
                best_idx = c
        out_argmins[r] = best_idx


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _update_B_fw_inplace(B: np.ndarray, argmins: np.ndarray, mu: np.float32) -> None:
    n_rows, n_cols = B.shape
    one_minus_mu = np.float32(1.0) - mu
    for r in range(n_rows):
        for c in range(n_cols):
            B[r, c] *= one_minus_mu
        B[r, argmins[r]] += mu


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_B_frank_wolfe_core_jit(
    X: np.ndarray,
    WX: np.ndarray,
    eff_A: np.ndarray,
    B: np.ndarray,
    derivative_max_iter: np.int32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    """Frank-Wolfe for B using incremental Z = B X and O(K^2 D) exact closed-form line search."""
    AT_A = np.dot(eff_A.T, eff_A)
    AT_WX = np.dot(eff_A.T, WX)
    AT_A64 = AT_A.astype(np.float64)
    AT_WX64 = AT_WX.astype(np.float64)
    norm_WX_sq = _sum_sq_2d_f64(WX)

    B_curr = B.copy()
    k_dim, d_dim = AT_WX.shape
    Z_curr = np.dot(B_curr, X)  # K x D (maintained incrementally in O(K D) inside loop)
    D_Z = np.empty((k_dim, d_dim), dtype=np.float64)
    argmins = np.empty(k_dim, dtype=np.int64)

    curr_RSS = max(norm_WX_sq + _eval_quad_Z(Z_curr, AT_A64, AT_WX64), np.float64(0.0))
    rel_tol_conv64 = np.float64(rel_tol_conv)

    for _ in range(derivative_max_iter):
        M = np.dot(AT_A, Z_curr) - AT_WX  # K x D (half-gradient wrt Z)
        G_half = np.dot(M, X.T)  # K x N
        _row_argmins_2d(G_half, argmins)

        # Direction in Z-space: D_Z[k, d] = X[argmins[k], d] - Z_curr[k, d]
        gap = np.float64(0.0)
        for k in range(k_dim):
            idx_k = argmins[k]
            for d in range(d_dim):
                dz = np.float64(X[idx_k, d]) - np.float64(Z_curr[k, d])
                D_Z[k, d] = dz
                gap -= np.float64(2.0) * np.float64(M[k, d]) * dz

        if gap <= np.float64(1e-12):
            break

        # Exact curvature: <AT_A @ D_Z, D_Z> in O(K^2 D)
        curv = np.float64(0.0)
        for k1 in range(k_dim):
            for k2 in range(k_dim):
                a_12 = AT_A64[k1, k2]
                dot_dd = np.float64(0.0)
                for d in range(d_dim):
                    dot_dd += D_Z[k1, d] * D_Z[k2, d]
                curv += a_12 * dot_dd

        if curv > np.float64(1e-15):
            mu_opt = gap / (np.float64(2.0) * curv)
            if mu_opt > np.float64(1.0):
                mu_opt = np.float64(1.0)
        else:
            mu_opt = np.float64(1.0)

        drop = mu_opt * gap - (mu_opt * mu_opt) * curv
        if drop <= np.float64(0.0):
            break

        mu_f32 = np.float32(mu_opt)
        _update_B_fw_inplace(B_curr, argmins, mu_f32)
        for k in range(k_dim):
            for d in range(d_dim):
                Z_curr[k, d] = np.float32(np.float64(Z_curr[k, d]) + mu_opt * D_Z[k, d])

        denom = curr_RSS + np.float64(1e-9)
        curr_RSS = max(curr_RSS - drop, np.float64(0.0))
        if (drop / denom) < rel_tol_conv64:
            break

    return B_curr


def _compute_alpha(
    X: np.ndarray,
    WX: np.ndarray,
    B: np.ndarray,
    A: np.ndarray,
    alpha: np.ndarray,
    delta: float | np.float32,
    derivative_max_iter: int | np.int32 = 1,
    rel_tol_ls: float | np.float32 = 0.0,
    rel_tol_conv: float | np.float32 = 1e-4,
) -> np.ndarray:
    """Updates the relaxation vector alpha given X, WX, B, and A.

    Parameters
    ----------
    X : numpy 2d-array
        Data matrix with shape (n_samples, n_features).
    WX : numpy 2d-array
        Weighted data matrix with shape (n_samples, n_features).
    B : numpy 2d-array
        Archetypes weight matrix with shape (n_archetypes, n_samples).
    A : numpy 2d-array
        Cell weight matrix with shape (n_samples, n_archetypes).
    alpha : numpy 1d-array
        Relaxation vector with shape (n_archetypes,).
    delta : np.float32
        Relaxation hyperparameter.
    derivative_max_iter : int
        Maximum number of steps for optimization.

    Returns
    -------
    alpha : numpy 1d-array
        Updated vector with shape (n_archetypes,).
    """
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)
    assert (WX.shape[0] == X.shape[0]) and (WX.shape[1] == X.shape[1])

    delta = np.float32(delta)
    derivative_max_iter = np.int32(derivative_max_iter)
    rel_tol_ls = np.float32(rel_tol_ls)
    rel_tol_conv = np.float32(rel_tol_conv)

    return _compute_alpha_jit(
        X=X,
        WX=WX,
        B=B,
        A=A,
        alpha=alpha,
        delta=delta,
        derivative_max_iter=derivative_max_iter,
        rel_tol_ls=rel_tol_ls,
        rel_tol_conv=rel_tol_conv,
    )


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_alpha_jit(
    X: np.ndarray,
    WX: np.ndarray,
    B: np.ndarray,
    A: np.ndarray,
    alpha: np.ndarray,
    delta: np.float32,
    derivative_max_iter: np.int32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    """Update alpha entirely in O(K^2 D) sufficient-statistics space without touching N-sized arrays in the loop."""
    mu = np.float32(1.0)
    min_mu = np.float32(1e-6)

    AT_A = np.dot(A.T, A)
    B_X = np.dot(B, X)
    AT_WX = np.dot(A.T, WX)
    AT_A64 = AT_A.astype(np.float64)
    AT_WX64 = AT_WX.astype(np.float64)
    norm_WX_sq = _sum_sq_2d_f64(WX)

    ND = np.float32(X.shape[0] * X.shape[1])
    lower_bound = np.float32(1.0) - delta
    upper_bound = np.float32(1.0) + delta

    alpha_curr = alpha.copy()
    alpha_B_X = alpha_curr[:, None] * B_X
    prev_q = _eval_quad_Z(alpha_B_X, AT_A64, AT_WX64)
    prev_RSS = max(norm_WX_sq + prev_q, np.float64(0.0))
    rel_tol_ls64 = np.float64(rel_tol_ls)
    rel_tol_conv64 = np.float64(rel_tol_conv)

    for _ in range(derivative_max_iter):
        alpha_B_X = alpha_curr[:, None] * B_X
        G_alpha = (np.float32(2.0) / ND) * np.sum((np.dot(AT_A, alpha_B_X) - AT_WX) * B_X, axis=1)

        accepted = False
        cand_q = prev_q
        alpha_cand = alpha_curr
        q_bound = prev_q + rel_tol_ls64 * prev_RSS
        for _ in range(10):
            alpha_cand = alpha_curr - mu * G_alpha
            for k in range(alpha_cand.shape[0]):
                if alpha_cand[k] < lower_bound:
                    alpha_cand[k] = lower_bound
                elif alpha_cand[k] > upper_bound:
                    alpha_cand[k] = upper_bound
            cand_Z = alpha_cand[:, None] * B_X
            cand_q = _eval_quad_Z(cand_Z, AT_A64, AT_WX64)
            if cand_q <= q_bound:
                mu *= np.float32(1.2)
                accepted = True
                break
            else:
                mu *= np.float32(0.5)
                if mu < min_mu:
                    break

        if not accepted:
            break

        alpha_curr = alpha_cand
        cand_RSS = max(norm_WX_sq + cand_q, np.float64(0.0))
        delta_RSS = abs(prev_q - cand_q)
        prev_q = cand_q
        denom = prev_RSS + np.float64(1e-9)
        prev_RSS = cand_RSS
        if (delta_RSS / denom) < rel_tol_conv64:
            break
    return alpha_curr


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _solve_spd_two_rhs(
    M: np.ndarray, size: int, b1: np.ndarray, b2: np.ndarray, x1: np.ndarray, x2: np.ndarray
) -> bool:
    """In-place Cholesky solve of (size x size) SPD matrix M for two RHS vectors b1, b2."""
    for i in range(size):
        for j in range(i + 1):
            s = M[i, j]
            for k in range(j):
                s -= M[i, k] * M[j, k]
            if i == j:
                if s <= 1e-13:
                    return False
                M[i, i] = np.sqrt(s)
            else:
                M[i, j] = s / M[j, j]

    for i in range(size):
        s1 = b1[i]
        s2 = b2[i]
        for k in range(i):
            lik = M[i, k]
            s1 -= lik * x1[k]
            s2 -= lik * x2[k]
        inv_d = 1.0 / M[i, i]
        x1[i] = s1 * inv_d
        x2[i] = s2 * inv_d

    for i in range(size - 1, -1, -1):
        s1 = x1[i]
        s2 = x2[i]
        for k in range(i + 1, size):
            lki = M[k, i]
            s1 -= lki * x1[k]
            s2 -= lki * x2[k]
        inv_d = 1.0 / M[i, i]
        x1[i] = s1 * inv_d
        x2[i] = s2 * inv_d
    return True


@jit(nopython=True, parallel=True, cache=True, nogil=True)  # pragma: no cover
def _compute_A_active_set_jit(
    X: np.ndarray, Z: np.ndarray, A_init: np.ndarray, use_warm_start: bool, max_steps: int
) -> np.ndarray:
    """Solve min_{a_n in Delta_{K-1}} ||x_n - Z^T a_n||_2^2 for all n in parallel active-set chunks."""
    n_samples = X.shape[0]
    k_dim = Z.shape[0]
    XZT = np.dot(X, Z.T)
    Z64 = Z.astype(np.float64)
    Q = np.dot(Z64, Z64.T)

    A_out = np.zeros((n_samples, k_dim), dtype=np.float32)
    chunk_size = 256
    n_chunks = (n_samples + chunk_size - 1) // chunk_size

    for chunk_idx in prange(n_chunks):
        start_n = chunk_idx * chunk_size
        end_n = start_n + chunk_size
        if end_n > n_samples:
            end_n = n_samples

        active = np.empty(k_dim, dtype=np.int64)
        in_active = np.zeros(k_dim, dtype=np.uint8)
        alpha = np.zeros(k_dim, dtype=np.float64)
        M = np.empty((k_dim, k_dim), dtype=np.float64)
        b_sub = np.empty(k_dim, dtype=np.float64)
        ones_sub = np.ones(k_dim, dtype=np.float64)
        w_vec = np.empty(k_dim, dtype=np.float64)
        v_vec = np.empty(k_dim, dtype=np.float64)
        u_star = np.empty(k_dim, dtype=np.float64)
        grad = np.empty(k_dim, dtype=np.float64)

        for n in range(start_n, end_n):
            for j in range(k_dim):
                in_active[j] = 0
                alpha[j] = 0.0

            a_size = 0
            if use_warm_start:
                s_pos = 0.0
                for j in range(k_dim):
                    val = np.float64(A_init[n, j])
                    if val > 1e-7:
                        alpha[j] = val
                        active[a_size] = j
                        in_active[j] = 1
                        a_size += 1
                        s_pos += val
                if a_size > 0 and s_pos > 0.0:
                    inv_s = 1.0 / s_pos
                    for idx in range(a_size):
                        alpha[active[idx]] *= inv_s
                else:
                    a_size = 0

            if a_size == 0:
                best_j = 0
                best_obj = 0.5 * Q[0, 0] - np.float64(XZT[n, 0])
                for j in range(1, k_dim):
                    obj = 0.5 * Q[j, j] - np.float64(XZT[n, j])
                    if obj < best_obj:
                        best_obj = obj
                        best_j = j
                active[0] = best_j
                in_active[best_j] = 1
                alpha[best_j] = 1.0
                a_size = 1

            for _ in range(max_steps):
                q_zero = False
                if a_size == 1:
                    u_star[0] = 1.0
                    q_zero = abs(1.0 - alpha[active[0]]) <= 1e-9
                else:
                    reg = 1e-11
                    solved = False
                    for _attempt in range(3):
                        for r in range(a_size):
                            ir = active[r]
                            b_sub[r] = np.float64(XZT[n, ir])
                            for c in range(r + 1):
                                ic = active[c]
                                M[r, c] = Q[ir, ic] + (reg if r == c else 0.0)
                        if _solve_spd_two_rhs(M, a_size, b_sub, ones_sub, w_vec, v_vec):
                            solved = True
                            break
                        reg *= 100.0

                    if not solved:
                        q_zero = True
                    else:
                        sum_w = 0.0
                        sum_v = 0.0
                        for r in range(a_size):
                            sum_w += w_vec[r]
                            sum_v += v_vec[r]
                        nu = (sum_w - 1.0) / max(sum_v, 1e-18)
                        max_q = 0.0
                        for r in range(a_size):
                            ur = w_vec[r] - nu * v_vec[r]
                            u_star[r] = ur
                            qr = abs(ur - alpha[active[r]])
                            if qr > max_q:
                                max_q = qr
                        q_zero = max_q <= 1e-8

                if q_zero:
                    mu_eq = 0.0
                    for j in range(k_dim):
                        gj = -np.float64(XZT[n, j])
                        for r in range(a_size):
                            ir = active[r]
                            gj += Q[j, ir] * alpha[ir]
                        grad[j] = gj
                    for r in range(a_size):
                        mu_eq += grad[active[r]]
                    mu_eq /= np.float64(a_size)

                    best_inactive = -1
                    min_g = mu_eq - 1e-7
                    for j in range(k_dim):
                        if in_active[j] == 0 and grad[j] < min_g:
                            min_g = grad[j]
                            best_inactive = j

                    if best_inactive == -1:
                        break
                    active[a_size] = best_inactive
                    in_active[best_inactive] = 1
                    alpha[best_inactive] = 0.0
                    a_size += 1
                else:
                    gamma = 1.0
                    drop_pos = -1
                    for r in range(a_size):
                        ir = active[r]
                        qr = u_star[r] - alpha[ir]
                        if qr < -1e-15:
                            cand_gamma = -alpha[ir] / qr
                            if cand_gamma < gamma:
                                gamma = cand_gamma
                                drop_pos = r

                    if gamma < 1.0 and drop_pos >= 0:
                        for r in range(a_size):
                            ir = active[r]
                            qr = u_star[r] - alpha[ir]
                            alpha[ir] = max(alpha[ir] + gamma * qr, 0.0)
                        drop_idx = active[drop_pos]
                        alpha[drop_idx] = 0.0
                        in_active[drop_idx] = 0
                        for r in range(drop_pos, a_size - 1):
                            active[r] = active[r + 1]
                        a_size -= 1
                    else:
                        for r in range(a_size):
                            alpha[active[r]] = max(u_star[r], 0.0)

            row_sum = 0.0
            for r in range(a_size):
                row_sum += alpha[active[r]]
            if row_sum > 0.0:
                inv_sum = 1.0 / row_sum
                for r in range(a_size):
                    ir = active[r]
                    A_out[n, ir] = np.float32(alpha[ir] * inv_sum)
            else:
                A_out[n, active[0]] = np.float32(1.0)

            if use_warm_start:
                # Guarantee float32 cast never degrades objective relative to feasible warm-start A_init[n]
                init_sum = 0.0
                init_min = 0.0
                for j in range(k_dim):
                    vj = np.float64(A_init[n, j])
                    init_sum += vj
                    if vj < init_min:
                        init_min = vj
                if init_min >= -1e-7 and abs(init_sum - 1.0) <= 1e-5:
                    obj_old = 0.0
                    obj_new = 0.0
                    for j1 in range(k_dim):
                        a_old1 = np.float64(A_init[n, j1])
                        a_new1 = np.float64(A_out[n, j1])
                        c1 = np.float64(XZT[n, j1])
                        q_old = 0.0
                        q_new = 0.0
                        for j2 in range(k_dim):
                            q12 = Q[j1, j2]
                            q_old += q12 * np.float64(A_init[n, j2])
                            q_new += q12 * np.float64(A_out[n, j2])
                        obj_old += a_old1 * (0.5 * q_old - c1)
                        obj_new += a_new1 * (0.5 * q_new - c1)
                    if obj_new > obj_old:
                        for j in range(k_dim):
                            A_out[n, j] = A_init[n, j]

    return A_out


def _compute_A_active_set(
    X: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray | None = None,
    derivative_max_iter: int | np.int32 = 80,
    line_search_max_iter: int | np.int32 = 40,
    rel_tol_ls: float | np.float32 = 0.0,
    rel_tol_conv: float | np.float32 = 1e-4,
) -> np.ndarray:
    """Update A on the unit simplex via Chen, Mairal & Harchaoui (CVPR 2014) active-set QP."""
    del line_search_max_iter, rel_tol_ls, rel_tol_conv
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    Z_c = np.ascontiguousarray(Z, dtype=np.float32)
    k_dim = Z_c.shape[0]
    max_steps = max(int(derivative_max_iter), 4 * k_dim + 8)
    if A is None:
        A_dummy = np.empty((1, k_dim), dtype=np.float32)
        return _compute_A_active_set_jit(X=X_c, Z=Z_c, A_init=A_dummy, use_warm_start=False, max_steps=max_steps)
    A_c = np.ascontiguousarray(A, dtype=np.float32)
    return _compute_A_active_set_jit(X=X_c, Z=Z_c, A_init=A_c, use_warm_start=True, max_steps=max_steps)


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _project_point_onto_conv_X_active_set(
    X: np.ndarray,
    X_norms_sq: np.ndarray,
    target: np.ndarray,
    beta_init: np.ndarray,
    max_support: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project target in R^D onto conv(X) without forming X X^T (Chen et al. 2014)."""
    n_samples, d_dim = X.shape
    active = np.empty(max_support, dtype=np.int64)
    in_active = np.zeros(n_samples, dtype=np.uint8)
    alpha_sub = np.zeros(max_support, dtype=np.float64)

    a_size = 0
    s_pos = 0.0
    for idx in range(n_samples):
        val = np.float64(beta_init[idx])
        if val > 1e-6 and a_size < max_support - 1:
            active[a_size] = idx
            alpha_sub[a_size] = val
            in_active[idx] = 1
            a_size += 1
            s_pos += val

    if a_size > 0 and s_pos > 0.0:
        inv_s = 1.0 / s_pos
        for r in range(a_size):
            alpha_sub[r] *= inv_s
    else:
        a_size = 0

    Xt = np.dot(X, target.astype(np.float32))

    if a_size == 0:
        best_i = 0
        best_obj = 0.5 * X_norms_sq[0] - np.float64(Xt[0])
        for i in range(1, n_samples):
            obj = 0.5 * X_norms_sq[i] - np.float64(Xt[i])
            if obj < best_obj:
                best_obj = obj
                best_i = i
        active[0] = best_i
        alpha_sub[0] = 1.0
        in_active[best_i] = 1
        a_size = 1

    Q_sub = np.empty((max_support, max_support), dtype=np.float64)
    M = np.empty((max_support, max_support), dtype=np.float64)
    b_sub = np.empty(max_support, dtype=np.float64)
    ones_sub = np.ones(max_support, dtype=np.float64)
    w_vec = np.empty(max_support, dtype=np.float64)
    v_vec = np.empty(max_support, dtype=np.float64)
    u_star = np.empty(max_support, dtype=np.float64)
    diff_z = np.empty(d_dim, dtype=np.float32)

    for r in range(a_size):
        ir = active[r]
        for c in range(r + 1):
            ic = active[c]
            dot_xx = 0.0
            for d in range(d_dim):
                dot_xx += np.float64(X[ir, d]) * np.float64(X[ic, d])
            Q_sub[r, c] = dot_xx
            Q_sub[c, r] = dot_xx

    max_steps = 3 * max_support + 10
    for _ in range(max_steps):
        q_zero = False
        if a_size == 1:
            u_star[0] = 1.0
            q_zero = abs(1.0 - alpha_sub[0]) <= 1e-9
        else:
            reg = 1e-10
            solved = False
            for _attempt in range(3):
                for r in range(a_size):
                    b_sub[r] = np.float64(Xt[active[r]])
                    for c in range(r + 1):
                        M[r, c] = Q_sub[r, c] + (reg if r == c else 0.0)
                if _solve_spd_two_rhs(M, a_size, b_sub, ones_sub, w_vec, v_vec):
                    solved = True
                    break
                reg *= 100.0
            if not solved:
                q_zero = True
            else:
                sum_w = 0.0
                sum_v = 0.0
                for r in range(a_size):
                    sum_w += w_vec[r]
                    sum_v += v_vec[r]
                nu = (sum_w - 1.0) / max(sum_v, 1e-18)
                max_q = 0.0
                for r in range(a_size):
                    ur = w_vec[r] - nu * v_vec[r]
                    u_star[r] = ur
                    qr = abs(ur - alpha_sub[r])
                    if qr > max_q:
                        max_q = qr
                q_zero = max_q <= 1e-7

        if q_zero:
            for d in range(d_dim):
                acc = 0.0
                for r in range(a_size):
                    acc += alpha_sub[r] * np.float64(X[active[r], d])
                diff_z[d] = np.float32(acc - target[d])

            grad_all = np.dot(X, diff_z)
            mu_eq = 0.0
            for r in range(a_size):
                mu_eq += np.float64(grad_all[active[r]])
            mu_eq /= np.float64(a_size)

            if a_size >= max_support:
                break

            best_i = -1
            min_g = mu_eq - 1e-6
            for i in range(n_samples):
                if in_active[i] == 0:
                    gi = np.float64(grad_all[i])
                    if gi < min_g:
                        min_g = gi
                        best_i = i

            if best_i == -1:
                break

            new_pos = a_size
            active[new_pos] = best_i
            alpha_sub[new_pos] = 0.0
            in_active[best_i] = 1
            a_size += 1
            for c in range(a_size):
                ic = active[c]
                dot_xx = 0.0
                for d in range(d_dim):
                    dot_xx += np.float64(X[best_i, d]) * np.float64(X[ic, d])
                Q_sub[new_pos, c] = dot_xx
                Q_sub[c, new_pos] = dot_xx
        else:
            gamma = 1.0
            drop_pos = -1
            for r in range(a_size):
                qr = u_star[r] - alpha_sub[r]
                if qr < -1e-15:
                    cand_gamma = -alpha_sub[r] / qr
                    if cand_gamma < gamma:
                        gamma = cand_gamma
                        drop_pos = r

            if gamma < 1.0 and drop_pos >= 0:
                for r in range(a_size):
                    qr = u_star[r] - alpha_sub[r]
                    alpha_sub[r] = max(alpha_sub[r] + gamma * qr, 0.0)
                in_active[active[drop_pos]] = 0
                for r in range(drop_pos, a_size - 1):
                    active[r] = active[r + 1]
                    alpha_sub[r] = alpha_sub[r + 1]
                for r in range(drop_pos, a_size - 1):
                    for c in range(a_size):
                        Q_sub[r, c] = Q_sub[r + 1, c]
                for c in range(drop_pos, a_size - 1):
                    for r in range(a_size - 1):
                        Q_sub[r, c] = Q_sub[r, c + 1]
                a_size -= 1
            else:
                for r in range(a_size):
                    alpha_sub[r] = max(u_star[r], 0.0)

    beta_out = np.zeros(n_samples, dtype=np.float32)
    z_out = np.zeros(d_dim, dtype=np.float32)
    s_tot = 0.0
    for r in range(a_size):
        s_tot += alpha_sub[r]
    if s_tot > 0.0:
        inv_s = 1.0 / s_tot
        for r in range(a_size):
            w_r = np.float32(alpha_sub[r] * inv_s)
            ir = active[r]
            beta_out[ir] = w_r
            for d in range(d_dim):
                z_out[d] += w_r * X[ir, d]
    else:
        beta_out[active[0]] = np.float32(1.0)
        for d in range(d_dim):
            z_out[d] = X[active[0], d]
    return beta_out, z_out


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _compute_B_active_set_jit(
    X: np.ndarray,
    WX: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    alpha_vec: np.ndarray,
    n_sweeps: int,
) -> np.ndarray:
    """Cyclic Gauss-Seidel convex-hull projection update for B supporting sample weights and hull relaxation."""
    n_samples, d_dim = X.shape
    k_dim = B.shape[0]
    X_norms_sq = np.empty(n_samples, dtype=np.float64)
    for i in range(n_samples):
        acc = 0.0
        for d in range(d_dim):
            v = np.float64(X[i, d])
            acc += v * v
        X_norms_sq[i] = acc

    AT_A = np.dot(A.T, A).astype(np.float64)
    AT_WX = np.dot(A.T, WX).astype(np.float64)
    B_out = B.copy()
    BX = np.dot(B_out, X)
    Z_out = np.empty((k_dim, d_dim), dtype=np.float64)
    for k in range(k_dim):
        ak = np.float64(alpha_vec[k])
        for d in range(d_dim):
            Z_out[k, d] = ak * np.float64(BX[k, d])

    max_support = min(n_samples, max(3 * d_dim + 8, 32))
    target = np.empty(d_dim, dtype=np.float64)

    for _sweep in range(n_sweeps):
        changed = False
        for k in range(k_dim):
            ak = np.float64(alpha_vec[k])
            diag_kk = AT_A[k, k]
            if diag_kk <= 1e-12 or ak <= 1e-12:
                continue
            inv_denom = 1.0 / (ak * diag_kk)
            for d in range(d_dim):
                rhs = AT_WX[k, d]
                for ell in range(k_dim):
                    if ell != k:
                        rhs -= AT_A[k, ell] * Z_out[ell, d]
                target[d] = rhs * inv_denom

            # Current unscaled hull point z_hull_old = Z_out[k] / ak
            obj_old = 0.0
            for d in range(d_dim):
                zh_old = Z_out[k, d] / ak
                diff_old = zh_old - target[d]
                obj_old += diff_old * diff_old

            beta_k, z_hull_k = _project_point_onto_conv_X_active_set(X, X_norms_sq, target, B_out[k], max_support)

            obj_new = 0.0
            for d in range(d_dim):
                diff_new = np.float64(z_hull_k[d]) - target[d]
                obj_new += diff_new * diff_new

            if obj_new < obj_old - 1e-13:
                B_out[k, :] = beta_k
                for d in range(d_dim):
                    Z_out[k, d] = ak * np.float64(z_hull_k[d])
                changed = True
        if not changed:
            break
    return B_out


def _compute_B_active_set(
    X: np.ndarray,
    WX: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    alpha: np.ndarray | None = None,
    derivative_max_iter: int | np.int32 = 80,
    line_search_max_iter: int | np.int32 = 40,
    rel_tol_ls: float | np.float32 = 0.0,
    rel_tol_conv: float | np.float32 = 1e-4,
) -> np.ndarray:
    """Update B on the unit simplex via cyclic active-set convex-hull projection (Chen et al., CVPR 2014)."""
    del derivative_max_iter, line_search_max_iter, rel_tol_ls, rel_tol_conv
    assert (WX.shape[0] == X.shape[0]) and (WX.shape[1] == X.shape[1])
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    WX_c = np.ascontiguousarray(WX, dtype=np.float32)
    A_c = np.ascontiguousarray(A, dtype=np.float32)
    B_c = np.ascontiguousarray(B, dtype=np.float32)
    if alpha is None:
        alpha_c = np.ones(B_c.shape[0], dtype=np.float32)
    else:
        alpha_c = np.ascontiguousarray(alpha, dtype=np.float32)
    n_sweeps = 2 if B_c.shape[0] > 1 else 1
    return _compute_B_active_set_jit(X=X_c, WX=WX_c, A=A_c, B=B_c, alpha_vec=alpha_c, n_sweeps=n_sweeps)
