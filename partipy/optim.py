"""
Optimize the archetypal analysis objective by block coordinate descent.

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
    mu64 = np.float64(mu)
    for i in range(n_rows):
        row_sum = np.float64(0.0)
        for j in range(n_cols):
            val = np.float64(prev_M[i, j]) - mu64 * np.float64(G[i, j])
            if val > np.float64(0.0):
                v32 = np.float32(val)
                out[i, j] = v32
                row_sum += np.float64(v32)
            else:
                out[i, j] = np.float32(0.0)
        if row_sum > np.float64(0.0):
            inv_sum = np.float64(1.0) / row_sum
            for j in range(n_cols):
                out[i, j] = np.float32(np.float64(out[i, j]) * inv_sum)
        else:
            for j in range(n_cols):
                out[i, j] = prev_M[i, j]


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _eval_quad_A(A: np.ndarray, XZT64: np.ndarray, ZZT64: np.ndarray) -> np.float64:
    """Evaluate <A^T A, Z Z^T> - 2 <A, X Z^T> in float64 without N x D or N x K allocations."""
    n_rows, k_dim = A.shape
    ATA64 = np.zeros((k_dim, k_dim), dtype=np.float64)
    lin = np.float64(0.0)
    for i in range(n_rows):
        row_lin = np.float64(0.0)
        for r in range(k_dim):
            ar = np.float64(A[i, r])
            row_lin += ar * XZT64[i, r]
            if ar != np.float64(0.0):
                for c in range(r, k_dim):
                    ATA64[r, c] += ar * np.float64(A[i, c])
        lin += row_lin
    quad = np.float64(0.0)
    for r in range(k_dim):
        quad += ATA64[r, r] * ZZT64[r, r]
        for c in range(r + 1, k_dim):
            quad += np.float64(2.0) * ATA64[r, c] * ZZT64[r, c]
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


def _center_XZ_stats_for_simplex_A(X: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.float64]:
    """Translate X and Z by the float64 centroid of Z and form float64 sufficient statistics."""
    Z64 = np.asarray(Z, dtype=np.float64)
    z_mean = Z64.mean(axis=0, keepdims=True)
    X_c64 = np.asarray(X, dtype=np.float64) - z_mean
    Z_c64 = Z64 - z_mean
    XZT64 = np.ascontiguousarray(X_c64 @ Z_c64.T, dtype=np.float64)
    ZZT64 = np.ascontiguousarray(Z_c64 @ Z_c64.T, dtype=np.float64)
    norm_X_sq = np.float64(np.sum(X_c64 * X_c64))
    return XZT64, ZZT64, norm_X_sq


def _compute_B_sufficient_stats_f64(eff_A: np.ndarray, WX: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.float64]:
    """Form float64 sufficient statistics (eff_A^T eff_A, eff_A^T WX, ||WX||_F^2) without float32 pre-rounding."""
    eff_A64 = np.asarray(eff_A, dtype=np.float64)
    WX64 = np.asarray(WX, dtype=np.float64)
    AT_A64 = np.ascontiguousarray(eff_A64.T @ eff_A64, dtype=np.float64)
    AT_WX64 = np.ascontiguousarray(eff_A64.T @ WX64, dtype=np.float64)
    norm_WX_sq = np.float64(np.sum(WX64 * WX64))
    return AT_A64, AT_WX64, norm_WX_sq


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
    X_padded = np.hstack([X64, np.full((X64.shape[0], 1), LAMBDA, dtype=np.float64)])
    Zt_padded = np.vstack([Z_c64.T, np.full((1, Z_c64.shape[0]), LAMBDA, dtype=np.float64)])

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
    """Updates the A matrix given the data matrix X and the archetypes Z."""
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)

    derivative_max_iter = np.int32(derivative_max_iter)
    line_search_max_iter = np.int32(line_search_max_iter)
    rel_tol_ls = np.float32(rel_tol_ls)
    rel_tol_conv = np.float32(rel_tol_conv)

    XZT64, ZZT64, norm_X_sq = _center_XZ_stats_for_simplex_A(X, Z)
    A_arr = np.ascontiguousarray(A, dtype=np.float32)

    return _compute_A_projected_gradients_jit(
        XZT64=XZT64,
        ZZT64=ZZT64,
        norm_X_sq=norm_X_sq,
        A=A_arr,
        derivative_max_iter=derivative_max_iter,
        line_search_max_iter=line_search_max_iter,
        rel_tol_ls=rel_tol_ls,
        rel_tol_conv=rel_tol_conv,
    )


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _sum_sq_f64(M: np.ndarray) -> np.float64:
    acc = np.float64(0.0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = np.float64(M[i, j])
            acc += v * v
    return acc


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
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


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_A_projected_gradients_jit(
    XZT64: np.ndarray,
    ZZT64: np.ndarray,
    norm_X_sq: np.float64,
    A: np.ndarray,
    derivative_max_iter: np.int32,
    line_search_max_iter: np.int32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    k_arch = ZZT64.shape[0]
    c_trace = np.float64(0.0)
    for i in range(k_arch):
        c_trace += ZZT64[i, i]
    mean_z_sq = c_trace / np.float64(max(k_arch, 1))
    mu = np.float32(1.0)
    if mean_z_sq > 1e3 or (mean_z_sq > 1e-35 and mean_z_sq < 0.1):
        mu = np.float32(min(max(1.0 / mean_z_sq, 1e-30), 1e30))
    min_mu = np.float32(1e-35)
    rss_floor = max(np.float64(1e-9) * norm_X_sq, np.float64(1e-300))

    XZT = XZT64.astype(np.float32)
    ZZT = ZZT64.astype(np.float32)

    A_curr = A.copy()
    A_cand = np.empty_like(A_curr)
    prev_q = _eval_quad_A(A_curr, XZT64, ZZT64)
    prev_RSS = max(norm_X_sq + prev_q, np.float64(0.0))
    rel_tol_ls64 = np.float64(rel_tol_ls)
    rel_tol_conv64 = np.float64(rel_tol_conv)

    for _ in range(derivative_max_iter):
        # H starts as A @ ZZT (N x K), then becomes tangent-projected gradient G in-place
        H = np.dot(A_curr, ZZT)
        _project_grad_A_inplace(A_curr, H, XZT)

        accepted = False
        accepted_mu = mu
        cand_q = prev_q
        q_bound = prev_q + rel_tol_ls64 * prev_RSS
        for _ in range(line_search_max_iter):
            _step_and_normalize_rows_into(A_curr, H, mu, A_cand)
            cand_q = _eval_quad_A(A_cand, XZT64, ZZT64)
            if cand_q <= q_bound:
                accepted_mu = mu
                mu *= np.float32(1.2)
                accepted = True
                break
            else:
                mu *= np.float32(0.5)
                if mu < min_mu:
                    break

        if not accepted:
            if mu < min_mu:
                break
            continue

        denom = prev_RSS if prev_RSS > rss_floor else rss_floor
        delta_RSS = abs(prev_q - cand_q)
        if (delta_RSS / denom) < rel_tol_conv64:
            half_mu = np.float32(0.5) * accepted_mu
            if half_mu >= min_mu:
                A_half = np.empty_like(A_curr)
                _step_and_normalize_rows_into(A_curr, H, half_mu, A_half)
                half_q = _eval_quad_A(A_half, XZT64, ZZT64)
                if half_q < cand_q and (abs(prev_q - half_q) / denom) >= rel_tol_conv64:
                    A_curr = A_half
                    prev_q = half_q
                    prev_RSS = max(norm_X_sq + half_q, np.float64(0.0))
                    mu = half_mu
                    continue
            A_curr, A_cand = A_cand, A_curr
            break

        A_curr, A_cand = A_cand, A_curr
        prev_q = cand_q
        prev_RSS = max(norm_X_sq + cand_q, np.float64(0.0))
    return A_curr


def _compute_B_projected_gradients(
    X: np.ndarray,
    WX: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    alpha: np.ndarray = None,  # type: ignore[assignment]
    derivative_max_iter: int | np.int32 = 40,
    line_search_max_iter: int | np.int32 | None = None,
    rel_tol_ls: float | np.float32 = 0.0,
    rel_tol_conv: float | np.float32 = 1e-4,
) -> np.ndarray:
    """Updates the B matrix given the dictionary X, weighted data WX, and A."""
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)
    assert (WX.shape[0] == A.shape[0]) and (B.shape[1] == X.shape[0]) and (WX.shape[1] == X.shape[1])

    derivative_max_iter_i32 = np.int32(derivative_max_iter)
    rel_tol_ls_f32 = np.float32(rel_tol_ls)
    rel_tol_conv_f32 = np.float32(rel_tol_conv)
    X_arr = np.ascontiguousarray(X, dtype=np.float32)
    B_arr = np.ascontiguousarray(B, dtype=np.float32)
    obs_nd = np.float32(WX.shape[0] * WX.shape[1])

    if alpha is None:
        ls_iters = np.int32(20 if line_search_max_iter is None else line_search_max_iter)
        AT_A64, AT_WX64, norm_WX_sq = _compute_B_sufficient_stats_f64(A, WX)
        return _compute_B_projected_gradients_core_jit(
            X=X_arr,
            AT_A64=AT_A64,
            AT_WX64=AT_WX64,
            norm_WX_sq=norm_WX_sq,
            obs_nd=obs_nd,
            B=B_arr,
            derivative_max_iter=derivative_max_iter_i32,
            line_search_max_iter=ls_iters,
            min_mu=np.float32(1e-35),
            rel_tol_ls=rel_tol_ls_f32,
            rel_tol_conv=rel_tol_conv_f32,
        )
    else:
        ls_iters = np.int32(40 if line_search_max_iter is None else line_search_max_iter)
        eff_A64 = np.asarray(alpha, dtype=np.float64)[None, :] * np.asarray(A, dtype=np.float64)
        AT_A64, AT_WX64, norm_WX_sq = _compute_B_sufficient_stats_f64(eff_A64, WX)
        return _compute_B_projected_gradients_core_jit(
            X=X_arr,
            AT_A64=AT_A64,
            AT_WX64=AT_WX64,
            norm_WX_sq=norm_WX_sq,
            obs_nd=obs_nd,
            B=B_arr,
            derivative_max_iter=derivative_max_iter_i32,
            line_search_max_iter=ls_iters,
            min_mu=np.float32(1e-35),
            rel_tol_ls=rel_tol_ls_f32,
            rel_tol_conv=rel_tol_conv_f32,
        )


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_B_projected_gradients_core_jit(
    X: np.ndarray,
    AT_A64: np.ndarray,
    AT_WX64: np.ndarray,
    norm_WX_sq: np.float64,
    obs_nd: np.float32,
    B: np.ndarray,
    derivative_max_iter: np.int32,
    line_search_max_iter: np.int32,
    min_mu: np.float32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    x_var = _centered_mean_sq_f64(X)
    mu = np.float32(1.0)
    if x_var > 1e2 or (x_var > 1e-35 and x_var < 0.1):
        mu = np.float32(min(max(1.0 / x_var, 1e-30), 1e30))
    eff_min_mu = min(min_mu, np.float32(1e-35))
    rss_floor = max(np.float64(1e-9) * norm_WX_sq, np.float64(1e-300))
    AT_A = AT_A64.astype(np.float32)
    AT_WX = AT_WX64.astype(np.float32)
    scale_grad = np.float32(2.0) / obs_nd

    B_curr = B.copy()
    B_cand = np.empty_like(B_curr)
    Z_curr = np.dot(B_curr, X)
    prev_q = _eval_quad_Z(Z_curr, AT_A64, AT_WX64)
    prev_RSS = max(norm_WX_sq + prev_q, np.float64(0.0))
    rel_tol_ls64 = np.float64(rel_tol_ls)
    rel_tol_conv64 = np.float64(rel_tol_conv)

    for _ in range(derivative_max_iter):
        M = scale_grad * (np.dot(AT_A, Z_curr) - AT_WX)  # K x D
        G = np.dot(M, X.T)  # K x M_dict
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
                if mu < eff_min_mu:
                    break

        if not accepted:
            if mu < eff_min_mu:
                break
            continue

        B_curr, B_cand = B_cand, B_curr
        Z_curr = Z_cand
        cand_RSS = max(norm_WX_sq + cand_q, np.float64(0.0))
        delta_RSS = abs(prev_q - cand_q)
        prev_q = cand_q
        denom = prev_RSS if prev_RSS > rss_floor else rss_floor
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
    line_search_max_iter: int | np.int32 = 20,
    rel_tol_ls: float | np.float32 = 0.0,
    rel_tol_conv: float | np.float32 = 1e-4,
) -> np.ndarray:
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)
    del line_search_max_iter, rel_tol_ls

    derivative_max_iter_i32 = np.int32(derivative_max_iter)
    rel_tol_conv_f32 = np.float32(rel_tol_conv)

    XZT64, ZZT64, norm_X_sq = _center_XZ_stats_for_simplex_A(X, Z)
    A_arr = np.ascontiguousarray(A, dtype=np.float32)

    return _compute_A_frank_wolfe_jit(
        XZT64=XZT64,
        ZZT64=ZZT64,
        norm_X_sq=norm_X_sq,
        A=A_arr,
        derivative_max_iter=derivative_max_iter_i32,
        rel_tol_conv=rel_tol_conv_f32,
    )


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_A_frank_wolfe_jit(
    XZT64: np.ndarray,
    ZZT64: np.ndarray,
    norm_X_sq: np.float64,
    A: np.ndarray,
    derivative_max_iter: np.int32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    """Fused zero-allocation Away-Step Frank-Wolfe for A with float64 simplex renormalization and descent check."""
    A_curr = A.copy()
    n_rows, k_dim = A_curr.shape
    a_row = np.empty(k_dim, dtype=np.float64)
    cand_row = np.empty(k_dim, dtype=np.float64)
    cand_f32 = np.empty(k_dim, dtype=np.float32)
    h_row = np.empty(k_dim, dtype=np.float64)

    q_diag_max = np.float64(0.0)
    for k in range(k_dim):
        if ZZT64[k, k] > q_diag_max:
            q_diag_max = ZZT64[k, k]
    gap_tol = np.float64(1e-12) * max(q_diag_max, np.float64(1e-30))
    curv_tol = np.float64(1e-18) * max(q_diag_max, np.float64(1e-30))

    # Repair any non-simplex initial rows up front so feasibility holds even if 0 updates are taken
    for i in range(n_rows):
        s_init = np.float64(0.0)
        has_neg = False
        for k in range(k_dim):
            v = np.float64(A_curr[i, k])
            if v < np.float64(0.0):
                has_neg = True
                v = np.float64(0.0)
            a_row[k] = v
            s_init += v
        if has_neg or abs(s_init - np.float64(1.0)) > np.float64(1e-6):
            if s_init > np.float64(0.0):
                inv_init = np.float64(1.0) / s_init
                s32 = np.float64(0.0)
                for k in range(k_dim):
                    c32 = np.float32(a_row[k] * inv_init)
                    cand_f32[k] = c32
                    s32 += np.float64(c32)
                inv32 = np.float64(1.0) / s32
                for k in range(k_dim):
                    A_curr[i, k] = np.float32(np.float64(cand_f32[k]) * inv32)
            else:
                uni = np.float32(1.0 / float(k_dim))
                for k in range(k_dim):
                    A_curr[i, k] = uni

    curr_RSS = max(norm_X_sq + _eval_quad_A(A_curr, XZT64, ZZT64), np.float64(0.0))
    rel_tol_conv64 = np.float64(rel_tol_conv)

    for _ in range(derivative_max_iter):
        total_drop = np.float64(0.0)
        for i in range(n_rows):
            row_s = np.float64(0.0)
            for k in range(k_dim):
                v = np.float64(A_curr[i, k])
                if v < np.float64(0.0):
                    v = np.float64(0.0)
                a_row[k] = v
                row_s += v
            if row_s > np.float64(0.0):
                inv_row_s = np.float64(1.0) / row_s
                for k in range(k_dim):
                    a_row[k] *= inv_row_s
            else:
                uni64 = np.float64(1.0) / np.float64(k_dim)
                for k in range(k_dim):
                    a_row[k] = uni64

            # Evaluate actual stored float32 row quadratic objective q_old
            q_old_quad = np.float64(0.0)
            q_old_lin = np.float64(0.0)
            for k in range(k_dim):
                ak_stored = np.float64(A_curr[i, k])
                q_old_lin += ak_stored * XZT64[i, k]
                hk_stored = np.float64(0.0)
                for l in range(k_dim):
                    hk_stored += np.float64(A_curr[i, l]) * ZZT64[l, k]
                q_old_quad += ak_stored * hk_stored
            q_old = q_old_quad - np.float64(2.0) * q_old_lin

            dot_ah = np.float64(0.0)
            dot_a_half_g = np.float64(0.0)
            min_half_g = np.float64(1e300)
            max_half_g = np.float64(-1e300)
            j_min = 0
            j_max = -1
            for k in range(k_dim):
                hk = np.float64(0.0)
                for l in range(k_dim):
                    hk += a_row[l] * ZZT64[l, k]
                h_row[k] = hk
                half_gk = hk - XZT64[i, k]
                ak = a_row[k]
                dot_ah += ak * hk
                dot_a_half_g += ak * half_gk
                if half_gk < min_half_g:
                    min_half_g = half_gk
                    j_min = k
                if ak > np.float64(0.0) and half_gk > max_half_g:
                    max_half_g = half_gk
                    j_max = k

            gap_fw = np.float64(2.0) * (dot_a_half_g - min_half_g)
            a_jmax = a_row[j_max] if j_max >= 0 else np.float64(1.0)
            gap_away = (
                np.float64(2.0) * (max_half_g - dot_a_half_g)
                if (j_max >= 0 and a_jmax < np.float64(1.0 - 1e-12))
                else np.float64(-1.0)
            )

            if gap_fw <= gap_tol and gap_away <= gap_tol:
                continue

            if gap_fw >= gap_away:
                # Standard Frank-Wolfe step towards e_{j_min}
                curv = ZZT64[j_min, j_min] - np.float64(2.0) * h_row[j_min] + dot_ah
                if curv > curv_tol:
                    mu_opt = gap_fw / (np.float64(2.0) * curv)
                    if mu_opt > np.float64(1.0):
                        mu_opt = np.float64(1.0)
                else:
                    mu_opt = np.float64(1.0)

                if mu_opt * gap_fw - (mu_opt * mu_opt) * curv <= np.float64(0.0):
                    continue

                if mu_opt >= np.float64(1.0):
                    for k in range(k_dim):
                        cand_row[k] = np.float64(0.0)
                    cand_row[j_min] = np.float64(1.0)
                else:
                    one_minus_mu = np.float64(1.0) - mu_opt
                    for k in range(k_dim):
                        cand_row[k] = one_minus_mu * a_row[k]
                    cand_row[j_min] += mu_opt
            else:
                # Away step away from active vertex e_{j_max}: d = a_i - e_{j_max}
                curv = ZZT64[j_max, j_max] - np.float64(2.0) * h_row[j_max] + dot_ah
                mu_max = a_jmax / (np.float64(1.0) - a_jmax)
                if curv > curv_tol:
                    mu_opt = gap_away / (np.float64(2.0) * curv)
                    if mu_opt > mu_max:
                        mu_opt = mu_max
                else:
                    mu_opt = mu_max

                if mu_opt * gap_away - (mu_opt * mu_opt) * curv <= np.float64(0.0):
                    continue

                if mu_opt >= mu_max - np.float64(1e-12):
                    for k in range(k_dim):
                        cand_row[k] = a_row[k]
                    cand_row[j_max] = np.float64(0.0)
                else:
                    one_plus_mu = np.float64(1.0) + mu_opt
                    for k in range(k_dim):
                        cand_row[k] = one_plus_mu * a_row[k]
                    val_j = cand_row[j_max] - mu_opt
                    cand_row[j_max] = val_j if val_j > np.float64(0.0) else np.float64(0.0)

            # Renormalize candidate row in float64 and float32 to enforce exact simplex invariance
            s64 = np.float64(0.0)
            for k in range(k_dim):
                if cand_row[k] < np.float64(0.0):
                    cand_row[k] = np.float64(0.0)
                s64 += cand_row[k]
            if s64 <= np.float64(0.0):
                continue
            inv64 = np.float64(1.0) / s64
            s32 = np.float64(0.0)
            for k in range(k_dim):
                c32 = np.float32(cand_row[k] * inv64)
                cand_f32[k] = c32
                s32 += np.float64(c32)
            if s32 <= np.float64(0.0):
                continue
            inv32 = np.float64(1.0) / s32
            for k in range(k_dim):
                cand_f32[k] = np.float32(np.float64(cand_f32[k]) * inv32)

            # Evaluate actual feasible float32 step before committing
            q_new_quad = np.float64(0.0)
            q_new_lin = np.float64(0.0)
            for k in range(k_dim):
                ck = np.float64(cand_f32[k])
                q_new_lin += ck * XZT64[i, k]
                hk_new = np.float64(0.0)
                for l in range(k_dim):
                    hk_new += np.float64(cand_f32[l]) * ZZT64[l, k]
                q_new_quad += ck * hk_new
            q_new = q_new_quad - np.float64(2.0) * q_new_lin

            if q_new < q_old:
                for k in range(k_dim):
                    A_curr[i, k] = cand_f32[k]
                total_drop += q_old - q_new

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
    """Updates the B matrix given the dictionary X, weighted data WX, and A."""
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)
    assert (WX.shape[0] == A.shape[0]) and (B.shape[1] == X.shape[0]) and (WX.shape[1] == X.shape[1])
    del line_search_max_iter, rel_tol_ls

    derivative_max_iter_i32 = np.int32(derivative_max_iter)
    rel_tol_conv_f32 = np.float32(rel_tol_conv)
    X_arr = np.ascontiguousarray(X, dtype=np.float32)
    B_arr = np.ascontiguousarray(B, dtype=np.float32)

    if alpha is None:
        AT_A64, AT_WX64, norm_WX_sq = _compute_B_sufficient_stats_f64(A, WX)
    else:
        eff_A64 = np.asarray(alpha, dtype=np.float64)[None, :] * np.asarray(A, dtype=np.float64)
        AT_A64, AT_WX64, norm_WX_sq = _compute_B_sufficient_stats_f64(eff_A64, WX)

    return _compute_B_frank_wolfe_core_jit(
        X=X_arr,
        AT_A64=AT_A64,
        AT_WX64=AT_WX64,
        norm_WX_sq=norm_WX_sq,
        B=B_arr,
        derivative_max_iter=derivative_max_iter_i32,
        rel_tol_conv=rel_tol_conv_f32,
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
def _update_B_fw_inplace(B: np.ndarray, argmins: np.ndarray, mu: np.float64) -> None:
    n_rows, n_cols = B.shape
    if mu >= np.float64(1.0):
        for r in range(n_rows):
            for c in range(n_cols):
                B[r, c] = np.float32(0.0)
            B[r, argmins[r]] = np.float32(1.0)
        return
    one_minus_mu = np.float64(1.0) - mu
    for r in range(n_rows):
        row_s = np.float64(0.0)
        idx_r = argmins[r]
        for c in range(n_cols):
            v = np.float64(B[r, c]) * one_minus_mu
            if c == idx_r:
                v += mu
            b32 = np.float32(v)
            B[r, c] = b32
            row_s += np.float64(b32)
        if row_s > np.float64(0.0) and abs(row_s - np.float64(1.0)) > np.float64(1e-7):
            inv_s = np.float64(1.0) / row_s
            for c in range(n_cols):
                B[r, c] = np.float32(np.float64(B[r, c]) * inv_s)


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_B_frank_wolfe_core_jit(
    X: np.ndarray,
    AT_A64: np.ndarray,
    AT_WX64: np.ndarray,
    norm_WX_sq: np.float64,
    B: np.ndarray,
    derivative_max_iter: np.int32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    """Frank-Wolfe for B using incremental Z = B X and O(K^2 D) exact closed-form line search."""
    AT_A = AT_A64.astype(np.float32)
    AT_WX = AT_WX64.astype(np.float32)
    B_curr = B.copy()
    k_dim, d_dim = AT_WX64.shape
    Z_curr = np.dot(B_curr, X)  # K x D (maintained incrementally in O(K D) inside loop)
    D_Z = np.empty((k_dim, d_dim), dtype=np.float64)
    argmins = np.empty(k_dim, dtype=np.int64)

    curr_RSS = max(norm_WX_sq + _eval_quad_Z(Z_curr, AT_A64, AT_WX64), np.float64(0.0))
    rel_tol_conv64 = np.float64(rel_tol_conv)
    scale_ref = max(norm_WX_sq, np.float64(1e-30))

    for _ in range(derivative_max_iter):
        M = np.dot(AT_A, Z_curr) - AT_WX  # K x D (half-gradient wrt Z)
        G_half = np.dot(M, X.T)  # K x M_dict
        _row_argmins_2d(G_half, argmins)

        # Direction in Z-space: D_Z[k, d] = X[argmins[k], d] - Z_curr[k, d]
        gap = np.float64(0.0)
        for k in range(k_dim):
            idx_k = argmins[k]
            for d in range(d_dim):
                dz = np.float64(X[idx_k, d]) - np.float64(Z_curr[k, d])
                D_Z[k, d] = dz
                m_kd64 = np.float64(0.0)
                for j in range(k_dim):
                    m_kd64 += AT_A64[k, j] * np.float64(Z_curr[j, d])
                m_kd64 -= AT_WX64[k, d]
                gap -= np.float64(2.0) * m_kd64 * dz

        if gap <= np.float64(1e-12) * scale_ref:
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

        if curv > np.float64(1e-18) * scale_ref:
            mu_opt = gap / (np.float64(2.0) * curv)
            if mu_opt > np.float64(1.0):
                mu_opt = np.float64(1.0)
        else:
            mu_opt = np.float64(1.0)

        drop = mu_opt * gap - (mu_opt * mu_opt) * curv
        if drop <= np.float64(0.0):
            break

        _update_B_fw_inplace(B_curr, argmins, mu_opt)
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
    line_search_max_iter: int | np.int32 = 10,
    rel_tol_ls: float | np.float32 = 0.0,
    rel_tol_conv: float | np.float32 = 1e-4,
) -> np.ndarray:
    """Updates the relaxation vector alpha given X, WX, B, and A."""
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)
    assert (WX.shape[0] == A.shape[0]) and (B.shape[1] == X.shape[0]) and (WX.shape[1] == X.shape[1])

    delta_f32 = np.float32(delta)
    derivative_max_iter_i32 = np.int32(derivative_max_iter)
    line_search_max_iter_i32 = np.int32(line_search_max_iter)
    rel_tol_ls_f32 = np.float32(rel_tol_ls)
    rel_tol_conv_f32 = np.float32(rel_tol_conv)

    AT_A64, AT_WX64, norm_WX_sq = _compute_B_sufficient_stats_f64(A, WX)
    B_X = np.ascontiguousarray(np.asarray(B, dtype=np.float64) @ np.asarray(X, dtype=np.float64), dtype=np.float32)
    obs_nd = np.float32(WX.shape[0] * WX.shape[1])

    return _compute_alpha_jit(
        B_X=B_X,
        AT_A64=AT_A64,
        AT_WX64=AT_WX64,
        norm_WX_sq=norm_WX_sq,
        obs_nd=obs_nd,
        alpha=np.ascontiguousarray(alpha, dtype=np.float32),
        delta=delta_f32,
        derivative_max_iter=derivative_max_iter_i32,
        line_search_max_iter=line_search_max_iter_i32,
        rel_tol_ls=rel_tol_ls_f32,
        rel_tol_conv=rel_tol_conv_f32,
    )


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_alpha_jit(
    B_X: np.ndarray,
    AT_A64: np.ndarray,
    AT_WX64: np.ndarray,
    norm_WX_sq: np.float64,
    obs_nd: np.float32,
    alpha: np.ndarray,
    delta: np.float32,
    derivative_max_iter: np.int32,
    line_search_max_iter: np.int32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    """Update alpha entirely in O(K^2 D) sufficient-statistics space without touching N-sized arrays in the loop."""
    bx_var = _sum_sq_f64(B_X) / np.float64(max(B_X.size, 1))
    mu = np.float32(1.0)
    if bx_var > 1e2 or (bx_var > 1e-35 and bx_var < 0.1):
        mu = np.float32(min(max(1.0 / bx_var, 1e-30), 1e30))
    min_mu = np.float32(1e-35)
    rss_floor = max(np.float64(1e-9) * norm_WX_sq, np.float64(1e-300))

    AT_A = AT_A64.astype(np.float32)
    AT_WX = AT_WX64.astype(np.float32)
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
        G_alpha = (np.float32(2.0) / obs_nd) * np.sum((np.dot(AT_A, alpha_B_X) - AT_WX) * B_X, axis=1)

        accepted = False
        cand_q = prev_q
        alpha_cand = alpha_curr
        q_bound = prev_q + rel_tol_ls64 * prev_RSS
        for _ in range(line_search_max_iter):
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
            if mu < min_mu:
                break
            continue

        alpha_curr = alpha_cand
        cand_RSS = max(norm_WX_sq + cand_q, np.float64(0.0))
        delta_RSS = abs(prev_q - cand_q)
        prev_q = cand_q
        denom = prev_RSS if prev_RSS > rss_floor else rss_floor
        prev_RSS = cand_RSS
        if (delta_RSS / denom) < rel_tol_conv64:
            break
    return alpha_curr
