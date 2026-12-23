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

from ._threading import _can_use_numba_parallel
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
    k_dim = Z.shape[0]
    if n_features == 1:
        acc1 = np.float64(0.0)
        for i in range(n_samples):
            az = np.float32(0.0)
            for k in range(k_dim):
                az += A[i, k] * Z[k, 0]
            diff1 = np.float64(X[i, 0]) - np.float64(az)
            acc1 += diff1 * diff1
        return np.float32(acc1)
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
    dummy_a = np.empty(1, dtype=np.float32)
    Z = _matmul_BX_f32_jit(B, X, dummy_a, False)
    return _compute_RSS_AZ(WX, A, Z)


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_RSS_ABXalpha(X: np.ndarray, A: np.ndarray, B: np.ndarray, WX: np.ndarray, alpha: np.ndarray) -> np.float32:
    Z = _matmul_BX_f32_jit(B, X, alpha, True)
    return _compute_RSS_AZ(WX, A, Z)


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _step_and_normalize_rows(prev_M: np.ndarray, G: np.ndarray, mu: np.float32) -> np.ndarray:
    out = np.empty_like(prev_M)
    _step_and_normalize_rows_into(prev_M, G, mu, out)
    return out


@jit(nopython=True, inline="always", fastmath=True, nogil=True)  # pragma: no cover
def _step_and_normalize_one_row(
    prev_M: np.ndarray, G: np.ndarray, mu64: np.float64, i: int, n_cols: int, out: np.ndarray
) -> None:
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
def _step_and_normalize_rows_into(prev_M: np.ndarray, G: np.ndarray, mu: np.float32, out: np.ndarray) -> None:
    n_rows, n_cols = prev_M.shape
    mu64 = np.float64(mu)
    for i in range(n_rows):
        _step_and_normalize_one_row(prev_M, G, mu64, i, n_cols, out)


@jit(nopython=True, parallel=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _step_and_normalize_rows_into_parallel(prev_M: np.ndarray, G: np.ndarray, mu: np.float32, out: np.ndarray) -> None:
    n_rows, n_cols = prev_M.shape
    mu64 = np.float64(mu)
    for i in prange(n_rows):
        _step_and_normalize_one_row(prev_M, G, mu64, i, n_cols, out)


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


@jit(nopython=True, inline="always", nogil=True)  # pragma: no cover
def _eval_quad_A_one_chunk(
    A: np.ndarray,
    XZT64: np.ndarray,
    c_idx: int,
    s: int,
    e: int,
    k_dim: int,
    part_ATA: np.ndarray,
    part_lin: np.ndarray,
) -> None:
    for r in range(k_dim):
        for c in range(r, k_dim):
            part_ATA[c_idx, r, c] = np.float64(0.0)
    lin_c = np.float64(0.0)
    for i in range(s, e):
        row_lin = np.float64(0.0)
        for r in range(k_dim):
            ar = np.float64(A[i, r])
            row_lin += ar * XZT64[i, r]
            if ar != np.float64(0.0):
                for c in range(r, k_dim):
                    part_ATA[c_idx, r, c] += ar * np.float64(A[i, c])
        lin_c += row_lin
    part_lin[c_idx] = lin_c


@jit(nopython=True, inline="always", nogil=True)  # pragma: no cover
def _eval_quad_A_combine_chunks(
    ZZT64: np.ndarray,
    n_chunks: int,
    k_dim: int,
    part_ATA: np.ndarray,
    part_lin: np.ndarray,
) -> np.float64:
    ATA64 = np.zeros((k_dim, k_dim), dtype=np.float64)
    lin = np.float64(0.0)
    for c_idx in range(n_chunks):
        lin += part_lin[c_idx]
        for r in range(k_dim):
            for c in range(r, k_dim):
                ATA64[r, c] += part_ATA[c_idx, r, c]
    quad = np.float64(0.0)
    for r in range(k_dim):
        quad += ATA64[r, r] * ZZT64[r, r]
        for c in range(r + 1, k_dim):
            quad += np.float64(2.0) * ATA64[r, c] * ZZT64[r, c]
    return quad - np.float64(2.0) * lin


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _eval_quad_A_serial_into(
    A: np.ndarray,
    XZT64: np.ndarray,
    ZZT64: np.ndarray,
    part_ATA: np.ndarray,
    part_lin: np.ndarray,
) -> np.float64:
    """Serial fixed-4096-chunk IEEE-754 float64 reduction matching _eval_quad_A_parallel_into bit-for-bit."""
    n_rows, k_dim = A.shape
    chunk = 4096
    n_chunks = (n_rows + chunk - 1) // chunk
    for c_idx in range(n_chunks):
        s = c_idx * chunk
        e = min(s + chunk, n_rows)
        _eval_quad_A_one_chunk(A, XZT64, c_idx, s, e, k_dim, part_ATA, part_lin)
    return _eval_quad_A_combine_chunks(ZZT64, n_chunks, k_dim, part_ATA, part_lin)


@jit(nopython=True, parallel=True, cache=True, nogil=True)  # pragma: no cover
def _eval_quad_A_parallel_into(
    A: np.ndarray,
    XZT64: np.ndarray,
    ZZT64: np.ndarray,
    part_ATA: np.ndarray,
    part_lin: np.ndarray,
) -> np.float64:
    """Deterministic fixed-4096-chunk IEEE-754 float64 reduction for <A^T A, Z Z^T> - 2 <A, X Z^T>."""
    n_rows, k_dim = A.shape
    chunk = 4096
    n_chunks = (n_rows + chunk - 1) // chunk
    for c_idx in prange(n_chunks):
        s = c_idx * chunk
        e = min(s + chunk, n_rows)
        _eval_quad_A_one_chunk(A, XZT64, c_idx, s, e, k_dim, part_ATA, part_lin)
    return _eval_quad_A_combine_chunks(ZZT64, n_chunks, k_dim, part_ATA, part_lin)


@jit(nopython=True, inline="always", fastmath=True, nogil=True)  # pragma: no cover
def _project_grad_A_one_row(A: np.ndarray, H: np.ndarray, XZT: np.ndarray, i: int, n_cols: int) -> None:
    dot_ag = np.float32(0.0)
    for j in range(n_cols):
        g_ij = np.float32(2.0) * (H[i, j] - XZT[i, j])
        H[i, j] = g_ij
        dot_ag += A[i, j] * g_ij
    for j in range(n_cols):
        H[i, j] -= dot_ag


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _project_grad_A_inplace(A: np.ndarray, H: np.ndarray, XZT: np.ndarray) -> None:
    """Transform H = A @ ZZT in-place into tangent-projected gradient G = 2*(H - XZT) - <A, G>."""
    n_rows, n_cols = A.shape
    for i in range(n_rows):
        _project_grad_A_one_row(A, H, XZT, i, n_cols)


@jit(nopython=True, parallel=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _project_grad_A_inplace_parallel(A: np.ndarray, H: np.ndarray, XZT: np.ndarray) -> None:
    """Parallel variant of _project_grad_A_inplace with an isolated Numba disk cache entry."""
    n_rows, n_cols = A.shape
    for i in prange(n_rows):
        _project_grad_A_one_row(A, H, XZT, i, n_cols)


@jit(nopython=True, inline="always", fastmath=True, nogil=True)  # pragma: no cover
def _fused_grad_A_one_row(
    A: np.ndarray, ZZT: np.ndarray, XZT: np.ndarray, G_out: np.ndarray, i: int, k_dim: int
) -> None:
    dot_ag = np.float32(0.0)
    for j in range(k_dim):
        acc = np.float32(0.0)
        for l in range(k_dim):
            acc += A[i, l] * ZZT[l, j]
        g_ij = np.float32(2.0) * (acc - XZT[i, j])
        G_out[i, j] = g_ij
        dot_ag += A[i, j] * g_ij
    for j in range(k_dim):
        G_out[i, j] -= dot_ag


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _fused_grad_A_serial(A: np.ndarray, ZZT: np.ndarray, XZT: np.ndarray, G_out: np.ndarray) -> None:
    """Serial variant of _fused_grad_A_parallel matching its per-row float32 arithmetic bit-for-bit."""
    n_rows, k_dim = A.shape
    for i in range(n_rows):
        _fused_grad_A_one_row(A, ZZT, XZT, G_out, i, k_dim)


@jit(nopython=True, parallel=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _fused_grad_A_parallel(A: np.ndarray, ZZT: np.ndarray, XZT: np.ndarray, G_out: np.ndarray) -> None:
    """Fuse H = A @ ZZT and tangent-space simplex gradient projection into preallocated G_out without BLAS calls."""
    n_rows, k_dim = A.shape
    for i in prange(n_rows):
        _fused_grad_A_one_row(A, ZZT, XZT, G_out, i, k_dim)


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


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _center_XZ_stats_blocked_jit(
    X: np.ndarray,
    Z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.float64]:
    """L2-blocked float64 centering and Gram formation without N x D float64 heap allocations."""
    n_rows, d_dim = X.shape
    k_dim = Z.shape[0]
    z_mean = np.zeros(d_dim, dtype=np.float64)
    for k in range(k_dim):
        for d in range(d_dim):
            z_mean[d] += np.float64(Z[k, d])
    k_denom = np.float64(max(k_dim, 1))
    for d in range(d_dim):
        z_mean[d] /= k_denom

    ZcT = np.empty((d_dim, k_dim), dtype=np.float64)
    for k in range(k_dim):
        for d in range(d_dim):
            ZcT[d, k] = np.float64(Z[k, d]) - z_mean[d]
    ZZT64 = np.ascontiguousarray(np.dot(ZcT.T, ZcT))
    XZT64 = np.empty((n_rows, k_dim), dtype=np.float64)

    blk = 4096
    Xc_buf = np.empty((min(blk, max(n_rows, 1)), d_dim), dtype=np.float64)
    norm_sq = np.float64(0.0)
    for s in range(0, n_rows, blk):
        e = s + blk
        if e > n_rows:
            e = n_rows
        m = e - s
        buf = Xc_buf[:m]
        for i in range(m):
            row = s + i
            acc = np.float64(0.0)
            for d in range(d_dim):
                v = np.float64(X[row, d]) - z_mean[d]
                buf[i, d] = v
                acc += v * v
            norm_sq += acc
        XZT64[s:e] = np.dot(buf, ZcT)
    return XZT64, ZZT64, norm_sq


def _center_XZ_stats_for_simplex_A(X: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.float64]:
    """Translate X and Z by the float64 centroid of Z and form float64 sufficient statistics."""
    X_arr = X if (isinstance(X, np.ndarray) and X.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(X)
    Z_arr = Z if (isinstance(Z, np.ndarray) and Z.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(Z)
    return _center_XZ_stats_blocked_jit(X_arr, Z_arr)


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _compute_B_stats_blocked_jit(
    A: np.ndarray,
    WX: np.ndarray,
    alpha: np.ndarray,
    has_alpha: bool,
    norm_wx_sq_in: np.float64,
) -> tuple[np.ndarray, np.ndarray, np.float64]:
    """L2-blocked float64 accumulation of (eff_A^T eff_A, eff_A^T WX, ||WX||_F^2) with zero N x D float64 copies."""
    n_rows, k_dim = A.shape
    d_dim = WX.shape[1]
    ATA64 = np.zeros((k_dim, k_dim), dtype=np.float64)
    ATWX64 = np.zeros((k_dim, d_dim), dtype=np.float64)
    blk = 4096
    buf_rows = min(blk, max(n_rows, 1))
    A_buf = np.empty((buf_rows, k_dim), dtype=np.float64)
    X_buf = np.empty((buf_rows, d_dim), dtype=np.float64)
    need_norm = norm_wx_sq_in < np.float64(0.0)
    norm_sq = np.float64(0.0) if need_norm else norm_wx_sq_in

    for s in range(0, n_rows, blk):
        e = s + blk
        if e > n_rows:
            e = n_rows
        m = e - s
        ab = A_buf[:m]
        xb = X_buf[:m]
        if has_alpha:
            for i in range(m):
                row = s + i
                for k in range(k_dim):
                    ab[i, k] = np.float64(alpha[k]) * np.float64(A[row, k])
        else:
            for i in range(m):
                row = s + i
                for k in range(k_dim):
                    ab[i, k] = np.float64(A[row, k])

        if need_norm:
            for i in range(m):
                row = s + i
                acc = np.float64(0.0)
                for d in range(d_dim):
                    v = np.float64(WX[row, d])
                    xb[i, d] = v
                    acc += v * v
                norm_sq += acc
        else:
            for i in range(m):
                row = s + i
                for d in range(d_dim):
                    xb[i, d] = np.float64(WX[row, d])

        ATA64 += np.dot(ab.T, ab)
        ATWX64 += np.dot(ab.T, xb)
    return ATA64, ATWX64, norm_sq


def _compute_B_sufficient_stats_f64(
    eff_A: np.ndarray,
    WX: np.ndarray,
    *,
    alpha: np.ndarray | None = None,
    precomputed_norm_wx_sq: float | np.float64 | None = None,
) -> tuple[np.ndarray, np.ndarray, np.float64]:
    """Form float64 sufficient statistics (eff_A^T eff_A, eff_A^T WX, ||WX||_F^2) without N x D float64 copies."""
    A_arr = eff_A if (isinstance(eff_A, np.ndarray) and eff_A.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(eff_A)
    WX_arr = WX if (isinstance(WX, np.ndarray) and WX.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(WX)
    norm_in = np.float64(-1.0) if precomputed_norm_wx_sq is None else np.float64(precomputed_norm_wx_sq)
    if alpha is None:
        dummy_alpha = np.empty(1, dtype=np.float32)
        return _compute_B_stats_blocked_jit(A_arr, WX_arr, dummy_alpha, False, norm_in)
    alpha_arr = np.ascontiguousarray(alpha)
    return _compute_B_stats_blocked_jit(A_arr, WX_arr, alpha_arr, True, norm_in)


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _matmul_BX_f32_jit(B: np.ndarray, X: np.ndarray, alpha: np.ndarray, has_alpha: bool) -> np.ndarray:
    """Compute (diag(alpha) B) @ X in row-major order over X, skipping zero entries of B and avoiding slow tall-inner BLAS."""
    k_dim, n_samples = B.shape
    d_dim = X.shape[1]
    Z64 = np.zeros((k_dim, d_dim), dtype=np.float64)
    for i in range(n_samples):
        for k in range(k_dim):
            b_ki = B[k, i]
            if b_ki != np.float32(0.0):
                w = np.float64(b_ki)
                for d in range(d_dim):
                    Z64[k, d] += w * np.float64(X[i, d])
    Z_out = np.empty((k_dim, d_dim), dtype=np.float32)
    if has_alpha:
        for k in range(k_dim):
            ak = np.float64(alpha[k])
            for d in range(d_dim):
                Z_out[k, d] = np.float32(ak * Z64[k, d])
    else:
        for k in range(k_dim):
            for d in range(d_dim):
                Z_out[k, d] = np.float32(Z64[k, d])
    return Z_out


def _matmul_BX_f32(B: np.ndarray, X: np.ndarray, alpha: np.ndarray | None = None) -> np.ndarray:
    B_arr = B if (isinstance(B, np.ndarray) and B.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(B, dtype=np.float32)
    X_arr = X if (isinstance(X, np.ndarray) and X.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(X, dtype=np.float32)
    if alpha is None:
        dummy_a = np.empty(1, dtype=np.float32)
        return _matmul_BX_f32_jit(B_arr, X_arr, dummy_a, False)
    return _matmul_BX_f32_jit(B_arr, X_arr, np.ascontiguousarray(alpha, dtype=np.float32), True)


def _eval_rss_from_b_stats(
    Z: np.ndarray,
    WX: np.ndarray,
    A_target: np.ndarray,
    b_stats: tuple[np.ndarray, np.ndarray, np.float64],
) -> float:
    """Evaluate ||WX - A_target @ Z||_F^2 in O(K^2 D) from sufficient statistics, falling back to exact block scan near 0."""
    Z32 = (
        Z
        if (isinstance(Z, np.ndarray) and Z.dtype == np.float32 and Z.flags["C_CONTIGUOUS"])
        else np.ascontiguousarray(Z, dtype=np.float32)
    )
    norm_wx_sq = float(b_stats[2])
    raw_rss64 = norm_wx_sq + float(_eval_quad_Z(Z32, b_stats[0], b_stats[1]))
    if raw_rss64 <= 1e-10 * max(norm_wx_sq, 1e-30):
        return float(_compute_RSS_AZ(X=WX, A=A_target, Z=Z32))
    return float(np.float32(raw_rss64))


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
    n_samples, n_feat = X64.shape
    k_dim = Z_c64.shape[0]
    inv_sqrt_d = 1.0 / np.sqrt(float(max(n_feat, 1)))
    scale_a = float(np.linalg.norm(Z_c64)) / np.sqrt(float(max(Z_c64.size, 1)))

    Zt_pad = np.empty((n_feat + 1, k_dim), dtype=np.float64)
    Zt_pad[:n_feat, :] = Z_c64.T
    b_pad = np.empty(n_feat + 1, dtype=np.float64)
    A_out = np.empty((n_samples, k_dim), dtype=np.float64)
    max_nnls_iter = 5 * k_dim
    uni = 1.0 / float(max(k_dim, 1))

    for n in range(n_samples):
        row_rms = float(np.linalg.norm(X64[n])) * inv_sqrt_d
        s_n = max(scale_a, row_rms)
        lam_n = LAMBDA * s_n if s_n > 1e-300 else float(LAMBDA)
        Zt_pad[n_feat, :] = lam_n
        b_pad[:n_feat] = X64[n]
        b_pad[n_feat] = lam_n
        sol = nnls(A=Zt_pad, b=b_pad, maxiter=max_nnls_iter)[0]
        rsum = float(sol.sum())
        if rsum > 0.0:
            A_out[n, :] = sol / rsum
        else:
            A_out[n, :] = uni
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
    *,
    b_stats: tuple[np.ndarray, np.ndarray, np.float64] | None = None,
    **_extra: object,
) -> np.ndarray:
    del derivative_max_iter, line_search_max_iter, rel_tol_ls, rel_tol_conv, b_stats, _extra
    assert (WX.shape[0] == A.shape[0]) and (WX.shape[1] == X.shape[1])
    if B is not None:
        assert (B.shape[0] == A.shape[1]) and (B.shape[1] == X.shape[0])

    X64 = np.asarray(X, dtype=np.float64)
    x_mean = X64.mean(axis=0, keepdims=True)
    Xc64 = X64 - x_mean
    Z = np.linalg.lstsq(a=np.asarray(A, dtype=np.float64), b=np.asarray(WX, dtype=np.float64), rcond=None)[0]
    n_dict, n_feat = Xc64.shape
    k_dim = Z.shape[0]
    inv_sqrt_d = 1.0 / np.sqrt(float(max(n_feat, 1)))
    rms_xc = float(np.linalg.norm(Xc64)) / np.sqrt(float(max(Xc64.size, 1)))

    Xt_pad = np.empty((n_feat + 1, n_dict), dtype=np.float64)
    b_pad = np.empty(n_feat + 1, dtype=np.float64)
    B_out = np.empty((k_dim, n_dict), dtype=np.float64)
    max_nnls_iter = 5 * n_dict
    uni = 1.0 / float(max(n_dict, 1))
    x_mean_1d = x_mean.ravel()

    if alpha is None:
        Xt_pad[:n_feat, :] = Xc64.T
    for k in range(k_dim):
        ak = 1.0 if alpha is None else float(alpha[k])
        if alpha is not None:
            Xt_pad[:n_feat, :] = ak * Xc64.T
        zk_c = Z[k] - ak * x_mean_1d
        s_k = max(abs(ak) * rms_xc, float(np.linalg.norm(zk_c)) * inv_sqrt_d)
        lam_k = LAMBDA * s_k if s_k > 1e-300 else float(LAMBDA)
        Xt_pad[n_feat, :] = lam_k
        b_pad[:n_feat] = zk_c
        b_pad[n_feat] = lam_k
        sol = nnls(A=Xt_pad, b=b_pad, maxiter=max_nnls_iter)[0]
        rsum = float(sol.sum())
        if rsum > 0.0:
            B_out[k, :] = sol / rsum
        else:
            B_out[k, :] = uni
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

    if A_arr.shape[0] >= 8192:
        use_par = _can_use_numba_parallel(A_arr.shape[0], min_work=8192)
        return _compute_A_projected_gradients_parallel_jit(
            XZT64=XZT64,
            ZZT64=ZZT64,
            norm_X_sq=norm_X_sq,
            A=A_arr,
            derivative_max_iter=derivative_max_iter,
            line_search_max_iter=line_search_max_iter,
            rel_tol_ls=rel_tol_ls,
            rel_tol_conv=rel_tol_conv,
            use_parallel=use_par,
        )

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
    means = np.zeros(n_cols, dtype=np.float64)
    for i in range(n_rows):
        for j in range(n_cols):
            means[j] += np.float64(M[i, j])
    inv_n = np.float64(1.0) / np.float64(n_rows)
    for j in range(n_cols):
        means[j] *= inv_n
    acc = np.float64(0.0)
    for i in range(n_rows):
        row_acc = np.float64(0.0)
        for j in range(n_cols):
            d = np.float64(M[i, j]) - means[j]
            row_acc += d * d
        acc += row_acc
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
    if mean_z_sq > 1e-35 and mean_z_sq < 0.1:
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


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_A_projected_gradients_parallel_jit(
    XZT64: np.ndarray,
    ZZT64: np.ndarray,
    norm_X_sq: np.float64,
    A: np.ndarray,
    derivative_max_iter: np.int32,
    line_search_max_iter: np.int32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
    use_parallel: bool = True,
) -> np.ndarray:
    n_rows, k_arch = A.shape
    c_trace = np.float64(0.0)
    for i in range(k_arch):
        c_trace += ZZT64[i, i]
    mean_z_sq = c_trace / np.float64(max(k_arch, 1))
    mu = np.float32(1.0)
    if mean_z_sq > 1e-35 and mean_z_sq < 0.1:
        mu = np.float32(min(max(1.0 / mean_z_sq, 1e-30), 1e30))
    min_mu = np.float32(1e-35)
    rss_floor = max(np.float64(1e-9) * norm_X_sq, np.float64(1e-300))

    XZT = XZT64.astype(np.float32)
    ZZT = ZZT64.astype(np.float32)

    A_curr = A.copy()
    A_cand = np.empty_like(A_curr)
    G_buf = np.empty_like(A_curr)
    n_chunks = (n_rows + 4095) // 4096
    part_ATA = np.empty((n_chunks, k_arch, k_arch), dtype=np.float64)
    part_lin = np.empty(n_chunks, dtype=np.float64)

    prev_q = (
        _eval_quad_A_parallel_into(A_curr, XZT64, ZZT64, part_ATA, part_lin)
        if use_parallel
        else _eval_quad_A_serial_into(A_curr, XZT64, ZZT64, part_ATA, part_lin)
    )
    prev_RSS = max(norm_X_sq + prev_q, np.float64(0.0))
    rel_tol_ls64 = np.float64(rel_tol_ls)
    rel_tol_conv64 = np.float64(rel_tol_conv)
    use_fused_grad = k_arch <= 32

    for _ in range(derivative_max_iter):
        if use_fused_grad:
            if use_parallel:
                _fused_grad_A_parallel(A_curr, ZZT, XZT, G_buf)
            else:
                _fused_grad_A_serial(A_curr, ZZT, XZT, G_buf)
            H = G_buf
        else:
            H = np.dot(A_curr, ZZT)
            if use_parallel:
                _project_grad_A_inplace_parallel(A_curr, H, XZT)
            else:
                _project_grad_A_inplace(A_curr, H, XZT)

        accepted = False
        accepted_mu = mu
        cand_q = prev_q
        q_bound = prev_q + rel_tol_ls64 * prev_RSS
        for _ in range(line_search_max_iter):
            if use_parallel:
                _step_and_normalize_rows_into_parallel(A_curr, H, mu, A_cand)
                cand_q = _eval_quad_A_parallel_into(A_cand, XZT64, ZZT64, part_ATA, part_lin)
            else:
                _step_and_normalize_rows_into(A_curr, H, mu, A_cand)
                cand_q = _eval_quad_A_serial_into(A_cand, XZT64, ZZT64, part_ATA, part_lin)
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
                if use_parallel:
                    _step_and_normalize_rows_into_parallel(A_curr, H, half_mu, A_half)
                    half_q = _eval_quad_A_parallel_into(A_half, XZT64, ZZT64, part_ATA, part_lin)
                else:
                    _step_and_normalize_rows_into(A_curr, H, half_mu, A_half)
                    half_q = _eval_quad_A_serial_into(A_half, XZT64, ZZT64, part_ATA, part_lin)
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
    *,
    b_stats: tuple[np.ndarray, np.ndarray, np.float64] | None = None,
    x_var: float | np.float64 | None = None,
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
    x_var_f64 = _centered_mean_sq_f64(X_arr) if x_var is None else np.float64(x_var)

    if alpha is None:
        ls_iters = np.int32(20 if line_search_max_iter is None else line_search_max_iter)
        AT_A64, AT_WX64, norm_WX_sq = _compute_B_sufficient_stats_f64(A, WX) if b_stats is None else b_stats
    else:
        ls_iters = np.int32(40 if line_search_max_iter is None else line_search_max_iter)
        AT_A64, AT_WX64, norm_WX_sq = (
            _compute_B_sufficient_stats_f64(A, WX, alpha=alpha) if b_stats is None else b_stats
        )
    if B_arr.shape[1] >= 8192:
        use_par_b = _can_use_numba_parallel(B_arr.shape[1], min_work=8192)
        return _compute_B_projected_gradients_parallel_jit(
            X=X_arr,
            x_var=x_var_f64,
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
            use_parallel=use_par_b,
        )

    return _compute_B_projected_gradients_core_jit(
        X=X_arr,
        x_var=x_var_f64,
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
    x_var: np.float64,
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
    dummy_alpha = np.empty(1, dtype=np.float32)
    d_dim = X.shape[1]
    k_dim, n_cols = B_curr.shape
    Z_curr = _matmul_BX_f32_jit(B_curr, X, dummy_alpha, False)
    prev_q = _eval_quad_Z(Z_curr, AT_A64, AT_WX64)
    prev_RSS = max(norm_WX_sq + prev_q, np.float64(0.0))
    rel_tol_ls64 = np.float64(rel_tol_ls)
    rel_tol_conv64 = np.float64(rel_tol_conv)
    G_1d = np.empty((k_dim, n_cols), dtype=np.float32) if d_dim == 1 else np.empty((1, 1), dtype=np.float32)

    for _ in range(derivative_max_iter):
        M = scale_grad * (np.dot(AT_A, Z_curr) - AT_WX)  # K x D
        if d_dim == 1:
            for k in range(k_dim):
                mk0 = M[k, 0]
                for j in range(n_cols):
                    G_1d[k, j] = mk0 * X[j, 0]
            G = G_1d
        else:
            G = np.dot(M, X.T)  # K x M_dict
        _project_grad_rows_inplace(B_curr, G)

        accepted = False
        cand_q = prev_q
        Z_cand = Z_curr
        q_bound = prev_q + rel_tol_ls64 * prev_RSS
        for _ in range(line_search_max_iter):
            _step_and_normalize_rows_into(B_curr, G, mu, B_cand)
            Z_cand = _matmul_BX_f32_jit(B_cand, X, dummy_alpha, False) if d_dim == 1 else np.dot(B_cand, X)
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


@jit(nopython=True, inline="always", nogil=True)  # pragma: no cover
def _b_dots_one_chunk(
    B: np.ndarray, G: np.ndarray, c_idx: int, s: int, e: int, k_dim: int, part_dots: np.ndarray
) -> None:
    for k in range(k_dim):
        acc = np.float64(0.0)
        for j in range(s, e):
            acc += np.float64(B[k, j]) * np.float64(G[k, j])
        part_dots[c_idx, k] = acc


@jit(nopython=True, inline="always", nogil=True)  # pragma: no cover
def _b_dots_combine(n_chunks: int, k_dim: int, part_dots: np.ndarray) -> np.ndarray:
    dots = np.empty(k_dim, dtype=np.float32)
    for k in range(k_dim):
        s_k = np.float64(0.0)
        for c_idx in range(n_chunks):
            s_k += part_dots[c_idx, k]
        dots[k] = np.float32(s_k)
    return dots


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _b_dots_chunked_serial(B: np.ndarray, G: np.ndarray, part_dots: np.ndarray) -> np.ndarray:
    """Serial 2048-cell chunked inner products <B_k, G_k> matching _b_dots_chunked_parallel bit-for-bit."""
    k_dim, n_cols = B.shape
    chunk = 2048
    n_chunks = (n_cols + chunk - 1) // chunk
    for c_idx in range(n_chunks):
        s = c_idx * chunk
        e = min(s + chunk, n_cols)
        _b_dots_one_chunk(B, G, c_idx, s, e, k_dim, part_dots)
    return _b_dots_combine(n_chunks, k_dim, part_dots)


@jit(nopython=True, parallel=True, cache=True, nogil=True)  # pragma: no cover
def _b_dots_chunked_parallel(B: np.ndarray, G: np.ndarray, part_dots: np.ndarray) -> np.ndarray:
    """Compute row inner products <B_k, G_k> across deterministic 2048-cell chunks."""
    k_dim, n_cols = B.shape
    chunk = 2048
    n_chunks = (n_cols + chunk - 1) // chunk
    for c_idx in prange(n_chunks):
        s = c_idx * chunk
        e = min(s + chunk, n_cols)
        _b_dots_one_chunk(B, G, c_idx, s, e, k_dim, part_dots)
    return _b_dots_combine(n_chunks, k_dim, part_dots)


@jit(nopython=True, inline="always", fastmath=True, nogil=True)  # pragma: no cover
def _b_ls_trial_one_tile(
    B: np.ndarray,
    G: np.ndarray,
    dots: np.ndarray,
    mu64: np.float64,
    X: np.ndarray,
    c_idx: int,
    s: int,
    e: int,
    k_dim: int,
    d_dim: int,
    part_sum: np.ndarray,
    part_Z: np.ndarray,
) -> None:
    for k in range(k_dim):
        part_sum[c_idx, k] = np.float64(0.0)
        for d in range(d_dim):
            part_Z[c_idx, k, d] = np.float64(0.0)
    for j in range(s, e):
        for k in range(k_dim):
            val = np.float64(B[k, j]) - mu64 * (np.float64(G[k, j]) - np.float64(dots[k]))
            if val > np.float64(0.0):
                v64 = np.float64(np.float32(val))
                part_sum[c_idx, k] += v64
                for d in range(d_dim):
                    part_Z[c_idx, k, d] += v64 * np.float64(X[j, d])


@jit(nopython=True, inline="always", fastmath=True, nogil=True)  # pragma: no cover
def _b_ls_trial_combine(
    Z_prev: np.ndarray, n_chunks: int, k_dim: int, d_dim: int, part_sum: np.ndarray, part_Z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    Z_cand = np.empty((k_dim, d_dim), dtype=np.float32)
    rsums = np.empty(k_dim, dtype=np.float64)
    for k in range(k_dim):
        tot = np.float64(0.0)
        for c_idx in range(n_chunks):
            tot += part_sum[c_idx, k]
        rsums[k] = tot
        if tot > np.float64(0.0):
            inv_s = np.float64(1.0) / tot
            for d in range(d_dim):
                acc_d = np.float64(0.0)
                for c_idx in range(n_chunks):
                    acc_d += part_Z[c_idx, k, d]
                Z_cand[k, d] = np.float32(acc_d * inv_s)
        else:
            for d in range(d_dim):
                Z_cand[k, d] = Z_prev[k, d]
    return Z_cand, rsums


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _b_ls_trial_tiled_serial(
    B: np.ndarray,
    G: np.ndarray,
    dots: np.ndarray,
    mu: np.float32,
    X: np.ndarray,
    Z_prev: np.ndarray,
    part_sum: np.ndarray,
    part_Z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Serial 2048-cell tiled B line-search trial matching _b_ls_trial_tiled_parallel bit-for-bit."""
    k_dim, n_cols = B.shape
    d_dim = X.shape[1]
    mu64 = np.float64(mu)
    chunk = 2048
    n_chunks = (n_cols + chunk - 1) // chunk
    for c_idx in range(n_chunks):
        s = c_idx * chunk
        e = min(s + chunk, n_cols)
        _b_ls_trial_one_tile(B, G, dots, mu64, X, c_idx, s, e, k_dim, d_dim, part_sum, part_Z)
    return _b_ls_trial_combine(Z_prev, n_chunks, k_dim, d_dim, part_sum, part_Z)


@jit(nopython=True, parallel=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _b_ls_trial_tiled_parallel(
    B: np.ndarray,
    G: np.ndarray,
    dots: np.ndarray,
    mu: np.float32,
    X: np.ndarray,
    Z_prev: np.ndarray,
    part_sum: np.ndarray,
    part_Z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate candidate archetypes Z_cand = B_cand @ X in L2-resident 2048-cell tiles without materializing K x N B_cand."""
    k_dim, n_cols = B.shape
    d_dim = X.shape[1]
    mu64 = np.float64(mu)
    chunk = 2048
    n_chunks = (n_cols + chunk - 1) // chunk
    for c_idx in prange(n_chunks):
        s = c_idx * chunk
        e = min(s + chunk, n_cols)
        _b_ls_trial_one_tile(B, G, dots, mu64, X, c_idx, s, e, k_dim, d_dim, part_sum, part_Z)
    return _b_ls_trial_combine(Z_prev, n_chunks, k_dim, d_dim, part_sum, part_Z)


@jit(nopython=True, inline="always", fastmath=True, nogil=True)  # pragma: no cover
def _b_commit_one_chunk(
    B_prev: np.ndarray,
    G: np.ndarray,
    dots: np.ndarray,
    mu64: np.float64,
    inv_rsums: np.ndarray,
    has_pos: np.ndarray,
    s: int,
    e: int,
    k_dim: int,
    B_out: np.ndarray,
) -> None:
    for k in range(k_dim):
        if has_pos[k] != 0:
            dk = np.float64(dots[k])
            inv_s = inv_rsums[k]
            for j in range(s, e):
                val = np.float64(B_prev[k, j]) - mu64 * (np.float64(G[k, j]) - dk)
                if val > np.float64(0.0):
                    v32 = np.float32(val)
                    B_out[k, j] = np.float32(np.float64(v32) * inv_s)
                else:
                    B_out[k, j] = np.float32(0.0)
        else:
            for j in range(s, e):
                B_out[k, j] = B_prev[k, j]


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _b_commit_accepted_serial(
    B_prev: np.ndarray,
    G: np.ndarray,
    dots: np.ndarray,
    mu: np.float32,
    rsums: np.ndarray,
    B_out: np.ndarray,
) -> None:
    """Serial 2048-cell chunked commit matching _b_commit_accepted_parallel bit-for-bit."""
    k_dim, n_cols = B_prev.shape
    mu64 = np.float64(mu)
    chunk = 2048
    n_chunks = (n_cols + chunk - 1) // chunk
    inv_rsums = np.zeros(k_dim, dtype=np.float64)
    has_pos = np.zeros(k_dim, dtype=np.uint8)
    for k in range(k_dim):
        if rsums[k] > np.float64(0.0):
            inv_rsums[k] = np.float64(1.0) / rsums[k]
            has_pos[k] = 1
    for c_idx in range(n_chunks):
        s = c_idx * chunk
        e = min(s + chunk, n_cols)
        _b_commit_one_chunk(B_prev, G, dots, mu64, inv_rsums, has_pos, s, e, k_dim, B_out)


@jit(nopython=True, parallel=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _b_commit_accepted_parallel(
    B_prev: np.ndarray,
    G: np.ndarray,
    dots: np.ndarray,
    mu: np.float32,
    rsums: np.ndarray,
    B_out: np.ndarray,
) -> None:
    """Materialize accepted normalized B iterate in a single parallel pass over 2048-cell chunks."""
    k_dim, n_cols = B_prev.shape
    mu64 = np.float64(mu)
    chunk = 2048
    n_chunks = (n_cols + chunk - 1) // chunk
    inv_rsums = np.zeros(k_dim, dtype=np.float64)
    has_pos = np.zeros(k_dim, dtype=np.uint8)
    for k in range(k_dim):
        if rsums[k] > np.float64(0.0):
            inv_rsums[k] = np.float64(1.0) / rsums[k]
            has_pos[k] = 1

    for c_idx in prange(n_chunks):
        s = c_idx * chunk
        e = min(s + chunk, n_cols)
        _b_commit_one_chunk(B_prev, G, dots, mu64, inv_rsums, has_pos, s, e, k_dim, B_out)


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_B_projected_gradients_parallel_jit(
    X: np.ndarray,
    x_var: np.float64,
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
    use_parallel: bool = True,
) -> np.ndarray:
    k_dim, n_cols = B.shape
    d_dim = X.shape[1]
    mu = np.float32(1.0)
    if x_var > 1e2 or (x_var > 1e-35 and x_var < 0.1):
        mu = np.float32(min(max(1.0 / x_var, 1e-30), 1e30))
    eff_min_mu = min(min_mu, np.float32(1e-35))
    rss_floor = max(np.float64(1e-9) * norm_WX_sq, np.float64(1e-300))
    AT_A = AT_A64.astype(np.float32)
    AT_WX = AT_WX64.astype(np.float32)
    scale_grad = np.float32(2.0) / obs_nd

    B_curr = B.copy()
    B_next = np.empty_like(B_curr)
    dummy_alpha = np.empty(1, dtype=np.float32)
    Z_curr = _matmul_BX_f32_jit(B_curr, X, dummy_alpha, False)
    prev_q = _eval_quad_Z(Z_curr, AT_A64, AT_WX64)
    prev_RSS = max(norm_WX_sq + prev_q, np.float64(0.0))
    rel_tol_ls64 = np.float64(rel_tol_ls)
    rel_tol_conv64 = np.float64(rel_tol_conv)

    n_chunks = (n_cols + 2047) // 2048
    part_dots = np.empty((n_chunks, k_dim), dtype=np.float64)
    part_sum = np.empty((n_chunks, k_dim), dtype=np.float64)
    part_Z = np.empty((n_chunks, k_dim, d_dim), dtype=np.float64)
    accepted_rsums = np.zeros(k_dim, dtype=np.float64)
    G_1d = np.empty((k_dim, n_cols), dtype=np.float32) if d_dim == 1 else np.empty((1, 1), dtype=np.float32)

    for _ in range(derivative_max_iter):
        M = scale_grad * (np.dot(AT_A, Z_curr) - AT_WX)  # K x D
        if d_dim == 1:
            for k in range(k_dim):
                mk0 = M[k, 0]
                for j in range(n_cols):
                    G_1d[k, j] = mk0 * X[j, 0]
            G = G_1d
        else:
            G = np.dot(M, X.T)  # K x N
        dots = (
            _b_dots_chunked_parallel(B_curr, G, part_dots)
            if use_parallel
            else _b_dots_chunked_serial(B_curr, G, part_dots)
        )

        accepted = False
        accepted_mu = mu
        cand_q = prev_q
        Z_cand = Z_curr
        q_bound = prev_q + rel_tol_ls64 * prev_RSS
        for _ in range(line_search_max_iter):
            if use_parallel:
                Z_cand, rsums = _b_ls_trial_tiled_parallel(B_curr, G, dots, mu, X, Z_curr, part_sum, part_Z)
            else:
                Z_cand, rsums = _b_ls_trial_tiled_serial(B_curr, G, dots, mu, X, Z_curr, part_sum, part_Z)
            cand_q = _eval_quad_Z(Z_cand, AT_A64, AT_WX64)
            if cand_q <= q_bound:
                accepted_mu = mu
                accepted_rsums = rsums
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

        if use_parallel:
            _b_commit_accepted_parallel(B_curr, G, dots, accepted_mu, accepted_rsums, B_next)
        else:
            _b_commit_accepted_serial(B_curr, G, dots, accepted_mu, accepted_rsums, B_next)
        B_curr, B_next = B_next, B_curr
        Z_curr = Z_cand
        cand_RSS = max(norm_WX_sq + cand_q, np.float64(0.0))
        delta_RSS = abs(prev_q - cand_q)
        prev_q = cand_q
        denom = prev_RSS if prev_RSS > rss_floor else rss_floor
        prev_RSS = cand_RSS
        if (delta_RSS / denom) < rel_tol_conv64:
            break
    return B_curr


@jit(nopython=True, inline="always", nogil=True)  # pragma: no cover
def _fw_solve_row_chunk(
    XZT64: np.ndarray,
    ZZT64: np.ndarray,
    A_init: np.ndarray,
    max_iter: int,
    row_gap_tol: float,
    rel_gap: float,
    gap_floor: float,
    curv_tol: float,
    start_i: int,
    end_i: int,
    A_out: np.ndarray,
) -> None:
    """Solve independent row-simplex subproblems via register-resident float64 Away-Step Frank-Wolfe."""
    k_dim = XZT64.shape[1]
    a_row = np.empty(k_dim, dtype=np.float64)
    h_row = np.empty(k_dim, dtype=np.float64)
    c_row = np.empty(k_dim, dtype=np.float64)
    cand_f32 = np.empty(k_dim, dtype=np.float32)

    for i in range(start_i, end_i):
        q_vertex = 1e300
        for k in range(k_dim):
            ck = XZT64[i, k]
            c_row[k] = ck
            qv = ZZT64[k, k] - 2.0 * ck
            if qv < q_vertex:
                q_vertex = qv

        # Initialize simplex-feasible float64 row a_row from A_init[i]
        s_init = 0.0
        has_neg = False
        n_pos = 0
        only_j = 0
        for k in range(k_dim):
            v_raw = A_init[i, k]
            if v_raw < np.float32(0.0):
                has_neg = True
            v = np.float64(v_raw)
            if v > 0.0:
                a_row[k] = v
                s_init += v
                n_pos += 1
                only_j = k
            else:
                a_row[k] = 0.0

        init_feasible = (not has_neg) and (abs(s_init - 1.0) <= 1e-6)
        if s_init > 0.0:
            if abs(s_init - 1.0) > 1e-12:
                inv_s = 1.0 / s_init
                for k in range(k_dim):
                    a_row[k] *= inv_s
        else:
            uni = 1.0 / np.float64(k_dim)
            for k in range(k_dim):
                a_row[k] = uni
            n_pos = k_dim

        if max_iter > 0:
            # Initial h_row = ZZT64 @ a_row (O(K) if 1-hot vertex, else O(K * n_pos))
            if n_pos == 1:
                for k in range(k_dim):
                    h_row[k] = ZZT64[only_j, k]
            else:
                for k in range(k_dim):
                    acc = 0.0
                    for ell in range(k_dim):
                        al = a_row[ell]
                        if al > 0.0:
                            acc += al * ZZT64[ell, k]
                    h_row[k] = acc

        moved = False
        for step in range(max_iter):
            dot_ah = 0.0
            dot_ag = 0.0
            min_g = 1e300
            max_g = -1e300
            j_min = 0
            j_max = -1
            for k in range(k_dim):
                hk = h_row[k]
                gk = hk - c_row[k]
                ak = a_row[k]
                dot_ah += ak * hk
                dot_ag += ak * gk
                if gk < min_g:
                    min_g = gk
                    j_min = k
                if ak > 1e-15 and gk > max_g:
                    max_g = gk
                    j_max = k

            # Simplex Frank-Wolfe duality gap upper-bounds q(a_i) - q(a_i*);
            # bound gap relative to row i's objective gain over its best single archetype vertex (immune to outlier-only edges)
            gap_fw = 2.0 * (dot_ag - min_g)
            tol_i = min(row_gap_tol, rel_gap * (q_vertex - (2.0 * dot_ag - dot_ah)))
            if gap_fw <= max(tol_i, gap_floor):
                break

            a_jmax = a_row[j_max] if j_max >= 0 else 1.0
            gap_away = 2.0 * (max_g - dot_ag) if (j_max >= 0 and a_jmax < 1.0 - 1e-12) else -1.0

            if gap_fw >= gap_away:
                curv = ZZT64[j_min, j_min] - 2.0 * h_row[j_min] + dot_ah
                if curv > curv_tol:
                    mu = gap_fw / (2.0 * curv)
                    if mu > 1.0:
                        mu = 1.0
                else:
                    mu = 1.0
                if mu * gap_fw - (mu * mu) * curv <= 0.0:
                    break
                moved = True
                if mu >= 1.0:
                    for k in range(k_dim):
                        a_row[k] = 0.0
                        h_row[k] = ZZT64[j_min, k]
                    a_row[j_min] = 1.0
                else:
                    om = 1.0 - mu
                    for k in range(k_dim):
                        a_row[k] = om * a_row[k]
                        h_row[k] = om * h_row[k] + mu * ZZT64[j_min, k]
                    a_row[j_min] += mu
            else:
                curv = ZZT64[j_max, j_max] - 2.0 * h_row[j_max] + dot_ah
                mu_max = a_jmax / (1.0 - a_jmax)
                if curv > curv_tol:
                    mu = gap_away / (2.0 * curv)
                    if mu > mu_max:
                        mu = mu_max
                else:
                    mu = mu_max
                if mu * gap_away - (mu * mu) * curv <= 0.0:
                    break
                moved = True
                if mu >= mu_max - 1e-13:
                    op_eff = 1.0 + mu_max
                    a_row[j_max] = 0.0
                    s_rem = 0.0
                    for k in range(k_dim):
                        if k != j_max:
                            a_row[k] *= op_eff
                            s_rem += a_row[k]
                    if s_rem > 0.0:
                        inv_rem = 1.0 / s_rem
                        for k in range(k_dim):
                            a_row[k] *= inv_rem
                    for k in range(k_dim):
                        h_row[k] = op_eff * h_row[k] - mu_max * ZZT64[j_max, k]
                else:
                    op = 1.0 + mu
                    for k in range(k_dim):
                        a_row[k] = op * a_row[k]
                        h_row[k] = op * h_row[k] - mu * ZZT64[j_max, k]
                    vj = a_row[j_max] - mu
                    a_row[j_max] = vj if vj > 0.0 else 0.0

            if (step & 31) == 31:
                s_acc = 0.0
                for k in range(k_dim):
                    if a_row[k] < 0.0:
                        a_row[k] = 0.0
                    s_acc += a_row[k]
                if s_acc > 0.0:
                    inv_acc = 1.0 / s_acc
                    for k in range(k_dim):
                        a_row[k] *= inv_acc
                for k in range(k_dim):
                    acc = 0.0
                    for ell in range(k_dim):
                        acc += a_row[ell] * ZZT64[ell, k]
                    h_row[k] = acc

        if (not moved) and init_feasible:
            for k in range(k_dim):
                A_out[i, k] = A_init[i, k]
            continue

        # Single float32 simplex cast at row exit
        s64 = 0.0
        for k in range(k_dim):
            if a_row[k] < 0.0:
                a_row[k] = 0.0
            s64 += a_row[k]
        inv64 = 1.0 / s64 if s64 > 0.0 else 0.0
        s32 = 0.0
        for k in range(k_dim):
            c32 = np.float32(a_row[k] * inv64)
            cand_f32[k] = c32
            s32 += np.float64(c32)
        if s32 > 0.0:
            inv32 = 1.0 / s32
            for k in range(k_dim):
                cand_f32[k] = np.float32(np.float64(cand_f32[k]) * inv32)
        else:
            uni32 = np.float32(1.0 / float(k_dim))
            for k in range(k_dim):
                cand_f32[k] = uni32

        # Guarantee float32 rounding never degrades centered float64 objective relative to feasible A_init[i]
        if moved and init_feasible:
            q_old = 0.0
            q_new = 0.0
            for k1 in range(k_dim):
                a0_1 = np.float64(A_init[i, k1])
                an_1 = np.float64(cand_f32[k1])
                qo = 0.0
                qn = 0.0
                for k2 in range(k_dim):
                    z12 = ZZT64[k1, k2]
                    qo += z12 * np.float64(A_init[i, k2])
                    qn += z12 * np.float64(cand_f32[k2])
                q_old += a0_1 * (qo - 2.0 * c_row[k1])
                q_new += an_1 * (qn - 2.0 * c_row[k1])
            if q_new >= q_old:
                for k in range(k_dim):
                    A_out[i, k] = A_init[i, k]
                continue

        for k in range(k_dim):
            A_out[i, k] = cand_f32[k]


@jit(nopython=True, inline="always", nogil=True)  # pragma: no cover
def _compute_fw_bulk_edge_scale(ZZT64: np.ndarray, q_max: float) -> float:
    """Compute smallest non-degenerate pairwise squared archetype distance (robust to distant outlier archetypes)."""
    k_dim = ZZT64.shape[0]
    pos_tol = max(1e-30 * q_max, 1e-300)
    min_edge_sq = 1e300
    found = False
    for k in range(k_dim):
        q_kk = ZZT64[k, k]
        for ell in range(k + 1, k_dim):
            d_sq = q_kk - 2.0 * ZZT64[k, ell] + ZZT64[ell, ell]
            if d_sq > pos_tol and d_sq < min_edge_sq:
                min_edge_sq = d_sq
                found = True
    if found:
        return min_edge_sq
    return q_max


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _compute_A_frank_wolfe_serial_jit(
    XZT64: np.ndarray,
    ZZT64: np.ndarray,
    A: np.ndarray,
    derivative_max_iter: np.int32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    """Serial register-resident Away-Step Frank-Wolfe for A (isolated Numba disk cache index)."""
    n_rows, k_dim = A.shape
    A_out = np.empty_like(A)
    q_max = 0.0
    for k in range(k_dim):
        if ZZT64[k, k] > q_max:
            q_max = ZZT64[k, k]
    degenerate = q_max <= 1e-300
    scale = _compute_fw_bulk_edge_scale(ZZT64, q_max) if not degenerate else 1.0
    rel_gap = max(0.05 * np.float64(rel_tol_conv), 1e-12)
    row_gap_tol = rel_gap * scale
    gap_floor = 1e-15 * q_max
    curv_tol = max(1e-18 * scale, 1e-300)
    eff_iters = 0 if (degenerate or int(derivative_max_iter) <= 0) else int(derivative_max_iter)
    _fw_solve_row_chunk(XZT64, ZZT64, A, eff_iters, row_gap_tol, rel_gap, gap_floor, curv_tol, 0, n_rows, A_out)
    return A_out


@jit(nopython=True, parallel=True, cache=True, nogil=True)  # pragma: no cover
def _compute_A_frank_wolfe_parallel_jit(
    XZT64: np.ndarray,
    ZZT64: np.ndarray,
    A: np.ndarray,
    derivative_max_iter: np.int32,
    rel_tol_conv: np.float32,
) -> np.ndarray:
    """Parallel register-resident Away-Step Frank-Wolfe for A over 512-row chunks (isolated Numba disk cache index)."""
    n_rows, k_dim = A.shape
    A_out = np.empty_like(A)
    q_max = 0.0
    for k in range(k_dim):
        if ZZT64[k, k] > q_max:
            q_max = ZZT64[k, k]
    degenerate = q_max <= 1e-300
    scale = _compute_fw_bulk_edge_scale(ZZT64, q_max) if not degenerate else 1.0
    rel_gap = max(0.05 * np.float64(rel_tol_conv), 1e-12)
    row_gap_tol = rel_gap * scale
    gap_floor = 1e-15 * q_max
    curv_tol = max(1e-18 * scale, 1e-300)
    eff_iters = 0 if (degenerate or int(derivative_max_iter) <= 0) else int(derivative_max_iter)
    chunk = 512
    n_chunks = (n_rows + chunk - 1) // chunk
    for c_idx in prange(n_chunks):
        s = c_idx * chunk
        e = min(s + chunk, n_rows)
        _fw_solve_row_chunk(XZT64, ZZT64, A, eff_iters, row_gap_tol, rel_gap, gap_floor, curv_tol, s, e, A_out)
    return A_out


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

    XZT64, ZZT64, _ = _center_XZ_stats_for_simplex_A(X, Z)
    A_arr = np.ascontiguousarray(A, dtype=np.float32)

    if _can_use_numba_parallel(A_arr.shape[0], min_work=4096):
        return _compute_A_frank_wolfe_parallel_jit(
            XZT64=XZT64,
            ZZT64=ZZT64,
            A=A_arr,
            derivative_max_iter=derivative_max_iter_i32,
            rel_tol_conv=rel_tol_conv_f32,
        )
    return _compute_A_frank_wolfe_serial_jit(
        XZT64=XZT64,
        ZZT64=ZZT64,
        A=A_arr,
        derivative_max_iter=derivative_max_iter_i32,
        rel_tol_conv=rel_tol_conv_f32,
    )


@jit(nopython=True, inline="always", nogil=True)  # pragma: no cover
def _build_unit_linf_MT_f32(M64: np.ndarray) -> np.ndarray:
    """Scale each row k of M64 (K x D) to unit l_inf norm in contiguous (D x K) float32 for scale-safe argmin."""
    k_dim, d_dim = M64.shape
    MT = np.empty((d_dim, k_dim), dtype=np.float32)
    for k in range(k_dim):
        m_max = 0.0
        for d in range(d_dim):
            v = abs(M64[k, d])
            if v > m_max:
                m_max = v
        if m_max > 0.0:
            inv_m = 1.0 / m_max
            for d in range(d_dim):
                MT[d, k] = np.float32(M64[k, d] * inv_m)
        else:
            for d in range(d_dim):
                MT[d, k] = np.float32(0.0)
    return MT


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _tiled_argmin_X_MT_serial(X: np.ndarray, MT: np.ndarray, argmins: np.ndarray) -> None:
    """Find column argmins of X @ MT via L2-resident (4096, D) @ (D, K) tiles with zero K x N allocation."""
    n_samples, d_dim = X.shape
    k_dim = MT.shape[1]
    for k in range(k_dim):
        argmins[k] = 0
    if n_samples == 0:
        return
    # Fork-safe direct loop when an outer GEMM dimension is 1 (avoids macOS Accelerate cblas_sgemv GCD crash after fork)
    if d_dim == 1 or k_dim == 1:
        for k in range(k_dim):
            bv = np.float32(0.0)
            for d in range(d_dim):
                bv += X[0, d] * MT[d, k]
            bi = 0
            for i in range(1, n_samples):
                v = np.float32(0.0)
                for d in range(d_dim):
                    v += X[i, d] * MT[d, k]
                if v < bv:
                    bv = v
                    bi = i
            argmins[k] = bi
        return

    best_vals = np.empty(k_dim, dtype=np.float32)
    first_end = min(4096, n_samples)
    G0 = np.dot(X[0:first_end], MT)
    for k in range(k_dim):
        bv = G0[0, k]
        bi = 0
        for i in range(1, first_end):
            v = G0[i, k]
            if v < bv:
                bv = v
                bi = i
        best_vals[k] = bv
        argmins[k] = bi

    tile = 4096
    for s in range(tile, n_samples, tile):
        e = min(s + tile, n_samples)
        G_tile = np.dot(X[s:e], MT)
        m = e - s
        for i in range(m):
            for k in range(k_dim):
                v = G_tile[i, k]
                if v < best_vals[k]:
                    best_vals[k] = v
                    argmins[k] = s + i


@jit(nopython=True, parallel=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _tiled_argmin_X_MT_parallel(X: np.ndarray, MT: np.ndarray, argmins: np.ndarray) -> None:
    """Parallel column argmins of X @ MT across deterministic 4096-row tiles (isolated Numba disk cache index)."""
    n_samples = X.shape[0]
    k_dim = MT.shape[1]
    for k in range(k_dim):
        argmins[k] = 0
    if n_samples == 0:
        return
    tile = 4096
    n_tiles = (n_samples + tile - 1) // tile
    part_val = np.empty((n_tiles, k_dim), dtype=np.float32)
    part_idx = np.empty((n_tiles, k_dim), dtype=np.int64)
    for t_idx in prange(n_tiles):
        s = t_idx * tile
        e = min(s + tile, n_samples)
        G_tile = np.dot(X[s:e], MT)
        m = e - s
        for k in range(k_dim):
            bv = G_tile[0, k]
            bi = s
            for i in range(1, m):
                v = G_tile[i, k]
                if v < bv:
                    bv = v
                    bi = s + i
            part_val[t_idx, k] = bv
            part_idx[t_idx, k] = bi
    for k in range(k_dim):
        bv = part_val[0, k]
        bi = part_idx[0, k]
        for t_idx in range(1, n_tiles):
            if part_val[t_idx, k] < bv:
                bv = part_val[t_idx, k]
                bi = part_idx[t_idx, k]
        argmins[k] = bi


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
    *,
    b_stats: tuple[np.ndarray, np.ndarray, np.float64] | None = None,
) -> np.ndarray:
    """Updates the B matrix given the dictionary X, weighted data WX, and A."""
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)
    assert (WX.shape[0] == A.shape[0]) and (B.shape[1] == X.shape[0]) and (WX.shape[1] == X.shape[1])
    del line_search_max_iter, rel_tol_ls

    derivative_max_iter_i32 = np.int32(derivative_max_iter)
    rel_tol_conv_f32 = np.float32(rel_tol_conv)
    X_arr = np.ascontiguousarray(X, dtype=np.float32)
    B_arr = np.ascontiguousarray(B, dtype=np.float32)

    if b_stats is not None:
        AT_A64, AT_WX64, norm_WX_sq = b_stats
    elif alpha is None:
        AT_A64, AT_WX64, norm_WX_sq = _compute_B_sufficient_stats_f64(A, WX)
    else:
        AT_A64, AT_WX64, norm_WX_sq = _compute_B_sufficient_stats_f64(A, WX, alpha=alpha)

    use_parallel = _can_use_numba_parallel(B_arr.shape[1], min_work=8192)
    return _compute_B_frank_wolfe_core_jit(
        X=X_arr,
        AT_A64=AT_A64,
        AT_WX64=AT_WX64,
        norm_WX_sq=norm_WX_sq,
        B=B_arr,
        derivative_max_iter=derivative_max_iter_i32,
        rel_tol_conv=rel_tol_conv_f32,
        use_parallel=use_parallel,
    )


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _update_B_fw_row_inplace(B: np.ndarray, row_idx: int, argmin_col: int, mu: np.float64) -> None:
    """Update a single dense row of B toward e_{argmin_col} with step size mu in [0, 1]."""
    n_cols = B.shape[1]
    if mu >= np.float64(1.0):
        for c in range(n_cols):
            B[row_idx, c] = np.float32(0.0)
        B[row_idx, argmin_col] = np.float32(1.0)
        return
    one_minus_mu = np.float64(1.0) - mu
    row_s = np.float64(0.0)
    for c in range(n_cols):
        v = np.float64(B[row_idx, c]) * one_minus_mu
        if c == argmin_col:
            v += mu
        b32 = np.float32(v)
        B[row_idx, c] = b32
        row_s += np.float64(b32)
    if row_s > np.float64(0.0) and abs(row_s - np.float64(1.0)) > np.float64(1e-7):
        inv_s = np.float64(1.0) / row_s
        for c in range(n_cols):
            B[row_idx, c] = np.float32(np.float64(B[row_idx, c]) * inv_s)


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _compute_B_frank_wolfe_core_jit(
    X: np.ndarray,
    AT_A64: np.ndarray,
    AT_WX64: np.ndarray,
    norm_WX_sq: np.float64,
    B: np.ndarray,
    derivative_max_iter: np.int32,
    rel_tol_conv: np.float32,
    use_parallel: bool,
) -> np.ndarray:
    """Frank-Wolfe for B using sparse-support O(K * |supp|) maintenance, tiled L2-resident argmin, and cyclic per-row exact quadratic line search."""
    k_dim, n_cols = B.shape
    d_dim = X.shape[1]

    # Inspect initial B sparsity and simplex feasibility
    max_row_nnz = 0
    all_init_feasible = True
    for k in range(k_dim):
        cnt = 0
        s_row = 0.0
        has_neg = False
        for j in range(n_cols):
            v = B[k, j]
            if v < np.float32(0.0):
                has_neg = True
            elif v > np.float32(0.0):
                cnt += 1
                s_row += np.float64(v)
        if cnt > max_row_nnz:
            max_row_nnz = cnt
        if has_neg or abs(s_row - 1.0) > 1e-6:
            all_init_feasible = False

    n_iters = max(int(derivative_max_iter), 0)
    d_row = np.empty(d_dim, dtype=np.float64)
    M64 = np.empty((k_dim, d_dim), dtype=np.float64)
    argmins = np.empty(k_dim, dtype=np.int64)
    dummy_a = np.empty(1, dtype=np.float32)
    rel_tol_conv64 = np.float64(rel_tol_conv)
    scale_ref = max(norm_WX_sq, np.float64(1e-300))
    rss_floor = max(np.float64(1e-9) * norm_WX_sq, np.float64(1e-300))

    use_sparse = max_row_nnz <= 256
    max_supp = min(n_cols, max(max_row_nnz, 1) + n_iters + 2) if use_sparse else 1
    supp_idx = np.empty((k_dim, max_supp), dtype=np.int64)
    supp_w = np.empty((k_dim, max_supp), dtype=np.float64)
    supp_len = np.zeros(k_dim, dtype=np.int64)
    Z64 = np.zeros((k_dim, d_dim), dtype=np.float64)

    if use_sparse:
        B_curr = np.empty((1, 1), dtype=np.float32)
        Z_init32 = np.zeros((k_dim, d_dim), dtype=np.float32)
        for k in range(k_dim):
            cnt = 0
            s_pos = 0.0
            for j in range(n_cols):
                v = B[k, j]
                if v > np.float32(0.0):
                    w64 = np.float64(v)
                    supp_idx[k, cnt] = j
                    supp_w[k, cnt] = w64
                    cnt += 1
                    s_pos += w64
            if cnt > 0 and s_pos > 0.0:
                if abs(s_pos - 1.0) > 1e-12:
                    inv_s = 1.0 / s_pos
                    for pos in range(cnt):
                        supp_w[k, pos] *= inv_s
                supp_len[k] = cnt
            else:
                supp_idx[k, 0] = 0
                supp_w[k, 0] = 1.0
                supp_len[k] = 1
            for pos in range(supp_len[k]):
                j = supp_idx[k, pos]
                w64 = supp_w[k, pos]
                for d in range(d_dim):
                    Z64[k, d] += w64 * np.float64(X[j, d])
            for d in range(d_dim):
                Z_init32[k, d] = np.float32(Z64[k, d])
    else:
        B_curr = B.copy()
        if not all_init_feasible:
            for k in range(k_dim):
                s_pos = 0.0
                for j in range(n_cols):
                    if B_curr[k, j] < np.float32(0.0):
                        B_curr[k, j] = np.float32(0.0)
                    else:
                        s_pos += np.float64(B_curr[k, j])
                if s_pos > 0.0:
                    inv_s = 1.0 / s_pos
                    for j in range(n_cols):
                        B_curr[k, j] = np.float32(np.float64(B_curr[k, j]) * inv_s)
                else:
                    B_curr[k, 0] = np.float32(1.0)
        Z_init32 = _matmul_BX_f32_jit(B_curr, X, dummy_a, False)
        Z64[:, :] = Z_init32.astype(np.float64)

    q_init = _eval_quad_Z(Z_init32, AT_A64, AT_WX64)
    curr_RSS = max(norm_WX_sq + q_init, np.float64(0.0))
    moved = False

    for _ in range(n_iters):
        for k in range(k_dim):
            for d in range(d_dim):
                acc = -AT_WX64[k, d]
                for j in range(k_dim):
                    acc += AT_A64[k, j] * Z64[j, d]
                M64[k, d] = acc
        MT = _build_unit_linf_MT_f32(M64)
        if use_parallel:
            _tiled_argmin_X_MT_parallel(X, MT, argmins)
        else:
            _tiled_argmin_X_MT_serial(X, MT, argmins)

        # Pre-sweep joint duality gap check
        pre_gap = 0.0
        for k in range(k_dim):
            ik0 = argmins[k]
            for d in range(d_dim):
                pre_gap -= 2.0 * M64[k, d] * (np.float64(X[ik0, d]) - Z64[k, d])
        if pre_gap <= 1e-12 * scale_ref:
            break

        # Cyclic per-row exact 1D quadratic step sizes (decouples bulk archetypes from distant outlier curvature)
        iter_drop = 0.0
        for k in range(k_dim):
            ata_kk = AT_A64[k, k]
            if ata_kk <= 1e-300:
                continue
            ik = argmins[k]
            gap_k = 0.0
            d_norm_sq = 0.0
            for d in range(d_dim):
                mk_d = -AT_WX64[k, d]
                for j in range(k_dim):
                    mk_d += AT_A64[k, j] * Z64[j, d]
                dk_d = np.float64(X[ik, d]) - Z64[k, d]
                d_row[d] = dk_d
                gap_k -= 2.0 * mk_d * dk_d
                d_norm_sq += dk_d * dk_d
            if gap_k <= 0.0:
                continue
            curv_k = ata_kk * d_norm_sq
            if curv_k > 1e-30 * scale_ref:
                mu_k = np.float64(gap_k / (2.0 * curv_k))
                if mu_k > np.float64(1.0):
                    mu_k = np.float64(1.0)
            else:
                mu_k = np.float64(1.0)
            drop_k = float(mu_k) * gap_k - (float(mu_k) * float(mu_k)) * curv_k
            if drop_k <= 0.0:
                continue
            moved = True
            iter_drop += drop_k

            if use_sparse:
                if mu_k >= np.float64(1.0):
                    supp_idx[k, 0] = ik
                    supp_w[k, 0] = 1.0
                    supp_len[k] = 1
                else:
                    om = 1.0 - float(mu_k)
                    ln = supp_len[k]
                    found = False
                    for pos in range(ln):
                        supp_w[k, pos] *= om
                        if supp_idx[k, pos] == ik:
                            supp_w[k, pos] += float(mu_k)
                            found = True
                    if not found:
                        supp_idx[k, ln] = ik
                        supp_w[k, ln] = float(mu_k)
                        supp_len[k] = ln + 1
            else:
                _update_B_fw_row_inplace(B_curr, k, ik, mu_k)

            for d in range(d_dim):
                Z64[k, d] += float(mu_k) * d_row[d]

        if iter_drop <= 0.0:
            break
        denom = curr_RSS if curr_RSS > rss_floor else rss_floor
        curr_RSS = max(curr_RSS - iter_drop, np.float64(0.0))
        if (iter_drop / denom) < rel_tol_conv64:
            break

    if not use_sparse:
        if moved and all_init_feasible:
            Z_dense_out = _matmul_BX_f32_jit(B_curr, X, dummy_a, False)
            if _eval_quad_Z(Z_dense_out, AT_A64, AT_WX64) >= q_init:
                return B.copy()
        return B_curr

    if (not moved) and all_init_feasible:
        return B.copy()

    B_out = np.zeros((k_dim, n_cols), dtype=np.float32)
    Z_out32 = np.zeros((k_dim, d_dim), dtype=np.float32)
    for k in range(k_dim):
        ln = supp_len[k]
        s32 = 0.0
        for pos in range(ln):
            w32 = np.float32(supp_w[k, pos])
            B_out[k, supp_idx[k, pos]] = w32
            s32 += np.float64(w32)
        if s32 > 0.0:
            if abs(s32 - 1.0) > 1e-7:
                inv_s32 = 1.0 / s32
                for pos in range(ln):
                    j = supp_idx[k, pos]
                    B_out[k, j] = np.float32(np.float64(B_out[k, j]) * inv_s32)
        else:
            B_out[k, supp_idx[k, 0]] = np.float32(1.0)
        for pos in range(ln):
            j = supp_idx[k, pos]
            w_final = B_out[k, j]
            if w_final > np.float32(0.0):
                for d in range(d_dim):
                    Z_out32[k, d] += w_final * X[j, d]

    if moved and all_init_feasible and _eval_quad_Z(Z_out32, AT_A64, AT_WX64) >= q_init:
        return B.copy()
    return B_out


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
    *,
    b_stats: tuple[np.ndarray, np.ndarray, np.float64] | None = None,
) -> np.ndarray:
    """Updates the relaxation vector alpha given X, WX, B, and A."""
    assert (rel_tol_ls >= 0) and (rel_tol_conv >= 0)
    assert (WX.shape[0] == A.shape[0]) and (B.shape[1] == X.shape[0]) and (WX.shape[1] == X.shape[1])

    delta_f32 = np.float32(delta)
    derivative_max_iter_i32 = np.int32(derivative_max_iter)
    line_search_max_iter_i32 = np.int32(line_search_max_iter)
    rel_tol_ls_f32 = np.float32(rel_tol_ls)
    rel_tol_conv_f32 = np.float32(rel_tol_conv)

    AT_A64, AT_WX64, norm_WX_sq = _compute_B_sufficient_stats_f64(A, WX) if b_stats is None else b_stats
    B_X = _matmul_BX_f32(B, X)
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


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _solve_spd_two_rhs(
    M: np.ndarray, size: int, b1: np.ndarray, b2: np.ndarray, x1: np.ndarray, x2: np.ndarray
) -> bool:
    """In-place Cholesky solve of unit-scaled (size x size) SPD matrix M for two RHS vectors b1, b2."""
    for i in range(size):
        for j in range(i + 1):
            s = M[i, j]
            for k in range(j):
                s -= M[i, k] * M[j, k]
            if i == j:
                if s <= 1e-14:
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


@jit(nopython=True, inline="always", nogil=True)  # pragma: no cover
def _active_set_A_degenerate_row(
    A_init: np.ndarray, use_warm_start: bool, n: int, k_dim: int, A_out: np.ndarray
) -> None:
    if use_warm_start:
        s_pos = 0.0
        for j in range(k_dim):
            vj = np.float64(A_init[n, j])
            if vj > 0.0:
                s_pos += vj
        if s_pos > 0.0:
            inv_s = 1.0 / s_pos
            s32 = 0.0
            for j in range(k_dim):
                vj = np.float64(A_init[n, j])
                c32 = np.float32(vj * inv_s) if vj > 0.0 else np.float32(0.0)
                A_out[n, j] = c32
                s32 += np.float64(c32)
            inv32 = 1.0 / s32
            for j in range(k_dim):
                A_out[n, j] = np.float32(np.float64(A_out[n, j]) * inv32)
        else:
            A_out[n, 0] = np.float32(1.0)
    else:
        A_out[n, 0] = np.float32(1.0)


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _active_set_A_solve_chunk(
    XZT64: np.ndarray,
    Q_norm: np.ndarray,
    inv_q_scale: float,
    A_init: np.ndarray,
    use_warm_start: bool,
    max_steps: int,
    start_n: int,
    end_n: int,
    A_out: np.ndarray,
) -> None:
    k_dim = XZT64.shape[1]
    active = np.empty(k_dim, dtype=np.int64)
    in_active = np.zeros(k_dim, dtype=np.uint8)
    alpha = np.zeros(k_dim, dtype=np.float64)
    M = np.empty((k_dim, k_dim), dtype=np.float64)
    b_sub = np.empty(k_dim, dtype=np.float64)
    c_row = np.empty(k_dim, dtype=np.float64)
    ones_sub = np.ones(k_dim, dtype=np.float64)
    w_vec = np.empty(k_dim, dtype=np.float64)
    v_vec = np.empty(k_dim, dtype=np.float64)
    u_star = np.empty(k_dim, dtype=np.float64)
    grad = np.empty(k_dim, dtype=np.float64)
    q_norm_max = 0.0
    for j in range(k_dim):
        if Q_norm[j, j] > q_norm_max:
            q_norm_max = Q_norm[j, j]
    bulk_q_edge = _compute_fw_bulk_edge_scale(Q_norm, max(q_norm_max, 1.0))
    warm_tol_scale = min(1.0, max(bulk_q_edge, 1e-30))

    for n in range(start_n, end_n):
        c_max_abs = 1.0
        for j in range(k_dim):
            in_active[j] = 0
            alpha[j] = 0.0
            cj = XZT64[n, j] * inv_q_scale
            c_row[j] = cj
            if abs(cj) > c_max_abs:
                c_max_abs = abs(cj)
        kkt_tol = 1e-12 * max(c_max_abs, 1.0) * warm_tol_scale

        a_size = 0
        warm_valid = False
        if use_warm_start:
            s_pos = 0.0
            has_neg = False
            for j in range(k_dim):
                val = np.float64(A_init[n, j])
                if val < 0.0:
                    has_neg = True
                if val > 1e-8:
                    alpha[j] = val
                    active[a_size] = j
                    in_active[j] = 1
                    a_size += 1
                    s_pos += val
            if a_size > 0 and s_pos > 0.0:
                warm_valid = (not has_neg) and (abs(s_pos - 1.0) <= 1e-6)
                inv_s = 1.0 / s_pos
                for idx in range(a_size):
                    alpha[active[idx]] *= inv_s
            else:
                a_size = 0

            # Warm-start simplex duality-gap short-circuit in O(K * a_size) before any Cholesky solve
            if warm_valid and a_size > 0:
                for j in range(k_dim):
                    gj = -c_row[j]
                    for r in range(a_size):
                        ir = active[r]
                        gj += Q_norm[j, ir] * alpha[ir]
                    grad[j] = gj
                dot_ag0 = 0.0
                dot_ac0 = 0.0
                for r in range(a_size):
                    ir = active[r]
                    dot_ag0 += alpha[ir] * grad[ir]
                    dot_ac0 += alpha[ir] * c_row[ir]
                g_min0 = grad[0]
                f_vertex = 0.5 * Q_norm[0, 0] - c_row[0]
                for j in range(1, k_dim):
                    if grad[j] < g_min0:
                        g_min0 = grad[j]
                    fv = 0.5 * Q_norm[j, j] - c_row[j]
                    if fv < f_vertex:
                        f_vertex = fv
                gap0 = dot_ag0 - g_min0
                tol0 = 5e-6 * min(warm_tol_scale, f_vertex - 0.5 * (dot_ag0 - dot_ac0))
                if gap0 <= max(tol0, 1e-15 * q_norm_max):
                    for j in range(k_dim):
                        A_out[n, j] = A_init[n, j]
                    continue

        if a_size == 0:
            best_j = 0
            best_obj = 0.5 * Q_norm[0, 0] - c_row[0]
            for j in range(1, k_dim):
                obj = 0.5 * Q_norm[j, j] - c_row[j]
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
                q_zero = abs(1.0 - alpha[active[0]]) <= 1e-11
            elif a_size == 2:
                # Exact closed-form 1D edge optimum (skips Cholesky on all 2-vertex faces)
                i0 = active[0]
                i1 = active[1]
                q00 = Q_norm[i0, i0]
                q01 = Q_norm[i0, i1]
                q11 = Q_norm[i1, i1]
                denom2 = q00 - 2.0 * q01 + q11
                if denom2 > 1e-13 * warm_tol_scale:
                    u0 = (c_row[i0] - c_row[i1] + q11 - q01) / denom2
                    u_star[0] = u0
                    u_star[1] = 1.0 - u0
                    q_zero = max(abs(u0 - alpha[i0]), abs((1.0 - u0) - alpha[i1])) <= 1e-10
                else:
                    drop_pos2 = 0 if alpha[i0] <= alpha[i1] else 1
                    drop_idx2 = active[drop_pos2]
                    keep_idx2 = active[1 - drop_pos2]
                    alpha[drop_idx2] = 0.0
                    in_active[drop_idx2] = 0
                    active[0] = keep_idx2
                    alpha[keep_idx2] = 1.0
                    a_size = 1
                    continue
            else:
                # Nullspace shift +1*1^T makes M = Q_norm[A,A] + 1*1^T SPD on every affinely independent face with 0 bias
                solved = False
                for attempt in range(4):
                    reg = 0.0 if attempt == 0 else (1e-13 * (100.0 ** (attempt - 1)))
                    for r in range(a_size):
                        ir = active[r]
                        b_sub[r] = c_row[ir]
                        for c in range(r + 1):
                            ic = active[c]
                            M[r, c] = Q_norm[ir, ic] + 1.0 + (reg if r == c else 0.0)
                    if _solve_spd_two_rhs(M, a_size, b_sub, ones_sub, w_vec, v_vec):
                        solved = True
                        break

                if not solved:
                    # Affinely dependent active face even after ridge escalation: drop smallest active weight
                    min_pos = 0
                    min_val = alpha[active[0]]
                    for r in range(1, a_size):
                        vr = alpha[active[r]]
                        if vr < min_val:
                            min_val = vr
                            min_pos = r
                    drop_idx = active[min_pos]
                    alpha[drop_idx] = 0.0
                    in_active[drop_idx] = 0
                    for r in range(min_pos, a_size - 1):
                        active[r] = active[r + 1]
                    a_size -= 1
                    s_rem = 0.0
                    for r in range(a_size):
                        s_rem += alpha[active[r]]
                    if s_rem > 0.0:
                        inv_rem = 1.0 / s_rem
                        for r in range(a_size):
                            alpha[active[r]] *= inv_rem
                    else:
                        alpha[active[0]] = 1.0
                    continue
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
                    q_zero = max_q <= 1e-10

            if q_zero:
                mu_eq = 0.0
                for j in range(k_dim):
                    gj = -c_row[j]
                    for r in range(a_size):
                        ir = active[r]
                        gj += Q_norm[j, ir] * alpha[ir]
                    grad[j] = gj
                for r in range(a_size):
                    mu_eq += grad[active[r]]
                mu_eq /= np.float64(a_size)

                best_inactive = -1
                min_g = mu_eq - kkt_tol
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
            s32 = 0.0
            for r in range(a_size):
                ir = active[r]
                c32 = np.float32(alpha[ir] * inv_sum)
                A_out[n, ir] = c32
                s32 += np.float64(c32)
            if s32 > 0.0 and abs(s32 - 1.0) > 1e-7:
                inv32 = 1.0 / s32
                for r in range(a_size):
                    ir = active[r]
                    A_out[n, ir] = np.float32(np.float64(A_out[n, ir]) * inv32)
        else:
            A_out[n, active[0]] = np.float32(1.0)

        if use_warm_start:
            # Guarantee float32 cast never degrades centered float64 objective relative to feasible warm-start A_init[n]
            init_sum = 0.0
            init_min = 0.0
            for j in range(k_dim):
                vj = np.float64(A_init[n, j])
                init_sum += vj
                if vj < init_min:
                    init_min = vj
            if init_min >= 0.0 and abs(init_sum - 1.0) <= 1e-6:
                obj_old = 0.0
                obj_new = 0.0
                for j1 in range(k_dim):
                    a_old1 = np.float64(A_init[n, j1])
                    a_new1 = np.float64(A_out[n, j1])
                    c1 = c_row[j1]
                    q_old = 0.0
                    q_new = 0.0
                    for j2 in range(k_dim):
                        q12 = Q_norm[j1, j2]
                        q_old += q12 * np.float64(A_init[n, j2])
                        q_new += q12 * np.float64(A_out[n, j2])
                    obj_old += a_old1 * (0.5 * q_old - c1)
                    obj_new += a_new1 * (0.5 * q_new - c1)
                if obj_new >= obj_old:
                    for j in range(k_dim):
                        A_out[n, j] = A_init[n, j]


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _compute_A_active_set_serial_jit(
    XZT64: np.ndarray, Q64: np.ndarray, A_init: np.ndarray, use_warm_start: bool, max_steps: int
) -> np.ndarray:
    """Serial active-set A solver (isolated Numba disk cache entry from parallel variant)."""
    n_samples, k_dim = XZT64.shape
    A_out = np.zeros((n_samples, k_dim), dtype=np.float32)
    q_trace = 0.0
    for j in range(k_dim):
        q_trace += Q64[j, j]
    q_scale = q_trace / np.float64(k_dim)
    if q_scale <= 1e-300:
        for n in range(n_samples):
            _active_set_A_degenerate_row(A_init, use_warm_start, n, k_dim, A_out)
        return A_out
    inv_q_scale = 1.0 / q_scale
    Q_norm = Q64 * inv_q_scale
    chunk_size = 256
    n_chunks = (n_samples + chunk_size - 1) // chunk_size
    for chunk_idx in range(n_chunks):
        start_n = chunk_idx * chunk_size
        end_n = min(start_n + chunk_size, n_samples)
        _active_set_A_solve_chunk(XZT64, Q_norm, inv_q_scale, A_init, use_warm_start, max_steps, start_n, end_n, A_out)
    return A_out


@jit(nopython=True, parallel=True, cache=True, nogil=True)  # pragma: no cover
def _compute_A_active_set_jit(
    XZT64: np.ndarray, Q64: np.ndarray, A_init: np.ndarray, use_warm_start: bool, max_steps: int
) -> np.ndarray:
    """Parallel active-set A solver over 256-row chunks (isolated Numba disk cache entry)."""
    n_samples, k_dim = XZT64.shape
    A_out = np.zeros((n_samples, k_dim), dtype=np.float32)
    q_trace = 0.0
    for j in range(k_dim):
        q_trace += Q64[j, j]
    q_scale = q_trace / np.float64(k_dim)
    if q_scale <= 1e-300:
        for n in prange(n_samples):
            _active_set_A_degenerate_row(A_init, use_warm_start, n, k_dim, A_out)
        return A_out
    inv_q_scale = 1.0 / q_scale
    Q_norm = Q64 * inv_q_scale
    chunk_size = 256
    n_chunks = (n_samples + chunk_size - 1) // chunk_size
    for chunk_idx in prange(n_chunks):
        start_n = chunk_idx * chunk_size
        end_n = min(start_n + chunk_size, n_samples)
        _active_set_A_solve_chunk(XZT64, Q_norm, inv_q_scale, A_init, use_warm_start, max_steps, start_n, end_n, A_out)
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
    XZT64, Q64, _ = _center_XZ_stats_for_simplex_A(X, Z)
    k_dim = Q64.shape[0]
    max_steps = max(int(derivative_max_iter), 4 * k_dim + 8)
    kernel = (
        _compute_A_active_set_jit
        if _can_use_numba_parallel(XZT64.shape[0], min_work=2048)
        else _compute_A_active_set_serial_jit
    )
    if A is None:
        A_dummy = np.empty((1, k_dim), dtype=np.float32)
        return kernel(XZT64=XZT64, Q64=Q64, A_init=A_dummy, use_warm_start=False, max_steps=max_steps)
    A_c = np.ascontiguousarray(A, dtype=np.float32)
    return kernel(XZT64=XZT64, Q64=Q64, A_init=A_c, use_warm_start=True, max_steps=max_steps)


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _prepare_active_set_B_dict_jit(X_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Precompute float64 dictionary mean, centered squared row norms, scale, and max raw squared norm without allocating N x D float64 Xc64."""
    n_samples, d_dim = X_raw.shape
    x_mean64 = np.zeros(d_dim, dtype=np.float64)
    for i in range(n_samples):
        for d in range(d_dim):
            x_mean64[d] += np.float64(X_raw[i, d])
    inv_n = 1.0 / np.float64(max(n_samples, 1))
    for d in range(d_dim):
        x_mean64[d] *= inv_n

    Xc_norms_sq = np.empty(n_samples, dtype=np.float64)
    total_norm_sq = 0.0
    max_raw_norm_sq = 0.0
    for i in range(n_samples):
        acc_c = 0.0
        acc_raw = 0.0
        for d in range(d_dim):
            xr = np.float64(X_raw[i, d])
            vc = xr - x_mean64[d]
            acc_c += vc * vc
            acc_raw += xr * xr
        Xc_norms_sq[i] = acc_c
        total_norm_sq += acc_c
        if acc_raw > max_raw_norm_sq:
            max_raw_norm_sq = acc_raw
    x_scale = total_norm_sq * inv_n
    return x_mean64, Xc_norms_sq, x_scale, max_raw_norm_sq


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _select_top_neg_candidates_f32(
    X_raw: np.ndarray,
    diff32: np.ndarray,
    raw_thresh32: np.float32,
    in_work: np.ndarray,
    top_m: int,
    out_idx: np.ndarray,
) -> int:
    """Select up to top_m outside-working-set indices with smallest X_raw[i] @ diff32 < raw_thresh32 in one fork-safe SIMD pass."""
    n_samples, d_dim = X_raw.shape
    vals = np.empty(top_m, dtype=np.float32)
    count = 0
    worst_pos = 0
    worst_val = np.float32(-1e38)
    thresh = raw_thresh32
    for i in range(n_samples):
        v = np.float32(0.0)
        for d in range(d_dim):
            v += X_raw[i, d] * diff32[d]
        if v < thresh and in_work[i] == 0:
            if count < top_m:
                out_idx[count] = i
                vals[count] = v
                if v > worst_val:
                    worst_val = v
                    worst_pos = count
                count += 1
                if count == top_m:
                    thresh = worst_val
            elif v < worst_val:
                out_idx[worst_pos] = i
                vals[worst_pos] = v
                wv = vals[0]
                wp = 0
                for r in range(1, top_m):
                    if vals[r] > wv:
                        wv = vals[r]
                        wp = r
                worst_val = wv
                worst_pos = wp
                thresh = worst_val
    return count


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _select_top_neg_candidates_f64(
    X_raw: np.ndarray,
    x_mean64: np.ndarray,
    diff_z_norm: np.ndarray,
    thresh64: float,
    in_work: np.ndarray,
    top_m: int,
    out_idx: np.ndarray,
) -> int:
    """Exact on-the-fly float64 centered pricing fallback for extreme uncentered coordinate offsets or extreme outlier rows."""
    n_samples, d_dim = X_raw.shape
    vals = np.empty(top_m, dtype=np.float64)
    count = 0
    worst_pos = 0
    worst_val = -1e300
    thresh = thresh64
    for i in range(n_samples):
        v = 0.0
        for d in range(d_dim):
            v += (np.float64(X_raw[i, d]) - x_mean64[d]) * diff_z_norm[d]
        if v < thresh and in_work[i] == 0:
            if count < top_m:
                out_idx[count] = i
                vals[count] = v
                if v > worst_val:
                    worst_val = v
                    worst_pos = count
                count += 1
                if count == top_m:
                    thresh = worst_val
            elif v < worst_val:
                out_idx[worst_pos] = i
                vals[worst_pos] = v
                wv = vals[0]
                wp = 0
                for r in range(1, top_m):
                    if vals[r] > wv:
                        wv = vals[r]
                        wp = r
                worst_val = wv
                worst_pos = wp
                thresh = worst_val
    return count


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _project_point_onto_conv_X_active_set(
    X_raw: np.ndarray,
    x_mean64: np.ndarray,
    Xc_norms_sq: np.ndarray,
    x_scale: float,
    max_raw_norm_sq: float,
    use_f32_pricing: bool,
    target_c64: np.ndarray,
    act_idx_in: np.ndarray,
    act_w_in: np.ndarray,
    act_len_in: int,
    max_support: int,
    in_work_scratch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Two-level exact convex-hull projection onto conv(X_raw - x_mean64) without storing an N x D float64 dictionary."""
    n_samples, d_dim = X_raw.shape
    inv_x_scale = 1.0 / x_scale
    max_raw_norm = np.sqrt(max_raw_norm_sq)
    t_norm_sq = 0.0
    for d in range(d_dim):
        t_norm_sq += target_c64[d] * target_c64[d]
    kkt_scale = max(1.0, np.sqrt(t_norm_sq * inv_x_scale))
    kkt_tol = 1e-9 * kkt_scale

    # Initial compact working set (fits in L1/L2 cache); dynamically expanded on demand if many clustered cells violate KKT
    max_work = min(n_samples, max_support + 384)
    work_global = np.empty(max_work, dtype=np.int64)
    Xc_work = np.empty((max_work, d_dim), dtype=np.float64)
    Xt_work = np.empty(max_work, dtype=np.float64)
    w_size = 0

    active = np.empty(max_support, dtype=np.int64)
    in_active_local = np.zeros(max_work, dtype=np.uint8)
    alpha_sub = np.zeros(max_support, dtype=np.float64)
    a_size = 0

    for r in range(act_len_in):
        if act_w_in[r] > 1e-8 and a_size < max_support - 1:
            gi = act_idx_in[r]
            if in_work_scratch[gi] == 0:
                in_work_scratch[gi] = 1
                work_global[w_size] = gi
                dot_xt = 0.0
                for d in range(d_dim):
                    xcd = np.float64(X_raw[gi, d]) - x_mean64[d]
                    Xc_work[w_size, d] = xcd
                    dot_xt += xcd * target_c64[d]
                Xt_work[w_size] = dot_xt * inv_x_scale
                active[a_size] = w_size
                alpha_sub[a_size] = act_w_in[r]
                in_active_local[w_size] = 1
                w_size += 1
                a_size += 1

    if a_size > 0:
        s_w = 0.0
        for r in range(a_size):
            s_w += alpha_sub[r]
        if s_w > 0.0:
            inv_sw = 1.0 / s_w
            for r in range(a_size):
                alpha_sub[r] *= inv_sw
        else:
            a_size = 0

    if a_size == 0:
        best_gi = 0
        if use_f32_pricing:
            t32 = np.empty(d_dim, dtype=np.float32)
            shift_t = 0.0
            for d in range(d_dim):
                tn = target_c64[d] * inv_x_scale
                t32[d] = np.float32(tn)
                shift_t += x_mean64[d] * tn
            best_obj = 1e300
            for i in range(n_samples):
                dot32 = np.float32(0.0)
                for d in range(d_dim):
                    dot32 += X_raw[i, d] * t32[d]
                obj = 0.5 * Xc_norms_sq[i] * inv_x_scale - (np.float64(dot32) - shift_t)
                if obj < best_obj:
                    best_obj = obj
                    best_gi = i
        else:
            best_obj = 1e300
            for i in range(n_samples):
                dot_c = 0.0
                for d in range(d_dim):
                    dot_c += (np.float64(X_raw[i, d]) - x_mean64[d]) * target_c64[d]
                obj = (0.5 * Xc_norms_sq[i] - dot_c) * inv_x_scale
                if obj < best_obj:
                    best_obj = obj
                    best_gi = i

        in_work_scratch[best_gi] = 1
        work_global[0] = best_gi
        dot_xt = 0.0
        for d in range(d_dim):
            xcd = np.float64(X_raw[best_gi, d]) - x_mean64[d]
            Xc_work[0, d] = xcd
            dot_xt += xcd * target_c64[d]
        Xt_work[0] = dot_xt * inv_x_scale
        active[0] = 0
        alpha_sub[0] = 1.0
        in_active_local[0] = 1
        w_size = 1
        a_size = 1

    Q_sub = np.empty((max_support, max_support), dtype=np.float64)
    M = np.empty((max_support, max_support), dtype=np.float64)
    b_sub = np.empty(max_support, dtype=np.float64)
    ones_sub = np.ones(max_support, dtype=np.float64)
    w_vec = np.empty(max_support, dtype=np.float64)
    v_vec = np.empty(max_support, dtype=np.float64)
    u_star = np.empty(max_support, dtype=np.float64)
    diff_z_norm = np.empty(d_dim, dtype=np.float64)
    diff32 = np.empty(d_dim, dtype=np.float32)
    cand_buf = np.empty(48, dtype=np.int64)

    for r in range(a_size):
        lr = active[r]
        for c in range(r + 1):
            lc = active[c]
            dot_xx = 0.0
            for d in range(d_dim):
                dot_xx += Xc_work[lr, d] * Xc_work[lc, d]
            q_rc = dot_xx * inv_x_scale
            Q_sub[r, c] = q_rc
            Q_sub[c, r] = q_rc

    max_pricing_rounds = max(128, (n_samples // 48) + 16)
    for _pricing_round in range(max_pricing_rounds):
        max_steps = 3 * max_support + 10
        for _ in range(max_steps):
            q_zero = False
            if a_size == 1:
                u_star[0] = 1.0
                q_zero = abs(1.0 - alpha_sub[0]) <= 1e-11
            else:
                solved = False
                for attempt in range(4):
                    reg = 0.0 if attempt == 0 else (1e-12 * (100.0 ** (attempt - 1)))
                    for r in range(a_size):
                        b_sub[r] = Xt_work[active[r]]
                        for c in range(r + 1):
                            M[r, c] = Q_sub[r, c] + 1.0 + (reg if r == c else 0.0)
                    if _solve_spd_two_rhs(M, a_size, b_sub, ones_sub, w_vec, v_vec):
                        solved = True
                        break
                if not solved:
                    min_pos = 0
                    min_val = alpha_sub[0]
                    for r in range(1, a_size):
                        if alpha_sub[r] < min_val:
                            min_val = alpha_sub[r]
                            min_pos = r
                    in_active_local[active[min_pos]] = 0
                    for r in range(min_pos, a_size - 1):
                        active[r] = active[r + 1]
                        alpha_sub[r] = alpha_sub[r + 1]
                    for r in range(min_pos, a_size - 1):
                        for c in range(a_size):
                            Q_sub[r, c] = Q_sub[r + 1, c]
                    for c in range(min_pos, a_size - 1):
                        for r in range(a_size - 1):
                            Q_sub[r, c] = Q_sub[r, c + 1]
                    a_size -= 1
                    s_rem = 0.0
                    for r in range(a_size):
                        s_rem += alpha_sub[r]
                    if s_rem > 0.0:
                        inv_rem = 1.0 / s_rem
                        for r in range(a_size):
                            alpha_sub[r] *= inv_rem
                    else:
                        alpha_sub[0] = 1.0
                    continue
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
                    q_zero = max_q <= 1e-9

            if q_zero:
                for d in range(d_dim):
                    acc = 0.0
                    for r in range(a_size):
                        acc += alpha_sub[r] * Xc_work[active[r], d]
                    diff_z_norm[d] = (acc - target_c64[d]) * inv_x_scale

                mu_eq = 0.0
                for r in range(a_size):
                    lr = active[r]
                    g_lr = 0.0
                    for d in range(d_dim):
                        g_lr += Xc_work[lr, d] * diff_z_norm[d]
                    mu_eq += g_lr
                mu_eq /= float(a_size)

                if a_size >= max_support:
                    break

                best_local = -1
                min_g = float(mu_eq - kkt_tol)
                for li in range(w_size):
                    if in_active_local[li] == 0:
                        gli = 0.0
                        for d in range(d_dim):
                            gli += Xc_work[li, d] * diff_z_norm[d]
                        if gli < min_g:
                            min_g = gli
                            best_local = li
                if best_local == -1:
                    break

                new_pos = a_size
                active[new_pos] = best_local
                alpha_sub[new_pos] = 0.0
                in_active_local[best_local] = 1
                a_size += 1
                for c in range(a_size):
                    lc = active[c]
                    dot_xx = 0.0
                    for d in range(d_dim):
                        dot_xx += Xc_work[best_local, d] * Xc_work[lc, d]
                    q_nc = dot_xx * inv_x_scale
                    Q_sub[new_pos, c] = q_nc
                    Q_sub[c, new_pos] = q_nc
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
                    in_active_local[active[drop_pos]] = 0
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

        if a_size >= max_support or w_size >= n_samples:
            break

        if w_size + 48 > max_work and max_work < n_samples:
            new_max_work = min(n_samples, max(max_work * 2, w_size + 384))
            new_wg = np.empty(new_max_work, dtype=np.int64)
            new_Xc = np.empty((new_max_work, d_dim), dtype=np.float64)
            new_Xt = np.empty(new_max_work, dtype=np.float64)
            new_ia = np.zeros(new_max_work, dtype=np.uint8)
            for li in range(w_size):
                new_wg[li] = work_global[li]
                new_Xt[li] = Xt_work[li]
                new_ia[li] = in_active_local[li]
                for d in range(d_dim):
                    new_Xc[li, d] = Xc_work[li, d]
            work_global = new_wg
            Xc_work = new_Xc
            Xt_work = new_Xt
            in_active_local = new_ia
            max_work = new_max_work

        # Full-dictionary global KKT pricing pass over all N cells
        diff_sq = 0.0
        shift64 = 0.0
        for d in range(d_dim):
            acc = 0.0
            for r in range(a_size):
                acc += alpha_sub[r] * Xc_work[active[r], d]
            dz = (acc - target_c64[d]) * inv_x_scale
            diff_z_norm[d] = dz
            diff_sq += dz * dz
            shift64 -= x_mean64[d] * dz

        mu_eq = 0.0
        for r in range(a_size):
            lr = active[r]
            g_lr = 0.0
            for d in range(d_dim):
                g_lr += Xc_work[lr, d] * diff_z_norm[d]
            mu_eq += g_lr
        mu_eq /= np.float64(a_size)

        room = min(48, max_work - w_size)
        if use_f32_pricing:
            for d in range(d_dim):
                diff32[d] = np.float32(diff_z_norm[d])
            diff_l2 = np.sqrt(diff_sq)
            f32_margin = 16.0 * np.float64(d_dim) * 1.2e-7 * max_raw_norm * diff_l2 + 1e-6
            raw_thresh32 = np.float32((mu_eq - kkt_tol + f32_margin) - shift64)
            n_added = _select_top_neg_candidates_f32(X_raw, diff32, raw_thresh32, in_work_scratch, room, cand_buf)
        else:
            n_added = _select_top_neg_candidates_f64(
                X_raw, x_mean64, diff_z_norm, mu_eq - kkt_tol, in_work_scratch, room, cand_buf
            )

        if n_added == 0:
            break

        any_true_violator = False
        for c_i in range(n_added):
            gi = cand_buf[c_i]
            in_work_scratch[gi] = 1
            work_global[w_size] = gi
            dot_xt = 0.0
            g_exact = 0.0
            for d in range(d_dim):
                xcd = np.float64(X_raw[gi, d]) - x_mean64[d]
                Xc_work[w_size, d] = xcd
                dot_xt += xcd * target_c64[d]
                g_exact += xcd * diff_z_norm[d]
            Xt_work[w_size] = dot_xt * inv_x_scale
            if g_exact < mu_eq - kkt_tol:
                any_true_violator = True
            w_size += 1
        if not any_true_violator:
            break

    # Clean in_work_scratch in O(w_size) without O(N) memset
    for li in range(w_size):
        in_work_scratch[work_global[li]] = 0

    out_idx = np.empty(a_size, dtype=np.int64)
    out_w = np.empty(a_size, dtype=np.float64)
    z_c_out = np.zeros(d_dim, dtype=np.float64)
    z_raw_out = np.zeros(d_dim, dtype=np.float64)
    s_tot = 0.0
    for r in range(a_size):
        s_tot += alpha_sub[r]
    if s_tot > 0.0:
        inv_s = 1.0 / s_tot
        s32 = 0.0
        for r in range(a_size):
            out_idx[r] = work_global[active[r]]
            w32 = np.float32(alpha_sub[r] * inv_s)
            out_w[r] = np.float64(w32)
            s32 += np.float64(w32)
        inv32 = 1.0 / s32 if s32 > 0.0 else 1.0
        for r in range(a_size):
            gi = out_idx[r]
            w64 = np.float64(np.float32(out_w[r] * inv32))
            out_w[r] = w64
            lr = active[r]
            for d in range(d_dim):
                z_c_out[d] += w64 * Xc_work[lr, d]
                z_raw_out[d] += w64 * np.float64(X_raw[gi, d])
    else:
        gi0 = work_global[active[0]]
        out_idx[0] = gi0
        out_w[0] = 1.0
        for d in range(d_dim):
            z_c_out[d] = Xc_work[active[0], d]
            z_raw_out[d] = np.float64(X_raw[gi0, d])
    return out_idx, out_w, a_size, z_c_out, z_raw_out


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _compute_B_active_set_jit(
    X_raw: np.ndarray,
    x_mean64: np.ndarray,
    Xc_norms_sq: np.ndarray,
    x_scale: float,
    max_raw_norm_sq: float,
    AT_A64: np.ndarray,
    AT_WX64: np.ndarray,
    B: np.ndarray,
    alpha_vec: np.ndarray,
    n_sweeps: int,
) -> np.ndarray:
    """Cyclic Gauss-Seidel convex-hull projection update for B with zero N x D float64 dictionary allocation."""
    n_samples, d_dim = X_raw.shape
    k_dim = B.shape[0]
    B_out = B.copy()

    if x_scale <= 1e-300 or n_samples == 0:
        for k in range(k_dim):
            s_deg = 0.0
            for i in range(n_samples):
                v = np.float64(B_out[k, i])
                if v > 0.0:
                    s_deg += v
                else:
                    B_out[k, i] = np.float32(0.0)
            if s_deg > 0.0:
                inv_deg = 1.0 / s_deg
                for i in range(n_samples):
                    if B_out[k, i] > np.float32(0.0):
                        B_out[k, i] = np.float32(np.float64(B_out[k, i]) * inv_deg)
            elif n_samples > 0:
                B_out[k, 0] = np.float32(1.0)
        return B_out

    max_diag_ata = 0.0
    for k in range(k_dim):
        if AT_A64[k, k] > max_diag_ata:
            max_diag_ata = AT_A64[k, k]
    diag_tol = max(1e-12 * max_diag_ata, 1e-300)
    max_support = min(n_samples, max(3 * d_dim + 8, 32))
    use_f32_pricing = (1e-20 <= x_scale <= 1e20) and (max_raw_norm_sq <= 4096.0 * x_scale)
    max_raw_norm = np.sqrt(max_raw_norm_sq)

    act_idx = np.zeros((k_dim, max_support), dtype=np.int64)
    act_w = np.zeros((k_dim, max_support), dtype=np.float64)
    act_len = np.zeros(k_dim, dtype=np.int64)
    row_is_exact_sparse = np.ones(k_dim, dtype=np.uint8)
    BX_raw = np.zeros((k_dim, d_dim), dtype=np.float64)
    BX_c = np.zeros((k_dim, d_dim), dtype=np.float64)

    for k in range(k_dim):
        cnt = 0
        for i in range(n_samples):
            b_ki = B_out[k, i]
            if b_ki > np.float32(0.0):
                w = np.float64(b_ki)
                for d in range(d_dim):
                    xr = np.float64(X_raw[i, d])
                    BX_raw[k, d] += w * xr
                    BX_c[k, d] += w * (xr - x_mean64[d])
                if b_ki > np.float32(1e-7) and cnt < max_support - 1:
                    act_idx[k, cnt] = i
                    act_w[k, cnt] = w
                    cnt += 1
                else:
                    row_is_exact_sparse[k] = 0
            elif b_ki < np.float32(0.0):
                row_is_exact_sparse[k] = 0
        act_len[k] = cnt

    Z_out = np.empty((k_dim, d_dim), dtype=np.float64)
    for k in range(k_dim):
        ak = np.float64(alpha_vec[k])
        for d in range(d_dim):
            Z_out[k, d] = ak * BX_raw[k, d]

    in_work_scratch = np.zeros(n_samples, dtype=np.uint8)
    target_c64 = np.empty(d_dim, dtype=np.float64)

    for sweep in range(n_sweeps):
        skip_mask = np.zeros(k_dim, dtype=np.uint8)
        can_check_skip = np.zeros(k_dim, dtype=np.uint8)
        if sweep > 0:
            inv_x_scale = 1.0 / x_scale
            Diff_all64 = np.zeros((d_dim, k_dim), dtype=np.float64)
            thresh64 = np.zeros(k_dim, dtype=np.float64)
            thresh_raw32 = np.zeros(k_dim, dtype=np.float32)
            any_to_check = False
            for k in range(k_dim):
                ak = np.float64(alpha_vec[k])
                diag_kk = AT_A64[k, k]
                if diag_kk <= diag_tol or ak <= 1e-12:
                    skip_mask[k] = 1
                    continue
                if row_is_exact_sparse[k] == 0 or act_len[k] == 0:
                    continue
                inv_denom = 1.0 / (ak * diag_kk)
                t_sq = 0.0
                diff_sq_k = 0.0
                for d in range(d_dim):
                    rhs = AT_WX64[k, d]
                    for ell in range(k_dim):
                        if ell != k:
                            rhs -= AT_A64[k, ell] * Z_out[ell, d]
                    tc = rhs * inv_denom - x_mean64[d]
                    t_sq += tc * tc
                    dz = (BX_c[k, d] - tc) * inv_x_scale
                    Diff_all64[d, k] = dz
                    diff_sq_k += dz * dz
                kkt_scale_k = max(1.0, np.sqrt(t_sq * inv_x_scale))
                kkt_k = 1e-9 * kkt_scale_k
                ln = act_len[k]
                g_min_a = 1e300
                g_max_a = -1e300
                mu_k = 0.0
                for r in range(ln):
                    gi = act_idx[k, r]
                    gr = 0.0
                    for d in range(d_dim):
                        gr += (np.float64(X_raw[gi, d]) - x_mean64[d]) * Diff_all64[d, k]
                    mu_k += gr
                    if gr < g_min_a:
                        g_min_a = gr
                    if gr > g_max_a:
                        g_max_a = gr
                mu_k /= np.float64(ln)
                if (g_max_a - g_min_a) <= 2.0 * max(2e-7, kkt_k):
                    can_check_skip[k] = 1
                    any_to_check = True
                    thresh64[k] = mu_k - kkt_k
                    shift_k = 0.0
                    for d in range(d_dim):
                        shift_k -= x_mean64[d] * Diff_all64[d, k]
                    f32_m = 16.0 * np.float64(d_dim) * 1.2e-7 * max_raw_norm * np.sqrt(diff_sq_k) + 1e-6
                    thresh_raw32[k] = np.float32((mu_k - kkt_k - f32_m) - shift_k)

            if any_to_check:
                if use_f32_pricing:
                    Diff_all32 = Diff_all64.astype(np.float32)
                    min_col32 = np.full(k_dim, np.float32(1e38), dtype=np.float32)
                    if d_dim == 1 or k_dim == 1:
                        for i in range(n_samples):
                            for k in range(k_dim):
                                if can_check_skip[k] != 0:
                                    v32_acc = np.float32(0.0)
                                    for d in range(d_dim):
                                        v32_acc += X_raw[i, d] * Diff_all32[d, k]
                                    if v32_acc < min_col32[k]:
                                        min_col32[k] = v32_acc
                    else:
                        tile = 4096
                        for s in range(0, n_samples, tile):
                            e = min(s + tile, n_samples)
                            G_tile = np.dot(X_raw[s:e], Diff_all32)
                            m = e - s
                            for i in range(m):
                                for k in range(k_dim):
                                    v_tile = G_tile[i, k]
                                    if v_tile < min_col32[k]:
                                        min_col32[k] = v_tile
                    for k in range(k_dim):
                        if can_check_skip[k] != 0 and min_col32[k] >= thresh_raw32[k]:
                            skip_mask[k] = 1
                else:
                    min_col64 = np.full(k_dim, 1e300, dtype=np.float64)
                    for i in range(n_samples):
                        for k in range(k_dim):
                            if can_check_skip[k] != 0:
                                vk = 0.0
                                for d in range(d_dim):
                                    vk += (np.float64(X_raw[i, d]) - x_mean64[d]) * Diff_all64[d, k]
                                if vk < min_col64[k]:
                                    min_col64[k] = vk
                    for k in range(k_dim):
                        if can_check_skip[k] != 0 and min_col64[k] >= thresh64[k]:
                            skip_mask[k] = 1

            all_skipped = True
            for k in range(k_dim):
                if skip_mask[k] == 0:
                    all_skipped = False
                    break
            if all_skipped:
                break

        changed = False
        row_moved = np.zeros(k_dim, dtype=np.uint8)
        for k in range(k_dim):
            if skip_mask[k] != 0:
                if can_check_skip[k] == 0:
                    continue
                coupled_moved = False
                for ell in range(k):
                    if row_moved[ell] != 0 and abs(AT_A64[k, ell]) > 0.0:
                        coupled_moved = True
                        break
                if not coupled_moved:
                    continue
            ak = np.float64(alpha_vec[k])
            diag_kk = AT_A64[k, k]
            if diag_kk <= diag_tol or ak <= 1e-12:
                continue
            inv_denom = 1.0 / (ak * diag_kk)
            for d in range(d_dim):
                rhs = AT_WX64[k, d]
                for ell in range(k_dim):
                    if ell != k:
                        rhs -= AT_A64[k, ell] * Z_out[ell, d]
                target_c64[d] = rhs * inv_denom - x_mean64[d]

            obj_old = 0.0
            for d in range(d_dim):
                diff_old = BX_c[k, d] - target_c64[d]
                obj_old += diff_old * diff_old

            o_idx, o_w, o_len, z_c_k, z_raw_k = _project_point_onto_conv_X_active_set(
                X_raw,
                x_mean64,
                Xc_norms_sq,
                x_scale,
                max_raw_norm_sq,
                use_f32_pricing,
                target_c64,
                act_idx[k],
                act_w[k],
                int(act_len[k]),
                max_support,
                in_work_scratch,
            )

            obj_new = 0.0
            for d in range(d_dim):
                diff_new = z_c_k[d] - target_c64[d]
                obj_new += diff_new * diff_new

            if obj_new < obj_old:
                if row_is_exact_sparse[k] != 0:
                    for r in range(act_len[k]):
                        B_out[k, act_idx[k, r]] = np.float32(0.0)
                else:
                    for i in range(n_samples):
                        B_out[k, i] = np.float32(0.0)
                act_len[k] = o_len
                for r in range(o_len):
                    gi = o_idx[r]
                    act_idx[k, r] = gi
                    act_w[k, r] = o_w[r]
                    B_out[k, gi] = np.float32(o_w[r])
                row_is_exact_sparse[k] = 1
                for d in range(d_dim):
                    BX_c[k, d] = z_c_k[d]
                    Z_out[k, d] = ak * z_raw_k[d]
                row_moved[k] = 1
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
    *,
    b_stats: tuple[np.ndarray, np.ndarray, np.float64] | None = None,
    dict_cache: tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None = None,
) -> np.ndarray:
    """Update B on the unit simplex via cyclic active-set convex-hull projection (Chen et al., CVPR 2014)."""
    del derivative_max_iter, line_search_max_iter, rel_tol_ls, rel_tol_conv
    assert (WX.shape[0] == A.shape[0]) and (B.shape[1] == X.shape[0]) and (WX.shape[1] == X.shape[1])
    if dict_cache is not None:
        X_raw, x_mean64, Xc_norms_sq, x_scale, max_raw_norm_sq = dict_cache
    else:
        X_raw = np.ascontiguousarray(X, dtype=np.float32)
        x_mean64, Xc_norms_sq, x_scale, max_raw_norm_sq = _prepare_active_set_B_dict_jit(X_raw)
    AT_A64, AT_WX64, _ = _compute_B_sufficient_stats_f64(A, WX) if b_stats is None else b_stats
    B_c = np.ascontiguousarray(B, dtype=np.float32)
    alpha_c: np.ndarray
    if alpha is None:
        alpha_c = np.ones(B_c.shape[0], dtype=np.float32)
    else:
        alpha_c = np.ascontiguousarray(alpha, dtype=np.float32)
    n_sweeps = 2 if B_c.shape[0] > 1 else 1
    return _compute_B_active_set_jit(
        X_raw=X_raw,
        x_mean64=x_mean64,
        Xc_norms_sq=Xc_norms_sq,
        x_scale=x_scale,
        max_raw_norm_sq=max_raw_norm_sq,
        AT_A64=AT_A64,
        AT_WX64=AT_WX64,
        B=B_c,
        alpha_vec=alpha_c,
        n_sweeps=n_sweeps,
    )
