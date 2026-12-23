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
    n_cols = B_curr.shape[1]
    dummy_a = np.empty(1, dtype=np.float32)
    Z_curr = _matmul_BX_f32_jit(B_curr, X, dummy_a, False)
    D_Z = np.empty((k_dim, d_dim), dtype=np.float64)
    argmins = np.empty(k_dim, dtype=np.int64)
    G_1d = np.empty((k_dim, n_cols), dtype=np.float32) if d_dim == 1 else np.empty((1, 1), dtype=np.float32)

    curr_RSS = max(norm_WX_sq + _eval_quad_Z(Z_curr, AT_A64, AT_WX64), np.float64(0.0))
    rel_tol_conv64 = np.float64(rel_tol_conv)
    scale_ref = max(norm_WX_sq, np.float64(1e-30))

    for _ in range(derivative_max_iter):
        M = np.dot(AT_A, Z_curr) - AT_WX  # K x D (half-gradient wrt Z)
        if d_dim == 1:
            for k in range(k_dim):
                mk0 = M[k, 0]
                for j in range(n_cols):
                    G_1d[k, j] = mk0 * X[j, 0]
            G_half = G_1d
        else:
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

    for n in range(start_n, end_n):
        c_max_abs = 1.0
        for j in range(k_dim):
            in_active[j] = 0
            alpha[j] = 0.0
            cj = XZT64[n, j] * inv_q_scale
            c_row[j] = cj
            if abs(cj) > c_max_abs:
                c_max_abs = abs(cj)
        kkt_tol = 1e-10 * c_max_abs

        a_size = 0
        if use_warm_start:
            s_pos = 0.0
            for j in range(k_dim):
                val = np.float64(A_init[n, j])
                if val > 1e-8:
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
    if q_scale <= 1e-30:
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
    if q_scale <= 1e-30:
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


@jit(nopython=True, inline="always", nogil=True)  # pragma: no cover
def _matvec_f64_scaled(M: np.ndarray, v: np.ndarray, scale: float) -> np.ndarray:
    n_rows, n_cols = M.shape
    out = np.empty(n_rows, dtype=np.float64)
    for i in range(n_rows):
        acc = 0.0
        for j in range(n_cols):
            acc += M[i, j] * v[j]
        out[i] = acc * scale
    return out


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _project_point_onto_conv_X_active_set(
    Xc64: np.ndarray,
    X_raw: np.ndarray,
    Xc_norms_sq: np.ndarray,
    x_scale: float,
    target_c64: np.ndarray,
    beta_init: np.ndarray,
    max_support: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project centered target_c64 in R^D onto conv(Xc64) in scale-normalized float64 without forming X X^T."""
    n_samples, d_dim = Xc64.shape
    if x_scale <= 1e-30:
        beta_deg = np.zeros(n_samples, dtype=np.float32)
        s_deg = 0.0
        for idx in range(n_samples):
            v_deg = np.float64(beta_init[idx])
            if v_deg > 0.0:
                s_deg += v_deg
        if s_deg > 0.0:
            inv_deg = 1.0 / s_deg
            for idx in range(n_samples):
                v_deg = np.float64(beta_init[idx])
                if v_deg > 0.0:
                    beta_deg[idx] = np.float32(v_deg * inv_deg)
        else:
            beta_deg[0] = np.float32(1.0)
        z_c_deg = np.zeros(d_dim, dtype=np.float64)
        z_raw_deg = np.empty(d_dim, dtype=np.float64)
        for d in range(d_dim):
            z_raw_deg[d] = np.float64(X_raw[0, d])
        return beta_deg, z_c_deg, z_raw_deg

    inv_x_scale = 1.0 / x_scale
    active = np.empty(max_support, dtype=np.int64)
    in_active = np.zeros(n_samples, dtype=np.uint8)
    alpha_sub = np.zeros(max_support, dtype=np.float64)

    a_size = 0
    s_pos = 0.0
    for idx in range(n_samples):
        val = np.float64(beta_init[idx])
        if val > 1e-7 and a_size < max_support - 1:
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

    Xt_norm = _matvec_f64_scaled(Xc64, target_c64, inv_x_scale)
    t_norm_sq = 0.0
    for d in range(d_dim):
        t_norm_sq += target_c64[d] * target_c64[d]
    kkt_scale = max(1.0, np.sqrt(t_norm_sq * inv_x_scale))
    kkt_tol = 1e-9 * kkt_scale

    if a_size == 0:
        best_i = 0
        best_obj = 0.5 * Xc_norms_sq[0] * inv_x_scale - Xt_norm[0]
        for i in range(1, n_samples):
            obj = 0.5 * Xc_norms_sq[i] * inv_x_scale - Xt_norm[i]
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
    diff_z_norm = np.empty(d_dim, dtype=np.float64)

    for r in range(a_size):
        ir = active[r]
        for c in range(r + 1):
            ic = active[c]
            dot_xx = 0.0
            for d in range(d_dim):
                dot_xx += Xc64[ir, d] * Xc64[ic, d]
            q_rc = dot_xx * inv_x_scale
            Q_sub[r, c] = q_rc
            Q_sub[c, r] = q_rc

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
                    b_sub[r] = Xt_norm[active[r]]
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
                in_active[active[min_pos]] = 0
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
                    acc += alpha_sub[r] * Xc64[active[r], d]
                diff_z_norm[d] = (acc - target_c64[d]) * inv_x_scale

            grad_all = _matvec_f64_scaled(Xc64, diff_z_norm, 1.0)
            mu_eq = 0.0
            for r in range(a_size):
                mu_eq += grad_all[active[r]]
            mu_eq /= np.float64(a_size)

            if a_size >= max_support:
                break

            best_i = -1
            min_g = mu_eq - kkt_tol
            for i in range(n_samples):
                if in_active[i] == 0:
                    gi = grad_all[i]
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
                    dot_xx += Xc64[best_i, d] * Xc64[ic, d]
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
    z_c_out = np.zeros(d_dim, dtype=np.float64)
    z_raw_out = np.zeros(d_dim, dtype=np.float64)
    s_tot = 0.0
    for r in range(a_size):
        s_tot += alpha_sub[r]
    if s_tot > 0.0:
        inv_s = 1.0 / s_tot
        s32 = 0.0
        for r in range(a_size):
            w_r = np.float32(alpha_sub[r] * inv_s)
            beta_out[active[r]] = w_r
            s32 += np.float64(w_r)
        inv32 = 1.0 / s32 if s32 > 0.0 else 1.0
        for r in range(a_size):
            ir = active[r]
            w64 = np.float64(np.float32(np.float64(beta_out[ir]) * inv32))
            beta_out[ir] = np.float32(w64)
            for d in range(d_dim):
                z_c_out[d] += w64 * Xc64[ir, d]
                z_raw_out[d] += w64 * np.float64(X_raw[ir, d])
    else:
        beta_out[active[0]] = np.float32(1.0)
        for d in range(d_dim):
            z_c_out[d] = Xc64[active[0], d]
            z_raw_out[d] = np.float64(X_raw[active[0], d])
    return beta_out, z_c_out, z_raw_out


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _prepare_active_set_B_dict_jit(X_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Precompute centered float64 dictionary Xc64, mean, squared row norms, and scale in two contiguous passes."""
    n_samples, d_dim = X_raw.shape
    x_mean64 = np.zeros(d_dim, dtype=np.float64)
    for i in range(n_samples):
        for d in range(d_dim):
            x_mean64[d] += np.float64(X_raw[i, d])
    inv_n = 1.0 / np.float64(max(n_samples, 1))
    for d in range(d_dim):
        x_mean64[d] *= inv_n

    Xc64 = np.empty((n_samples, d_dim), dtype=np.float64)
    Xc_norms_sq = np.empty(n_samples, dtype=np.float64)
    total_norm_sq = 0.0
    for i in range(n_samples):
        acc = 0.0
        for d in range(d_dim):
            v = np.float64(X_raw[i, d]) - x_mean64[d]
            Xc64[i, d] = v
            acc += v * v
        Xc_norms_sq[i] = acc
        total_norm_sq += acc
    x_scale = total_norm_sq * inv_n
    return Xc64, x_mean64, Xc_norms_sq, x_scale


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _compute_B_active_set_jit(
    X_raw: np.ndarray,
    Xc64: np.ndarray,
    x_mean64: np.ndarray,
    Xc_norms_sq: np.ndarray,
    x_scale: float,
    AT_A64: np.ndarray,
    AT_WX64: np.ndarray,
    B: np.ndarray,
    alpha_vec: np.ndarray,
    n_sweeps: int,
) -> np.ndarray:
    """Cyclic Gauss-Seidel convex-hull projection update for B supporting sample weights and hull relaxation."""
    n_samples, d_dim = Xc64.shape
    k_dim = B.shape[0]

    max_diag_ata = 0.0
    for k in range(k_dim):
        if AT_A64[k, k] > max_diag_ata:
            max_diag_ata = AT_A64[k, k]
    diag_tol = max(1e-12 * max_diag_ata, 1e-30)

    B_out = B.copy()
    BX_raw = np.zeros((k_dim, d_dim), dtype=np.float64)
    BX_c = np.zeros((k_dim, d_dim), dtype=np.float64)
    for i in range(n_samples):
        for k in range(k_dim):
            b_ki = B_out[k, i]
            if b_ki != np.float32(0.0):
                w = np.float64(b_ki)
                for d in range(d_dim):
                    BX_raw[k, d] += w * np.float64(X_raw[i, d])
                    BX_c[k, d] += w * Xc64[i, d]
    Z_out = np.empty((k_dim, d_dim), dtype=np.float64)
    for k in range(k_dim):
        ak = np.float64(alpha_vec[k])
        for d in range(d_dim):
            Z_out[k, d] = ak * BX_raw[k, d]

    max_support = min(n_samples, max(3 * d_dim + 8, 32))
    target_c64 = np.empty(d_dim, dtype=np.float64)

    for _sweep in range(n_sweeps):
        changed = False
        for k in range(k_dim):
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

            beta_k, z_c_k, z_raw_k = _project_point_onto_conv_X_active_set(
                Xc64, X_raw, Xc_norms_sq, x_scale, target_c64, B_out[k], max_support
            )

            obj_new = 0.0
            for d in range(d_dim):
                diff_new = z_c_k[d] - target_c64[d]
                obj_new += diff_new * diff_new

            if obj_new < obj_old:
                B_out[k, :] = beta_k
                for d in range(d_dim):
                    BX_c[k, d] = z_c_k[d]
                    Z_out[k, d] = ak * z_raw_k[d]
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
    dict_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None = None,
) -> np.ndarray:
    """Update B on the unit simplex via cyclic active-set convex-hull projection (Chen et al., CVPR 2014)."""
    del derivative_max_iter, line_search_max_iter, rel_tol_ls, rel_tol_conv
    assert (WX.shape[0] == A.shape[0]) and (B.shape[1] == X.shape[0]) and (WX.shape[1] == X.shape[1])
    if dict_cache is not None:
        X_raw, Xc64, x_mean64, Xc_norms_sq, x_scale = dict_cache
    else:
        X_raw = np.ascontiguousarray(X, dtype=np.float32)
        Xc64, x_mean64, Xc_norms_sq, x_scale = _prepare_active_set_B_dict_jit(X_raw)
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
        Xc64=Xc64,
        x_mean64=x_mean64,
        Xc_norms_sq=Xc_norms_sq,
        x_scale=x_scale,
        AT_A64=AT_A64,
        AT_WX64=AT_WX64,
        B=B_c,
        alpha_vec=alpha_c,
        n_sweeps=n_sweeps,
    )
