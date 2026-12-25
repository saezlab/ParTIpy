"""Shared sufficient-statistics, RSS evaluation, and relaxed hull alpha kernels for archetypal analysis."""

import numpy as np
from numba import jit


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


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_RSS_AZ(X: np.ndarray, A: np.ndarray, Z: np.ndarray) -> np.float64:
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
        return acc1
    block_size = 512
    acc = np.float64(0.0)
    for start in range(0, n_samples, block_size):
        end = start + block_size
        if end > n_samples:
            end = n_samples
        rows = end - start
        if rows == 1:
            row_acc = np.float64(0.0)
            for d in range(n_features):
                az_d = np.float32(0.0)
                for k in range(k_dim):
                    az_d += A[start, k] * Z[k, d]
                diff = np.float64(X[start, d]) - np.float64(az_d)
                row_acc += diff * diff
            acc += row_acc
        else:
            AZ_block = np.dot(A[start:end], Z)
            for i in range(rows):
                row_acc = np.float64(0.0)
                for d in range(n_features):
                    diff = np.float64(X[start + i, d]) - np.float64(AZ_block[i, d])
                    row_acc += diff * diff
                acc += row_acc
    return acc


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_RSS_ABX(X: np.ndarray, A: np.ndarray, B: np.ndarray, WX: np.ndarray) -> np.float64:
    dummy_a = np.empty(1, dtype=np.float32)
    Z = _matmul_BX_f32_jit(B, X, dummy_a, False)
    return _compute_RSS_AZ(WX, A, Z)


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _compute_RSS_ABXalpha(X: np.ndarray, A: np.ndarray, B: np.ndarray, WX: np.ndarray, alpha: np.ndarray) -> np.float64:
    Z = _matmul_BX_f32_jit(B, X, alpha, True)
    return _compute_RSS_AZ(WX, A, Z)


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
def _center_XZ_stats_with_row_norms_jit(
    X: np.ndarray,
    Z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.float64, np.ndarray]:
    """L2-blocked float64 centering, Gram formation, and per-row ||X_i - z_mean||_2^2 without N x D float64 heap allocations."""
    n_rows, d_dim = X.shape
    k_dim = Z.shape[0]
    z_mean = np.zeros(d_dim, dtype=np.float64)
    for k in range(k_dim):
        for d in range(d_dim):
            z_mean[d] += np.float64(Z[k, d])
    k_denom = np.float64(max(k_dim, 1))
    for d in range(d_dim):
        z_mean[d] /= k_denom

    Zc = np.empty((k_dim, d_dim), dtype=np.float64)
    for k in range(k_dim):
        for d in range(d_dim):
            Zc[k, d] = np.float64(Z[k, d]) - z_mean[d]
    ZZT64 = np.ascontiguousarray(np.dot(Zc, Zc.T))
    XZT64 = np.empty((n_rows, k_dim), dtype=np.float64)
    xc_norms_sq = np.empty(n_rows, dtype=np.float64)

    norm_sq = np.float64(0.0)
    if d_dim <= 128:
        x_row = np.empty(d_dim, dtype=np.float64)
        for row in range(n_rows):
            acc = np.float64(0.0)
            for d in range(d_dim):
                v = np.float64(X[row, d]) - z_mean[d]
                x_row[d] = v
                acc += v * v
            xc_norms_sq[row] = acc
            norm_sq += acc
            for k in range(k_dim):
                dot_k = np.float64(0.0)
                for d in range(d_dim):
                    dot_k += x_row[d] * Zc[k, d]
                XZT64[row, k] = dot_k
        return XZT64, ZZT64, norm_sq, xc_norms_sq

    ZcT = np.ascontiguousarray(Zc.T)
    blk = 4096
    Xc_buf = np.empty((max(min(blk, max(n_rows, 1)), 2), d_dim), dtype=np.float64)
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
            xc_norms_sq[row] = acc
            norm_sq += acc
        if m == 1:
            for d in range(d_dim):
                Xc_buf[1, d] = np.float64(0.0)
            XZT64[s:e] = np.dot(Xc_buf[:2], ZcT)[:1]
        else:
            XZT64[s:e] = np.dot(buf, ZcT)
    return XZT64, ZZT64, norm_sq, xc_norms_sq


def _center_XZ_stats_blocked_jit(
    X: np.ndarray,
    Z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.float64]:
    """L2-blocked float64 centering and Gram formation without N x D float64 heap allocations."""
    XZT64, ZZT64, norm_sq, _ = _center_XZ_stats_with_row_norms_jit(X, Z)
    return XZT64, ZZT64, norm_sq


def _center_XZ_stats_with_row_norms(
    X: np.ndarray, Z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.float64, np.ndarray]:
    """Translate X and Z by the float64 centroid of Z and form float64 sufficient statistics plus per-row ||X_i - z_mean||_2^2."""
    X_arr = X if (isinstance(X, np.ndarray) and X.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(X)
    Z_arr = Z if (isinstance(Z, np.ndarray) and Z.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(Z)
    return _center_XZ_stats_with_row_norms_jit(X_arr, Z_arr)


def _center_XZ_stats_for_simplex_A(X: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.float64]:
    """Translate X and Z by the float64 centroid of Z and form float64 sufficient statistics."""
    XZT64, ZZT64, norm_sq, _ = _center_XZ_stats_with_row_norms(X, Z)
    return XZT64, ZZT64, norm_sq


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
    return float(max(raw_rss64, 0.0))


def _bulk_spread_sq(X: np.ndarray, max_rows: int = 2048) -> float:
    """Outlier-immune, shift-invariant bulk cell spread (median squared distance to coordinate median)."""
    n_rows = int(X.shape[0])
    if n_rows <= 1:
        return 0.0 if n_rows == 1 else np.inf
    step = max(1, n_rows // max_rows)
    S = np.asarray(X[::step], dtype=np.float64)
    diff = S - np.median(S, axis=0)
    sq_dists = np.einsum("ij,ij->i", diff, diff)
    med_sq = float(np.median(sq_dists))
    if med_sq > 0.0:
        return med_sq
    nz = sq_dists[sq_dists > 0.0]
    if nz.size > 0:
        return float(np.median(nz))
    return 0.0 if n_rows <= 16 else np.inf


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
