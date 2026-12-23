"""Principal Convex Hull Analysis / Projected Gradients solver (Mørup & Hansen, Neurocomputing 2012)."""

import numpy as np
from numba import jit, prange

from partipy._threading import _can_use_numba_parallel

from .stats import (
    _center_XZ_stats_for_simplex_A,
    _centered_mean_sq_f64,
    _compute_B_sufficient_stats_f64,
    _eval_quad_A,
    _eval_quad_Z,
    _matmul_BX_f32_jit,
)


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
def _step_and_normalize_rows(prev_M: np.ndarray, G: np.ndarray, mu: np.float32) -> np.ndarray:
    out = np.empty_like(prev_M)
    _step_and_normalize_rows_into(prev_M, G, mu, out)
    return out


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
