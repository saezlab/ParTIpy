"""Principal Convex Hull Analysis / Projected Gradients solver (Mørup & Hansen, Neurocomputing 2012)."""

import numpy as np
from numba import jit, prange

from partipy._threading import _NUMBA_PARALLEL, _can_use_numba_parallel

from .stats import (
    _center_XZ_stats_with_row_norms,
    _centered_mean_sq_f64,
    _compute_B_sufficient_stats_f64,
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


@jit(nopython=True, parallel=_NUMBA_PARALLEL, cache=True, fastmath=True, nogil=True)  # pragma: no cover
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


@jit(nopython=True, parallel=_NUMBA_PARALLEL, cache=True, nogil=True)  # pragma: no cover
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


@jit(nopython=True, parallel=_NUMBA_PARALLEL, cache=True, fastmath=True, nogil=True)  # pragma: no cover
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


@jit(nopython=True, parallel=_NUMBA_PARALLEL, cache=True, fastmath=True, nogil=True)  # pragma: no cover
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

    XZT64, ZZT64, norm_X_sq, xc_norms_sq = _center_XZ_stats_with_row_norms(X, Z)
    A_arr = np.ascontiguousarray(A, dtype=np.float32)

    if A_arr.shape[0] >= 8192 and _can_use_numba_parallel(A_arr.shape[0], min_work=8192):
        return _compute_A_projected_gradients_parallel_jit(
            XZT64=XZT64,
            ZZT64=ZZT64,
            norm_X_sq=norm_X_sq,
            A=A_arr,
            derivative_max_iter=derivative_max_iter,
            line_search_max_iter=line_search_max_iter,
            rel_tol_ls=rel_tol_ls,
            rel_tol_conv=rel_tol_conv,
            use_parallel=True,
            xc_norms_sq=xc_norms_sq,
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
        xc_norms_sq=xc_norms_sq,
    )


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _compute_A_projected_gradients_jit(
    XZT64: np.ndarray,
    ZZT64: np.ndarray,
    norm_X_sq: np.float64,
    A: np.ndarray,
    derivative_max_iter: np.int32,
    line_search_max_iter: np.int32,
    rel_tol_ls: np.float32,
    rel_tol_conv: np.float32,
    xc_norms_sq: np.ndarray | None = None,
) -> np.ndarray:
    """Solve independent row-simplex PCHA subproblems in float64 registers with curvature preconditioning."""
    _ = norm_X_sq  # Kept for signature compatibility; per-row solves are strictly batch-independent
    n_rows, k_dim = A.shape
    A_out = np.empty((n_rows, k_dim), dtype=np.float32)
    if n_rows == 0 or k_dim == 0:
        return A_out

    q_max = 0.0
    for k in range(k_dim):
        if ZZT64[k, k] > q_max:
            q_max = ZZT64[k, k]

    s_k_arr = np.empty(k_dim, dtype=np.float64)
    degenerate = q_max <= 1e-300
    s_Z = 1.0
    if not degenerate:
        pos_tol = max(1e-30 * q_max, 1e-300)
        s_min = 1e300
        any_found = False
        for k in range(k_dim):
            best_k = 1e300
            found_k = False
            qkk = ZZT64[k, k]
            for ell in range(k_dim):
                if ell != k:
                    d2 = qkk - 2.0 * ZZT64[k, ell] + ZZT64[ell, ell]
                    if d2 > pos_tol and d2 < best_k:
                        best_k = d2
                        found_k = True
            if found_k:
                s_k_arr[k] = best_k
                if best_k < s_min:
                    s_min = best_k
                any_found = True
            else:
                s_k_arr[k] = 0.0
        if not any_found:
            degenerate = True
            s_Z = q_max
            for k in range(k_dim):
                s_k_arr[k] = q_max
        else:
            s_Z = s_min
            for k in range(k_dim):
                if s_k_arr[k] <= 0.0:
                    s_k_arr[k] = s_min
    else:
        for k in range(k_dim):
            s_k_arr[k] = 1.0

    max_iters = int(derivative_max_iter)
    ls_iters = max(int(line_search_max_iter), 0)
    eff_iters = 0 if (degenerate or max_iters <= 0 or ls_iters <= 0) else max_iters

    min_mu = 1e-35
    rel_tol_ls64 = np.float64(rel_tol_ls)
    rel_tol_conv64 = np.float64(rel_tol_conv)
    e_tol_rel = 0.05 * rel_tol_conv64 if rel_tol_conv64 > 0.0 else 0.0
    step_tol_rel = 0.1 * rel_tol_conv64 if rel_tol_conv64 > 0.0 else 0.0
    e_floor = 1e-15 * q_max
    rn_arr = np.full(n_rows, np.inf, dtype=np.float64) if xc_norms_sq is None else xc_norms_sq

    a_row = np.empty(k_dim, dtype=np.float64)
    a_cand = np.empty(k_dim, dtype=np.float64)
    a_half = np.empty(k_dim, dtype=np.float64)
    c_row = np.empty(k_dim, dtype=np.float64)
    h_row = np.empty(k_dim, dtype=np.float64)
    g_row = np.empty(k_dim, dtype=np.float64)
    p_row = np.empty(k_dim, dtype=np.float64)
    d_row = np.empty(k_dim, dtype=np.float64)
    cand_f32 = np.empty(k_dim, dtype=np.float32)

    for i in range(n_rows):
        xn_sq = rn_arr[i]
        has_xn = xn_sq < 1e300
        q_vertex = 1e300
        for k in range(k_dim):
            ck = XZT64[i, k]
            c_row[k] = ck
            qv = ZZT64[k, k] - 2.0 * ck
            if qv < q_vertex:
                q_vertex = qv

        # Initialize simplex-feasible float64 row a_row from A[i]
        s_init = 0.0
        has_neg = False
        n_pos = 0
        for k in range(k_dim):
            v_raw = A[i, k]
            if v_raw < np.float32(0.0):
                has_neg = True
            v = np.float64(v_raw)
            if v > 0.0:
                a_row[k] = v
                s_init += v
                n_pos += 1
            else:
                a_row[k] = 0.0

        init_feasible = (not has_neg) and (abs(s_init - 1.0) <= 1e-6)
        if s_init > 0.0:
            if abs(s_init - 1.0) > 1e-12:
                inv_s = 1.0 / s_init
                for k in range(k_dim):
                    a_row[k] *= inv_s
        else:
            uni = 1.0 / float(k_dim)
            for k in range(k_dim):
                a_row[k] = uni
            n_pos = k_dim

        prev_q = 0.0
        dot_ah = 0.0
        if eff_iters > 0:
            for k in range(k_dim):
                hk = 0.0
                for ell in range(k_dim):
                    al = a_row[ell]
                    if al > 0.0:
                        hk += ZZT64[k, ell] * al
                h_row[k] = hk
                ak = a_row[k]
                dot_ah += ak * hk
                prev_q += ak * (hk - 2.0 * c_row[k])
        q_init64 = prev_q

        mu = 1.0
        mu_initialized = False
        prev_n_pos = n_pos
        moved = False

        for _ in range(eff_iters):
            dot_ag = 0.0
            for k in range(k_dim):
                gk_raw = 2.0 * (h_row[k] - c_row[k])
                g_row[k] = gk_raw
                dot_ag += a_row[k] * gk_raw

            gp_free = 0.0
            sum_p_free = 0.0
            cur_n_pos = 0
            for k in range(k_dim):
                gk = g_row[k] - dot_ag
                g_row[k] = gk
                ak = a_row[k]
                if ak > 0.0:
                    cur_n_pos += 1
                # Translation-invariant local + nearest-edge curvature preconditioner
                curv_k = ZZT64[k, k] - 2.0 * h_row[k] + dot_ah
                if s_k_arr[k] > curv_k:
                    curv_k = s_k_arr[k]
                pk = (s_Z / curv_k) * gk
                p_row[k] = pk
                if ak > 0.0 or gk < 0.0:
                    gp_free += gk * pk
                    sum_p_free += pk

            energy_dec = (0.5 / s_Z) * gp_free
            gain_v = q_vertex - prev_q
            r_curr = max(xn_sq + prev_q, 1e-14 * (xn_sq + q_max)) if has_xn else np.inf
            stop_scale = s_Z if not (r_curr < s_Z) else r_curr
            ref_scale = stop_scale if (gain_v > stop_scale) else gain_v
            if ref_scale > 0.0:
                tol_e = e_tol_rel * ref_scale
                if tol_e < e_floor:
                    tol_e = e_floor
            else:
                tol_e = e_floor
            if gp_free <= 0.0 or energy_dec <= tol_e:
                break

            # Exact Cauchy initial step size along preconditioned simplex tangent velocity (re-seeded on support drop)
            if (not mu_initialized) or (cur_n_pos < prev_n_pos):
                for k in range(k_dim):
                    ak = a_row[k]
                    gk = g_row[k]
                    wk_pk = p_row[k] if (ak > 0.0 or gk < 0.0) else 0.0
                    d_row[k] = wk_pk - sum_p_free * ak
                curv_d = 0.0
                for k in range(k_dim):
                    dk = d_row[k]
                    if dk != 0.0:
                        qdk = 0.0
                        for ell in range(k_dim):
                            qdk += ZZT64[k, ell] * d_row[ell]
                        curv_d += dk * qdk
                if curv_d > 1e-300:
                    mu_cauchy = gp_free / (2.0 * curv_d)
                    if not mu_initialized:
                        mu = min(max(mu_cauchy, 1e-30), 1e30)
                    elif mu_cauchy > 4.0 * mu:
                        mu = min(mu_cauchy, 1e30)
                mu_initialized = True
            prev_n_pos = cur_n_pos

            row_rss_floor = max(1e-12 * stop_scale, e_floor, 1e-300)
            ls_scale = energy_dec
            if gain_v > ls_scale:
                ls_scale = gain_v
            if stop_scale < ls_scale and prev_q <= q_vertex:
                ls_scale = stop_scale
            if ls_scale < row_rss_floor:
                ls_scale = row_rss_floor

            q_bound = prev_q + rel_tol_ls64 * ls_scale
            accepted = False
            accepted_mu = mu
            cand_q = prev_q
            cand_dot_ah = dot_ah

            for _ in range(ls_iters):
                rsum = 0.0
                for k in range(k_dim):
                    val = a_row[k] - mu * p_row[k]
                    if val > 0.0:
                        a_cand[k] = val
                        rsum += val
                    else:
                        a_cand[k] = 0.0
                if rsum > 0.0:
                    inv_r = 1.0 / rsum
                    for k in range(k_dim):
                        a_cand[k] *= inv_r
                else:
                    for k in range(k_dim):
                        a_cand[k] = a_row[k]

                cand_q = 0.0
                cand_dot_ah = 0.0
                for k in range(k_dim):
                    hk = 0.0
                    for ell in range(k_dim):
                        acl = a_cand[ell]
                        if acl > 0.0:
                            hk += ZZT64[k, ell] * acl
                    h_row[k] = hk
                    ack = a_cand[k]
                    cand_dot_ah += ack * hk
                    cand_q += ack * (hk - 2.0 * c_row[k])

                if cand_q <= q_bound:
                    accepted_mu = mu
                    mu *= 1.2
                    accepted = True
                    break
                else:
                    mu *= 0.5
                    if mu < min_mu:
                        break

            if not accepted:
                if mu < min_mu:
                    break
                for k in range(k_dim):
                    hk = 0.0
                    for ell in range(k_dim):
                        al = a_row[ell]
                        if al > 0.0:
                            hk += ZZT64[k, ell] * al
                    h_row[k] = hk
                continue

            moved = True
            delta_q = abs(prev_q - cand_q)
            r_cand = max(xn_sq + cand_q, 1e-14 * (xn_sq + q_max)) if has_xn else np.inf
            stop_scale_cand = s_Z if not (r_cand < s_Z) else r_cand
            cand_rss_floor = max(1e-12 * stop_scale_cand, e_floor, 1e-300)
            conv_denom = q_vertex - cand_q
            if stop_scale_cand < conv_denom:
                conv_denom = stop_scale_cand
            if energy_dec > conv_denom:
                conv_denom = energy_dec
            if conv_denom < cand_rss_floor:
                conv_denom = cand_rss_floor

            if step_tol_rel > 0.0 and cand_q <= q_vertex and (delta_q / conv_denom) < step_tol_rel:
                half_mu = 0.5 * accepted_mu
                if half_mu >= min_mu:
                    rsum_h = 0.0
                    for k in range(k_dim):
                        vh = a_row[k] - half_mu * p_row[k]
                        if vh > 0.0:
                            a_half[k] = vh
                            rsum_h += vh
                        else:
                            a_half[k] = 0.0
                    if rsum_h > 0.0:
                        inv_rh = 1.0 / rsum_h
                        for k in range(k_dim):
                            a_half[k] *= inv_rh
                    else:
                        for k in range(k_dim):
                            a_half[k] = a_row[k]
                    half_q = 0.0
                    half_dot_ah = 0.0
                    for k in range(k_dim):
                        hk = 0.0
                        for ell in range(k_dim):
                            ahl = a_half[ell]
                            if ahl > 0.0:
                                hk += ZZT64[k, ell] * ahl
                        ahk = a_half[k]
                        half_dot_ah += ahk * hk
                        half_q += ahk * (hk - 2.0 * c_row[k])
                    if half_q < cand_q and (abs(prev_q - half_q) / conv_denom) >= step_tol_rel:
                        for k in range(k_dim):
                            a_row[k] = a_half[k]
                        for k in range(k_dim):
                            hk = 0.0
                            for ell in range(k_dim):
                                ahl = a_row[ell]
                                if ahl > 0.0:
                                    hk += ZZT64[k, ell] * ahl
                            h_row[k] = hk
                        prev_q = half_q
                        dot_ah = half_dot_ah
                        mu = half_mu
                        continue
                for k in range(k_dim):
                    a_row[k] = a_cand[k]
                prev_q = cand_q
                dot_ah = cand_dot_ah
                break

            for k in range(k_dim):
                a_row[k] = a_cand[k]
            prev_q = cand_q
            dot_ah = cand_dot_ah

        if (not moved) and init_feasible:
            for k in range(k_dim):
                A_out[i, k] = A[i, k]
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

        # Guarantee float32 rounding never degrades centered float64 objective relative to feasible A[i]
        if moved and init_feasible:
            q_new32 = 0.0
            for k1 in range(k_dim):
                an_1 = np.float64(cand_f32[k1])
                if an_1 > 0.0:
                    qn = 0.0
                    for k2 in range(k_dim):
                        an_2 = np.float64(cand_f32[k2])
                        if an_2 > 0.0:
                            qn += ZZT64[k1, k2] * an_2
                    q_new32 += an_1 * (qn - 2.0 * c_row[k1])
            if q_new32 >= q_init64:
                for k in range(k_dim):
                    A_out[i, k] = A[i, k]
                continue

        for k in range(k_dim):
            A_out[i, k] = cand_f32[k]

    return A_out


@jit(nopython=True, parallel=_NUMBA_PARALLEL, cache=True, nogil=True)  # pragma: no cover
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
    xc_norms_sq: np.ndarray | None = None,
) -> np.ndarray:
    """Parallel per-row PCHA A solver over deterministic 256-row chunks (bit-for-bit identical to serial)."""
    n_rows, k_dim = A.shape
    rn_arr = np.full(n_rows, np.inf, dtype=np.float64) if xc_norms_sq is None else xc_norms_sq
    if not use_parallel:
        return _compute_A_projected_gradients_jit(
            XZT64,
            ZZT64,
            norm_X_sq,
            A,
            derivative_max_iter,
            line_search_max_iter,
            rel_tol_ls,
            rel_tol_conv,
            rn_arr,
        )
    A_out = np.empty((n_rows, k_dim), dtype=np.float32)
    chunk = 256
    n_chunks = (n_rows + chunk - 1) // chunk
    for c_idx in prange(n_chunks):
        s = c_idx * chunk
        e = min(s + chunk, n_rows)
        A_out[s:e] = _compute_A_projected_gradients_jit(
            XZT64[s:e],
            ZZT64,
            norm_X_sq,
            A[s:e],
            derivative_max_iter,
            line_search_max_iter,
            rel_tol_ls,
            rel_tol_conv,
            rn_arr[s:e],
        )
    return A_out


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


@jit(nopython=True, parallel=_NUMBA_PARALLEL, cache=True, nogil=True)  # pragma: no cover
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


@jit(nopython=True, parallel=_NUMBA_PARALLEL, cache=True, fastmath=True, nogil=True)  # pragma: no cover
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


@jit(nopython=True, parallel=_NUMBA_PARALLEL, cache=True, fastmath=True, nogil=True)  # pragma: no cover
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
