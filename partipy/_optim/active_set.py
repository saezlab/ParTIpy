"""Active-set simplex quadratic-programming solver (Chen, Mairal & Harchaoui, CVPR 2014)."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import jit, prange

from partipy._threading import _NUMBA_PARALLEL, _can_use_numba_parallel, _python_thread_count

from .stats import (
    _bulk_spread_sq,
    _center_XZ_stats_with_row_norms,
    _compute_B_sufficient_stats_f64,
    _compute_fw_bulk_edge_scale,
)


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
    xc_norms_sq: np.ndarray | None = None,
) -> None:
    rn_arr = np.full(end_n, np.inf, dtype=np.float64) if xc_norms_sq is None else xc_norms_sq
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
                q_norm0 = dot_ag0 - dot_ac0
                tol_scale0 = min(warm_tol_scale, f_vertex - 0.5 * q_norm0)
                xn_sq = rn_arr[n]
                if xn_sq < 1e300:
                    xn_norm = xn_sq * inv_q_scale
                    r_half0 = 0.5 * max(xn_norm + q_norm0, 1e-14 * (xn_norm + q_norm_max))
                    if r_half0 < tol_scale0:
                        tol_scale0 = r_half0
                tol0 = 5e-6 * tol_scale0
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
    XZT64: np.ndarray,
    Q64: np.ndarray,
    A_init: np.ndarray,
    use_warm_start: bool,
    max_steps: int,
    xc_norms_sq: np.ndarray | None = None,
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
    rn_arr = np.full(n_samples, np.inf, dtype=np.float64) if xc_norms_sq is None else xc_norms_sq
    chunk_size = 256
    n_chunks = (n_samples + chunk_size - 1) // chunk_size
    for chunk_idx in range(n_chunks):
        start_n = chunk_idx * chunk_size
        end_n = min(start_n + chunk_size, n_samples)
        _active_set_A_solve_chunk(
            XZT64, Q_norm, inv_q_scale, A_init, use_warm_start, max_steps, start_n, end_n, A_out, rn_arr
        )
    return A_out


@jit(nopython=True, parallel=_NUMBA_PARALLEL, cache=True, nogil=True)  # pragma: no cover
def _compute_A_active_set_jit(
    XZT64: np.ndarray,
    Q64: np.ndarray,
    A_init: np.ndarray,
    use_warm_start: bool,
    max_steps: int,
    xc_norms_sq: np.ndarray | None = None,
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
    rn_arr = np.full(n_samples, np.inf, dtype=np.float64) if xc_norms_sq is None else xc_norms_sq
    chunk_size = 256
    n_chunks = (n_samples + chunk_size - 1) // chunk_size
    for chunk_idx in prange(n_chunks):
        start_n = chunk_idx * chunk_size
        end_n = min(start_n + chunk_size, n_samples)
        _active_set_A_solve_chunk(
            XZT64, Q_norm, inv_q_scale, A_init, use_warm_start, max_steps, start_n, end_n, A_out, rn_arr
        )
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
    XZT64, Q64, _, xc_norms_sq = _center_XZ_stats_with_row_norms(X, Z)
    n_samples, k_dim = XZT64.shape
    max_steps = max(int(derivative_max_iter), 4 * k_dim + 8)
    kernel = (
        _compute_A_active_set_jit
        if _can_use_numba_parallel(n_samples, min_work=2048)
        else _compute_A_active_set_serial_jit
    )
    if A is None:
        A_dummy = np.empty((1, k_dim), dtype=np.float32)
        return kernel(
            XZT64=XZT64, Q64=Q64, A_init=A_dummy, use_warm_start=False, max_steps=max_steps, xc_norms_sq=xc_norms_sq
        )
    A_c = np.ascontiguousarray(A, dtype=np.float32)
    # With 2 archetypes, a row takes so little time that starting threads only pays off for many rows
    n_threads = _python_thread_count(n_samples, min_work=2048 if k_dim > 2 else 16_384)
    if n_threads > 1:
        # Rows are independent, so chunks give the same result. 4 chunks per thread even out fast and slow cores
        size = -(-n_samples // (4 * n_threads))

        def solve_chunk(start: int) -> np.ndarray:
            rows = slice(start, start + size)
            return _compute_A_active_set_serial_jit(
                XZT64=XZT64[rows],
                Q64=Q64,
                A_init=A_c[rows],
                use_warm_start=True,
                max_steps=max_steps,
                xc_norms_sq=xc_norms_sq[rows],
            )

        with ThreadPoolExecutor(n_threads) as pool:
            return np.concatenate(list(pool.map(solve_chunk, range(0, n_samples, size))))
    return kernel(XZT64=XZT64, Q64=Q64, A_init=A_c, use_warm_start=True, max_steps=max_steps, xc_norms_sq=xc_norms_sq)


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
    bulk_sq: float = np.inf,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Two-level exact convex-hull projection onto conv(X_raw - x_mean64) without storing an N x D float64 dictionary."""
    n_samples, d_dim = X_raw.shape
    inv_x_scale = 1.0 / x_scale
    max_raw_norm = np.sqrt(max_raw_norm_sq)
    t_norm_sq = 0.0
    for d in range(d_dim):
        t_norm_sq += target_c64[d] * target_c64[d]
    kkt_scale = max(1.0, np.sqrt(t_norm_sq * inv_x_scale))
    bulk_ratio = 1.0 if not (bulk_sq < x_scale) else max(bulk_sq * inv_x_scale, 0.0)
    kkt_tol = max(1e-9 * bulk_ratio, 1e-15) * kkt_scale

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
    bulk_sq: float = np.inf,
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
    eff_ref_sq = x_scale if not (bulk_sq < x_scale and bulk_sq > 0.0) else bulk_sq
    use_f32_pricing = (1e-20 <= x_scale <= 1e20) and (max_raw_norm_sq <= 1024.0 * eff_ref_sq)
    max_raw_norm = np.sqrt(max_raw_norm_sq)
    bulk_ratio = 1.0 if not (bulk_sq < x_scale) else max(bulk_sq / x_scale, 0.0)
    kkt_base = max(1e-9 * bulk_ratio, 1e-15)
    active_spread_floor = max(2e-7 * bulk_ratio, 1e-15)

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
                kkt_k = kkt_base * kkt_scale_k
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
                if (g_max_a - g_min_a) <= 2.0 * max(active_spread_floor, kkt_k):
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
                bulk_sq,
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
    bulk_sq = _bulk_spread_sq(X_raw)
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
        bulk_sq=bulk_sq,
    )
