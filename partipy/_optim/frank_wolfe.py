"""Away-Step and tiled sparse-support Frank-Wolfe solver (Bauckhage et al. 2015; Jaggi 2013)."""

import numpy as np
from numba import jit, prange

from partipy._threading import _NUMBA_PARALLEL, _can_use_numba_parallel

from .stats import (
    _center_XZ_stats_with_row_norms,
    _compute_B_sufficient_stats_f64,
    _compute_fw_bulk_edge_scale,
    _eval_quad_Z,
    _matmul_BX_f32_jit,
)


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
    xc_norms_sq: np.ndarray | None = None,
) -> None:
    """Solve independent row-simplex subproblems via register-resident float64 Away-Step Frank-Wolfe."""
    k_dim = XZT64.shape[1]
    q_max = 0.0
    for k in range(k_dim):
        if ZZT64[k, k] > q_max:
            q_max = ZZT64[k, k]
    rn_arr = np.full(end_i, np.inf, dtype=np.float64) if xc_norms_sq is None else xc_norms_sq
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
            # bound gap relative to row i's vertex gain and row i's own squared residual ||x_i - Z^T a_i||_2^2
            gap_fw = 2.0 * (dot_ag - min_g)
            q_curr = 2.0 * dot_ag - dot_ah
            xn_sq = rn_arr[i]
            tol_i = min(row_gap_tol, rel_gap * (q_vertex - q_curr))
            if xn_sq < 1e300:
                r_curr = max(xn_sq + q_curr, 1e-14 * (xn_sq + q_max))
                tol_r = rel_gap * r_curr
                if tol_r < tol_i:
                    tol_i = tol_r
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


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _compute_A_frank_wolfe_serial_jit(
    XZT64: np.ndarray,
    ZZT64: np.ndarray,
    A: np.ndarray,
    derivative_max_iter: np.int32,
    rel_tol_conv: np.float32,
    xc_norms_sq: np.ndarray | None = None,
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
    rn_arr = np.full(n_rows, np.inf, dtype=np.float64) if xc_norms_sq is None else xc_norms_sq
    _fw_solve_row_chunk(XZT64, ZZT64, A, eff_iters, row_gap_tol, rel_gap, gap_floor, curv_tol, 0, n_rows, A_out, rn_arr)
    return A_out


@jit(nopython=True, parallel=_NUMBA_PARALLEL, cache=True, nogil=True)  # pragma: no cover
def _compute_A_frank_wolfe_parallel_jit(
    XZT64: np.ndarray,
    ZZT64: np.ndarray,
    A: np.ndarray,
    derivative_max_iter: np.int32,
    rel_tol_conv: np.float32,
    xc_norms_sq: np.ndarray | None = None,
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
    rn_arr = np.full(n_rows, np.inf, dtype=np.float64) if xc_norms_sq is None else xc_norms_sq
    chunk = 512
    n_chunks = (n_rows + chunk - 1) // chunk
    for c_idx in prange(n_chunks):
        s = c_idx * chunk
        e = min(s + chunk, n_rows)
        _fw_solve_row_chunk(XZT64, ZZT64, A, eff_iters, row_gap_tol, rel_gap, gap_floor, curv_tol, s, e, A_out, rn_arr)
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

    XZT64, ZZT64, _, xc_norms_sq = _center_XZ_stats_with_row_norms(X, Z)
    A_arr = np.ascontiguousarray(A, dtype=np.float32)

    if _can_use_numba_parallel(A_arr.shape[0], min_work=4096):
        return _compute_A_frank_wolfe_parallel_jit(
            XZT64=XZT64,
            ZZT64=ZZT64,
            A=A_arr,
            derivative_max_iter=derivative_max_iter_i32,
            rel_tol_conv=rel_tol_conv_f32,
            xc_norms_sq=xc_norms_sq,
        )
    return _compute_A_frank_wolfe_serial_jit(
        XZT64=XZT64,
        ZZT64=ZZT64,
        A=A_arr,
        derivative_max_iter=derivative_max_iter_i32,
        rel_tol_conv=rel_tol_conv_f32,
        xc_norms_sq=xc_norms_sq,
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


@jit(nopython=True, parallel=_NUMBA_PARALLEL, cache=True, fastmath=True, nogil=True)  # pragma: no cover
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
