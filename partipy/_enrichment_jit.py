"""Numba-accelerated dense and CSC-sparse quantile gene enrichment kernels matching SciPy."""

from __future__ import annotations

import math

import numpy as np
from numba import jit, prange

from ._threading import _NUMBA_PARALLEL, _can_use_numba_parallel, _capped_threadpool_limits

_ENRICHMENT_PARALLEL_MIN_WORK = 200_000
_ENRICHMENT_GENE_CHUNK_SIZE = 64
_ENRICHMENT_MAX_VIRTUAL_WORKERS = 16


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _mwu_asymptotic_stat_pval(
    r0_sum: float,
    n0: int,
    n1: int,
    tie_term: float,
    alt_code: int,
) -> tuple[float, float]:
    """Match scipy.stats.mannwhitneyu(..., method='asymptotic', use_continuity=True) exactly."""
    n0_f = float(n0)
    n1_f = float(n1)
    u1 = r0_sum - 0.5 * n0_f * (n0_f + 1.0)
    u2 = n0_f * n1_f - u1

    if alt_code == 1:  # "greater"
        u_eval = u1
        factor = 1.0
    elif alt_code == 2:  # "less"
        u_eval = u2
        factor = 1.0
    else:  # "two-sided"
        u_eval = u1 if u1 >= u2 else u2
        factor = 2.0

    mu = 0.5 * n0_f * n1_f
    n_tot = n0_f + n1_f
    var_u = (n0_f * n1_f / 12.0) * ((n_tot + 1.0) - tie_term / (n_tot * (n_tot - 1.0)))
    numerator = u_eval - mu - 0.5

    if var_u <= 0.0:
        if numerator < 0.0:
            pval = 1.0
        elif numerator > 0.0:
            pval = 0.0
        else:
            pval = min(0.5 * factor, 1.0)
    else:
        z = numerator / math.sqrt(var_u)
        sf = 0.5 * math.erfc(z / 1.4142135623730951)
        pval = sf * factor
        if pval > 1.0:
            pval = 1.0
        elif pval < 0.0:
            pval = 0.0
    return u1, pval


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _welch_t_stat_df(
    mean0: float,
    ssd0: float,
    n0: int,
    mean1: float,
    ssd1: float,
    n1: int,
) -> tuple[float, float]:
    """Match scipy.stats.ttest_ind(..., equal_var=False) using centered sums of squared deviations."""
    n0_f = float(n0)
    n1_f = float(n1)
    v0 = ssd0 / (n0_f - 1.0)
    v1 = ssd1 / (n1_f - 1.0)
    if v0 < 0.0:
        v0 = 0.0
    if v1 < 0.0:
        v1 = 0.0

    se0 = v0 / n0_f
    se1 = v1 / n1_f
    se_tot = se0 + se1
    diff = mean0 - mean1
    if se_tot <= 0.0:
        if diff == 0.0:
            return np.nan, 1.0
        return (np.inf if diff > 0.0 else -np.inf), 1.0

    t_stat = diff / math.sqrt(se_tot)
    denom = (se0 * se0) / (n0_f - 1.0) + (se1 * se1) / (n1_f - 1.0)
    df = (se_tot * se_tot) / denom if denom > 0.0 else 1.0
    return t_stat, df


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _sparse_elem_at(
    neg_buf: np.ndarray,
    neg_offset: int,
    n_neg: int,
    n_zero: int,
    pos_buf: np.ndarray,
    pos_offset: int,
    idx: int,
) -> float:
    if idx < n_neg:
        return float(neg_buf[neg_offset + idx])
    if idx < n_neg + n_zero:
        return 0.0
    return float(pos_buf[pos_offset + (idx - n_neg - n_zero)])


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _sparse_median_slice(
    neg_buf: np.ndarray,
    neg_offset: int,
    n_neg: int,
    pos_buf: np.ndarray,
    pos_offset: int,
    n_pos: int,
    total_len: int,
) -> float:
    n_zero = total_len - n_neg - n_pos
    mid = total_len // 2
    if (total_len & 1) == 1:
        return _sparse_elem_at(neg_buf, neg_offset, n_neg, n_zero, pos_buf, pos_offset, mid)
    left = _sparse_elem_at(neg_buf, neg_offset, n_neg, n_zero, pos_buf, pos_offset, mid - 1)
    right = _sparse_elem_at(neg_buf, neg_offset, n_neg, n_zero, pos_buf, pos_offset, mid)
    return 0.5 * (left + right)


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _unique_max_is_bin0(binned_stats: np.ndarray, n_bins: int) -> bool:
    max_val = binned_stats[0]
    for b in range(1, n_bins):
        if binned_stats[b] > max_val:
            max_val = binned_stats[b]
    if binned_stats[0] != max_val:
        return False
    ties = 0
    for b in range(n_bins):
        if binned_stats[b] == max_val:
            ties += 1
    return ties == 1


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _compute_bin_offsets(bin_counts: np.ndarray) -> np.ndarray:
    n_archetypes, n_bins = bin_counts.shape
    bin_offsets = np.empty((n_archetypes, n_bins + 1), dtype=np.int64)
    for k in range(n_archetypes):
        bin_offsets[k, 0] = 0
        for b in range(n_bins):
            bin_offsets[k, b + 1] = bin_offsets[k, b] + bin_counts[k, b]
    return bin_offsets


@jit(nopython=True, nogil=True)  # pragma: no cover
def _csc_enrichment_worker(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    n_cells: int,
    bin_ids: np.ndarray,
    bin_counts: np.ndarray,
    bin_offsets: np.ndarray,
    use_wilcox: bool,
    alt_code: int,
    require_max_in_bin0: bool,
    use_median_bin_stat: bool,
    worker_id: int,
    n_workers: int,
    chunk_size: int,
    out_stat: np.ndarray,
    out_pval_or_df: np.ndarray,
    out_mean_diff: np.ndarray,
    out_median_diff: np.ndarray,
    out_mean0: np.ndarray,
    out_mean1: np.ndarray,
    out_median0: np.ndarray,
    out_median1: np.ndarray,
    out_max_bin0: np.ndarray,
    nan_genes: np.ndarray,
) -> None:
    """Evaluate cyclic 64-gene chunks of CSC columns using compact worker-local L2-resident scratch buffers."""
    n_archetypes = bin_ids.shape[0]
    n_bins = bin_counts.shape[1]
    n_genes = indptr.shape[0] - 1
    n_chunks = (n_genes + chunk_size - 1) // chunk_size
    need_all_bin_medians = require_max_in_bin0 and use_median_bin_stat

    max_nnz = 1
    for c_idx in range(worker_id, n_chunks, n_workers):
        g_start = c_idx * chunk_size
        g_end = g_start + chunk_size
        if g_end > n_genes:
            g_end = n_genes
        for g in range(g_start, g_end):
            nnz_g = int(indptr[g + 1]) - int(indptr[g])
            if 0 < nnz_g <= n_cells and nnz_g > max_nnz:
                max_nnz = nnz_g

    max_bin_offset = n_cells
    if need_all_bin_medians:
        for k in range(n_archetypes):
            if int(bin_offsets[k, n_bins]) > max_bin_offset:
                max_bin_offset = int(bin_offsets[k, n_bins])

    sorted_vals = np.empty(max_nnz, dtype=np.float64)
    sorted_rows = np.empty(max_nnz, dtype=np.int32)
    delta_ranks = np.empty(max_nnz if use_wilcox else 1, dtype=np.float64)

    neg1_buf = np.empty(max_nnz, dtype=np.float64)
    pos1_buf = np.empty(max_nnz, dtype=np.float64)
    bin_buf_len = max_bin_offset if need_all_bin_medians else max_nnz
    bin_neg_buf = np.empty(bin_buf_len, dtype=np.float64)
    bin_pos_buf = np.empty(bin_buf_len, dtype=np.float64)
    bin_neg_cnt = np.empty(n_bins, dtype=np.int64)
    bin_pos_cnt = np.empty(n_bins, dtype=np.int64)
    bin_sums = np.empty(n_bins, dtype=np.float64)
    binned_stats = np.empty(n_bins, dtype=np.float64)
    seen_col = np.full(n_cells, -1, dtype=np.int32)

    for c_idx in range(worker_id, n_chunks, n_workers):
        g_start = c_idx * chunk_size
        g_end = g_start + chunk_size
        if g_end > n_genes:
            g_end = n_genes

        for g in range(g_start, g_end):
            start = int(indptr[g])
            end = int(indptr[g + 1])
            nnz = end - start

            # Fast all-zero column short-circuit
            if nnz == 0:
                tie_all = float(n_cells) * (float(n_cells) * float(n_cells) - 1.0)
                for k in range(n_archetypes):
                    out_idx = k * n_genes + g
                    n0 = int(bin_counts[k, 0])
                    n1 = n_cells - n0
                    out_mean0[out_idx] = 0.0
                    out_mean1[out_idx] = 0.0
                    out_median0[out_idx] = 0.0
                    out_median1[out_idx] = 0.0
                    out_mean_diff[out_idx] = 0.0
                    out_median_diff[out_idx] = 0.0
                    out_max_bin0[out_idx] = False if require_max_in_bin0 else True
                    if use_wilcox:
                        r0_zero = float(n0) * 0.5 * float(n_cells + 1)
                        st, pv = _mwu_asymptotic_stat_pval(r0_zero, n0, n1, tie_all, alt_code)
                        out_stat[out_idx] = st
                        out_pval_or_df[out_idx] = pv
                    else:
                        out_stat[out_idx] = np.nan
                        out_pval_or_df[out_idx] = 1.0
                continue

            # Guard buffer capacity, row bounds, duplicate row entries, and any non-finite values (NaN / +-Inf)
            needs_fallback = nnz < 0 or nnz > n_cells
            if not needs_fallback:
                for p in range(nnz):
                    v_chk = float(data[start + p])
                    r_chk = int(indices[start + p])
                    if (not math.isfinite(v_chk)) or r_chk < 0 or r_chk >= n_cells or seen_col[r_chk] == g:
                        needs_fallback = True
                        break
                    seen_col[r_chk] = g
            if needs_fallback:
                nan_genes[g] = 1
                for k in range(n_archetypes):
                    out_idx = k * n_genes + g
                    out_stat[out_idx] = 0.0
                    out_pval_or_df[out_idx] = 1.0
                    out_mean_diff[out_idx] = np.nan
                    out_median_diff[out_idx] = np.nan
                    out_mean0[out_idx] = np.nan
                    out_mean1[out_idx] = np.nan
                    out_median0[out_idx] = np.nan
                    out_median1[out_idx] = np.nan
                    out_max_bin0[out_idx] = False
                continue

            col_slice = data[start:end]
            order = np.argsort(col_slice)
            n_neg_tot = 0
            n_exp0_tot = 0
            for t in range(nnz):
                p = start + int(order[t])
                v = float(data[p])
                sorted_vals[t] = v
                sorted_rows[t] = int(indices[p])
                if v < 0.0:
                    n_neg_tot += 1
                elif v == 0.0:
                    n_exp0_tot += 1

            n_imp0 = n_cells - nnz
            t0 = n_imp0 + n_exp0_tot
            r_zero = float(n_neg_tot) + 0.5 * float(t0 + 1)
            tie_term = float(t0) * (float(t0) * float(t0) - 1.0) if t0 > 1 else 0.0

            if use_wilcox:
                # Negative tie runs: positions 0 .. n_neg_tot - 1
                t = 0
                while t < n_neg_tot:
                    v = sorted_vals[t]
                    t_end = t + 1
                    while t_end < n_neg_tot and sorted_vals[t_end] == v:
                        t_end += 1
                    run_len = t_end - t
                    if run_len > 1:
                        rl_f = float(run_len)
                        tie_term += rl_f * (rl_f * rl_f - 1.0)
                    mid_r = 0.5 * float(t + t_end - 1) + 1.0
                    dr = mid_r - r_zero
                    for q in range(t, t_end):
                        delta_ranks[q] = dr
                    t = t_end

                # Explicit zero tie runs: delta_rank == 0
                for q in range(n_neg_tot, n_neg_tot + n_exp0_tot):
                    delta_ranks[q] = 0.0

                # Positive tie runs: shifted by n_imp0 implicit zeros
                t = n_neg_tot + n_exp0_tot
                while t < nnz:
                    v = sorted_vals[t]
                    t_end = t + 1
                    while t_end < nnz and sorted_vals[t_end] == v:
                        t_end += 1
                    run_len = t_end - t
                    if run_len > 1:
                        rl_f = float(run_len)
                        tie_term += rl_f * (rl_f * rl_f - 1.0)
                    mid_r = 0.5 * float(t + t_end - 1) + float(n_imp0) + 1.0
                    dr = mid_r - r_zero
                    for q in range(t, t_end):
                        delta_ranks[q] = dr
                    t = t_end

            for k in range(n_archetypes):
                out_idx = k * n_genes + g
                n0 = int(bin_counts[k, 0])
                n1 = n_cells - n0

                for b in range(n_bins):
                    bin_sums[b] = 0.0
                    bin_neg_cnt[b] = 0
                    bin_pos_cnt[b] = 0

                neg1_cnt = 0
                pos1_cnt = 0
                sum1 = 0.0
                delta_r0 = 0.0

                for t in range(nnz):
                    v = sorted_vals[t]
                    if v == 0.0:
                        continue
                    row = sorted_rows[t]
                    b = int(bin_ids[k, row])
                    bin_sums[b] += v
                    if b == 0:
                        if use_wilcox:
                            delta_r0 += delta_ranks[t]
                        if v < 0.0:
                            bin_neg_buf[bin_neg_cnt[0]] = v
                            bin_neg_cnt[0] += 1
                        else:
                            bin_pos_buf[bin_pos_cnt[0]] = v
                            bin_pos_cnt[0] += 1
                    else:
                        sum1 += v
                        if v < 0.0:
                            neg1_buf[neg1_cnt] = v
                            neg1_cnt += 1
                            if need_all_bin_medians:
                                off = bin_offsets[k, b] + bin_neg_cnt[b]
                                bin_neg_buf[off] = v
                                bin_neg_cnt[b] += 1
                        else:
                            pos1_buf[pos1_cnt] = v
                            pos1_cnt += 1
                            if need_all_bin_medians:
                                off = bin_offsets[k, b] + bin_pos_cnt[b]
                                bin_pos_buf[off] = v
                                bin_pos_cnt[b] += 1

                sum0 = bin_sums[0]
                neg0_cnt = int(bin_neg_cnt[0])
                pos0_cnt = int(bin_pos_cnt[0])
                mean0 = sum0 / float(n0)
                mean1 = sum1 / float(n1)
                med0 = _sparse_median_slice(bin_neg_buf, 0, neg0_cnt, bin_pos_buf, 0, pos0_cnt, n0)
                med1 = _sparse_median_slice(neg1_buf, 0, neg1_cnt, pos1_buf, 0, pos1_cnt, n1)

                out_mean0[out_idx] = mean0
                out_mean1[out_idx] = mean1
                out_median0[out_idx] = med0
                out_median1[out_idx] = med1
                out_mean_diff[out_idx] = mean0 - mean1
                out_median_diff[out_idx] = med0 - med1

                if require_max_in_bin0:
                    if use_median_bin_stat:
                        binned_stats[0] = med0
                        for b in range(1, n_bins):
                            cnt_b = int(bin_counts[k, b])
                            if cnt_b > 0:
                                off_b = int(bin_offsets[k, b])
                                binned_stats[b] = _sparse_median_slice(
                                    bin_neg_buf,
                                    off_b,
                                    int(bin_neg_cnt[b]),
                                    bin_pos_buf,
                                    off_b,
                                    int(bin_pos_cnt[b]),
                                    cnt_b,
                                )
                            else:
                                binned_stats[b] = -np.inf
                    else:
                        binned_stats[0] = mean0
                        for b in range(1, n_bins):
                            cnt_b = int(bin_counts[k, b])
                            binned_stats[b] = (bin_sums[b] / float(cnt_b)) if cnt_b > 0 else -np.inf
                    out_max_bin0[out_idx] = _unique_max_is_bin0(binned_stats, n_bins)

                if use_wilcox:
                    r0_sum = float(n0) * r_zero + delta_r0
                    st, pv = _mwu_asymptotic_stat_pval(r0_sum, n0, n1, tie_term, alt_code)
                    out_stat[out_idx] = st
                    out_pval_or_df[out_idx] = pv
                else:
                    ssd0 = float(n0 - neg0_cnt - pos0_cnt) * (mean0 * mean0)
                    for q in range(neg0_cnt):
                        d0 = bin_neg_buf[q] - mean0
                        ssd0 += d0 * d0
                    for q in range(pos0_cnt):
                        d0 = bin_pos_buf[q] - mean0
                        ssd0 += d0 * d0

                    ssd1 = float(n1 - neg1_cnt - pos1_cnt) * (mean1 * mean1)
                    for q in range(neg1_cnt):
                        d1 = neg1_buf[q] - mean1
                        ssd1 += d1 * d1
                    for q in range(pos1_cnt):
                        d1 = pos1_buf[q] - mean1
                        ssd1 += d1 * d1

                    t_stat, df_val = _welch_t_stat_df(mean0, ssd0, n0, mean1, ssd1, n1)
                    out_stat[out_idx] = t_stat
                    out_pval_or_df[out_idx] = df_val


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _compute_gene_enrichment_csc_serial_jit(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    n_cells: int,
    bin_ids: np.ndarray,
    bin_counts: np.ndarray,
    use_wilcox: bool,
    alt_code: int,
    require_max_in_bin0: bool,
    use_median_bin_stat: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Serial CSC sparse quantile gene enrichment kernel (isolated Numba disk cache index)."""
    n_archetypes = bin_ids.shape[0]
    n_genes = indptr.shape[0] - 1
    n_out = n_archetypes * n_genes

    out_stat = np.empty(n_out, dtype=np.float64)
    out_pval_or_df = np.empty(n_out, dtype=np.float64)
    out_mean_diff = np.empty(n_out, dtype=np.float64)
    out_median_diff = np.empty(n_out, dtype=np.float64)
    out_mean0 = np.empty(n_out, dtype=np.float64)
    out_mean1 = np.empty(n_out, dtype=np.float64)
    out_median0 = np.empty(n_out, dtype=np.float64)
    out_median1 = np.empty(n_out, dtype=np.float64)
    out_max_bin0 = np.ones(n_out, dtype=np.bool_)
    nan_genes = np.zeros(n_genes, dtype=np.uint8)

    if n_genes > 0:
        bin_offsets = _compute_bin_offsets(bin_counts)
        _csc_enrichment_worker(
            data,
            indices,
            indptr,
            n_cells,
            bin_ids,
            bin_counts,
            bin_offsets,
            use_wilcox,
            alt_code,
            require_max_in_bin0,
            use_median_bin_stat,
            0,
            1,
            n_genes,
            out_stat,
            out_pval_or_df,
            out_mean_diff,
            out_median_diff,
            out_mean0,
            out_mean1,
            out_median0,
            out_median1,
            out_max_bin0,
            nan_genes,
        )

    return (
        out_stat,
        out_pval_or_df,
        out_mean_diff,
        out_median_diff,
        out_mean0,
        out_mean1,
        out_median0,
        out_median1,
        out_max_bin0,
        nan_genes,
    )


@jit(nopython=True, parallel=_NUMBA_PARALLEL, cache=True, nogil=True)  # pragma: no cover
def _compute_gene_enrichment_csc_parallel_jit(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    n_cells: int,
    bin_ids: np.ndarray,
    bin_counts: np.ndarray,
    use_wilcox: bool,
    alt_code: int,
    require_max_in_bin0: bool,
    use_median_bin_stat: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Parallel CSC sparse quantile gene enrichment kernel over cyclic 64-gene chunks."""
    n_archetypes = bin_ids.shape[0]
    n_genes = indptr.shape[0] - 1
    n_out = n_archetypes * n_genes

    out_stat = np.empty(n_out, dtype=np.float64)
    out_pval_or_df = np.empty(n_out, dtype=np.float64)
    out_mean_diff = np.empty(n_out, dtype=np.float64)
    out_median_diff = np.empty(n_out, dtype=np.float64)
    out_mean0 = np.empty(n_out, dtype=np.float64)
    out_mean1 = np.empty(n_out, dtype=np.float64)
    out_median0 = np.empty(n_out, dtype=np.float64)
    out_median1 = np.empty(n_out, dtype=np.float64)
    out_max_bin0 = np.ones(n_out, dtype=np.bool_)
    nan_genes = np.zeros(n_genes, dtype=np.uint8)

    if n_genes > 0:
        bin_offsets = _compute_bin_offsets(bin_counts)
        chunk_size = _ENRICHMENT_GENE_CHUNK_SIZE
        n_chunks = (n_genes + chunk_size - 1) // chunk_size
        n_workers = _ENRICHMENT_MAX_VIRTUAL_WORKERS if n_chunks >= _ENRICHMENT_MAX_VIRTUAL_WORKERS else n_chunks
        for w in prange(n_workers):
            _csc_enrichment_worker(
                data,
                indices,
                indptr,
                n_cells,
                bin_ids,
                bin_counts,
                bin_offsets,
                use_wilcox,
                alt_code,
                require_max_in_bin0,
                use_median_bin_stat,
                w,
                n_workers,
                chunk_size,
                out_stat,
                out_pval_or_df,
                out_mean_diff,
                out_median_diff,
                out_mean0,
                out_mean1,
                out_median0,
                out_median1,
                out_max_bin0,
                nan_genes,
            )

    return (
        out_stat,
        out_pval_or_df,
        out_mean_diff,
        out_median_diff,
        out_mean0,
        out_mean1,
        out_median0,
        out_median1,
        out_max_bin0,
        nan_genes,
    )


def _compute_gene_enrichment_csc_jit(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    n_cells: int,
    bin_ids: np.ndarray,
    bin_counts: np.ndarray,
    use_wilcox: bool,
    alt_code: int,
    require_max_in_bin0: bool,
    use_median_bin_stat: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute all per-(archetype, gene) statistics directly on CSC sparse columns without densification."""
    n_genes = int(indptr.shape[0] - 1)
    n_work = max(int(indptr[n_genes]) - int(indptr[0]), 0) if n_genes > 0 else 0
    if n_genes > 1 and _can_use_numba_parallel(n_work, min_work=_ENRICHMENT_PARALLEL_MIN_WORK):
        with _capped_threadpool_limits(4):
            if _can_use_numba_parallel(n_work, min_work=_ENRICHMENT_PARALLEL_MIN_WORK):
                return _compute_gene_enrichment_csc_parallel_jit(
                    data=data,
                    indices=indices,
                    indptr=indptr,
                    n_cells=n_cells,
                    bin_ids=bin_ids,
                    bin_counts=bin_counts,
                    use_wilcox=use_wilcox,
                    alt_code=alt_code,
                    require_max_in_bin0=require_max_in_bin0,
                    use_median_bin_stat=use_median_bin_stat,
                )
    return _compute_gene_enrichment_csc_serial_jit(
        data=data,
        indices=indices,
        indptr=indptr,
        n_cells=n_cells,
        bin_ids=bin_ids,
        bin_counts=bin_counts,
        use_wilcox=use_wilcox,
        alt_code=alt_code,
        require_max_in_bin0=require_max_in_bin0,
        use_median_bin_stat=use_median_bin_stat,
    )


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _sorted_median_slice(buf: np.ndarray, offset: int, length: int) -> float:
    mid = length // 2
    if (length & 1) == 1:
        return float(buf[offset + mid])
    return 0.5 * (float(buf[offset + mid - 1]) + float(buf[offset + mid]))


@jit(nopython=True, nogil=True)  # pragma: no cover
def _dense_enrichment_worker(
    expr_f: np.ndarray,
    bin_ids: np.ndarray,
    bin_counts: np.ndarray,
    bin_offsets: np.ndarray,
    use_wilcox: bool,
    alt_code: int,
    require_max_in_bin0: bool,
    use_median_bin_stat: bool,
    worker_id: int,
    n_workers: int,
    chunk_size: int,
    out_stat: np.ndarray,
    out_pval_or_df: np.ndarray,
    out_mean_diff: np.ndarray,
    out_median_diff: np.ndarray,
    out_mean0: np.ndarray,
    out_mean1: np.ndarray,
    out_median0: np.ndarray,
    out_median1: np.ndarray,
    out_max_bin0: np.ndarray,
    nan_genes: np.ndarray,
) -> None:
    """Evaluate cyclic 64-gene chunks of Fortran-ordered dense columns using worker-local scratch buffers."""
    n_cells, n_genes = expr_f.shape
    n_archetypes = bin_ids.shape[0]
    n_bins = bin_counts.shape[1]
    n_chunks = (n_genes + chunk_size - 1) // chunk_size
    need_all_bin_medians = require_max_in_bin0 and use_median_bin_stat

    max_bin_offset = n_cells
    if need_all_bin_medians:
        for k in range(n_archetypes):
            if int(bin_offsets[k, n_bins]) > max_bin_offset:
                max_bin_offset = int(bin_offsets[k, n_bins])

    sorted_vals = np.empty(n_cells, dtype=np.float64)
    sorted_rows = np.empty(n_cells, dtype=np.int32)
    sorted_ranks = np.empty(n_cells if use_wilcox else 1, dtype=np.float64)
    rest_buf = np.empty(n_cells, dtype=np.float64)
    bin_buf = np.empty(max_bin_offset, dtype=np.float64)
    bin_fill = np.empty(n_bins, dtype=np.int64)
    bin_sums = np.empty(n_bins, dtype=np.float64)
    binned_stats = np.empty(n_bins, dtype=np.float64)

    for c_idx in range(worker_id, n_chunks, n_workers):
        g_start = c_idx * chunk_size
        g_end = g_start + chunk_size
        if g_end > n_genes:
            g_end = n_genes

        for g in range(g_start, g_end):
            col = expr_f[:, g]
            has_nonfinite = False
            for i in range(n_cells):
                if not math.isfinite(float(col[i])):
                    has_nonfinite = True
                    break
            if has_nonfinite:
                nan_genes[g] = 1
                for k in range(n_archetypes):
                    out_idx = k * n_genes + g
                    out_stat[out_idx] = 0.0
                    out_pval_or_df[out_idx] = 1.0
                    out_mean_diff[out_idx] = np.nan
                    out_median_diff[out_idx] = np.nan
                    out_mean0[out_idx] = np.nan
                    out_mean1[out_idx] = np.nan
                    out_median0[out_idx] = np.nan
                    out_median1[out_idx] = np.nan
                    out_max_bin0[out_idx] = False
                continue

            order = np.argsort(col)
            for t in range(n_cells):
                idx = int(order[t])
                sorted_rows[t] = idx
                sorted_vals[t] = float(col[idx])

            tie_term = 0.0
            if use_wilcox:
                t = 0
                while t < n_cells:
                    v = sorted_vals[t]
                    t_end = t + 1
                    while t_end < n_cells and sorted_vals[t_end] == v:
                        t_end += 1
                    run_len = t_end - t
                    if run_len > 1:
                        rl_f = float(run_len)
                        tie_term += rl_f * (rl_f * rl_f - 1.0)
                    mid_r = 0.5 * float(t + t_end - 1) + 1.0
                    for q in range(t, t_end):
                        sorted_ranks[q] = mid_r
                    t = t_end

            for k in range(n_archetypes):
                out_idx = k * n_genes + g
                n0 = int(bin_counts[k, 0])
                n1 = n_cells - n0

                for b in range(n_bins):
                    bin_sums[b] = 0.0
                    bin_fill[b] = 0

                rest_cnt = 0
                sum1 = 0.0
                r0_sum = 0.0

                for t in range(n_cells):
                    v = sorted_vals[t]
                    row = sorted_rows[t]
                    b = int(bin_ids[k, row])
                    bin_sums[b] += v
                    if b == 0:
                        if use_wilcox:
                            r0_sum += sorted_ranks[t]
                        bin_buf[bin_fill[0]] = v
                        bin_fill[0] += 1
                    else:
                        sum1 += v
                        rest_buf[rest_cnt] = v
                        rest_cnt += 1
                        if need_all_bin_medians:
                            bin_buf[bin_offsets[k, b] + bin_fill[b]] = v
                            bin_fill[b] += 1

                sum0 = bin_sums[0]
                mean0 = sum0 / float(n0)
                mean1 = sum1 / float(n1)
                med0 = _sorted_median_slice(bin_buf, 0, n0)
                med1 = _sorted_median_slice(rest_buf, 0, n1)

                out_mean0[out_idx] = mean0
                out_mean1[out_idx] = mean1
                out_median0[out_idx] = med0
                out_median1[out_idx] = med1
                out_mean_diff[out_idx] = mean0 - mean1
                out_median_diff[out_idx] = med0 - med1

                if require_max_in_bin0:
                    if use_median_bin_stat:
                        binned_stats[0] = med0
                        for b in range(1, n_bins):
                            cnt_b = int(bin_counts[k, b])
                            if cnt_b > 0:
                                binned_stats[b] = _sorted_median_slice(bin_buf, int(bin_offsets[k, b]), cnt_b)
                            else:
                                binned_stats[b] = -np.inf
                    else:
                        binned_stats[0] = mean0
                        for b in range(1, n_bins):
                            cnt_b = int(bin_counts[k, b])
                            binned_stats[b] = (bin_sums[b] / float(cnt_b)) if cnt_b > 0 else -np.inf
                    out_max_bin0[out_idx] = _unique_max_is_bin0(binned_stats, n_bins)

                if use_wilcox:
                    st, pv = _mwu_asymptotic_stat_pval(r0_sum, n0, n1, tie_term, alt_code)
                    out_stat[out_idx] = st
                    out_pval_or_df[out_idx] = pv
                else:
                    ssd0 = 0.0
                    for q in range(n0):
                        d0 = bin_buf[q] - mean0
                        ssd0 += d0 * d0
                    ssd1 = 0.0
                    for q in range(n1):
                        d1 = rest_buf[q] - mean1
                        ssd1 += d1 * d1
                    t_stat, df_val = _welch_t_stat_df(mean0, ssd0, n0, mean1, ssd1, n1)
                    out_stat[out_idx] = t_stat
                    out_pval_or_df[out_idx] = df_val


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _compute_gene_enrichment_dense_serial_jit(
    expr_f: np.ndarray,
    bin_ids: np.ndarray,
    bin_counts: np.ndarray,
    use_wilcox: bool,
    alt_code: int,
    require_max_in_bin0: bool,
    use_median_bin_stat: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Serial dense Fortran-ordered quantile gene enrichment kernel (isolated Numba disk cache index)."""
    _, n_genes = expr_f.shape
    n_archetypes = bin_ids.shape[0]
    n_out = n_archetypes * n_genes

    out_stat = np.empty(n_out, dtype=np.float64)
    out_pval_or_df = np.empty(n_out, dtype=np.float64)
    out_mean_diff = np.empty(n_out, dtype=np.float64)
    out_median_diff = np.empty(n_out, dtype=np.float64)
    out_mean0 = np.empty(n_out, dtype=np.float64)
    out_mean1 = np.empty(n_out, dtype=np.float64)
    out_median0 = np.empty(n_out, dtype=np.float64)
    out_median1 = np.empty(n_out, dtype=np.float64)
    out_max_bin0 = np.ones(n_out, dtype=np.bool_)
    nan_genes = np.zeros(n_genes, dtype=np.uint8)

    if n_genes > 0:
        bin_offsets = _compute_bin_offsets(bin_counts)
        _dense_enrichment_worker(
            expr_f,
            bin_ids,
            bin_counts,
            bin_offsets,
            use_wilcox,
            alt_code,
            require_max_in_bin0,
            use_median_bin_stat,
            0,
            1,
            n_genes,
            out_stat,
            out_pval_or_df,
            out_mean_diff,
            out_median_diff,
            out_mean0,
            out_mean1,
            out_median0,
            out_median1,
            out_max_bin0,
            nan_genes,
        )

    return (
        out_stat,
        out_pval_or_df,
        out_mean_diff,
        out_median_diff,
        out_mean0,
        out_mean1,
        out_median0,
        out_median1,
        out_max_bin0,
        nan_genes,
    )


@jit(nopython=True, parallel=_NUMBA_PARALLEL, cache=True, nogil=True)  # pragma: no cover
def _compute_gene_enrichment_dense_parallel_jit(
    expr_f: np.ndarray,
    bin_ids: np.ndarray,
    bin_counts: np.ndarray,
    use_wilcox: bool,
    alt_code: int,
    require_max_in_bin0: bool,
    use_median_bin_stat: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Parallel dense Fortran-ordered quantile gene enrichment kernel over cyclic 64-gene chunks."""
    _, n_genes = expr_f.shape
    n_archetypes = bin_ids.shape[0]
    n_out = n_archetypes * n_genes

    out_stat = np.empty(n_out, dtype=np.float64)
    out_pval_or_df = np.empty(n_out, dtype=np.float64)
    out_mean_diff = np.empty(n_out, dtype=np.float64)
    out_median_diff = np.empty(n_out, dtype=np.float64)
    out_mean0 = np.empty(n_out, dtype=np.float64)
    out_mean1 = np.empty(n_out, dtype=np.float64)
    out_median0 = np.empty(n_out, dtype=np.float64)
    out_median1 = np.empty(n_out, dtype=np.float64)
    out_max_bin0 = np.ones(n_out, dtype=np.bool_)
    nan_genes = np.zeros(n_genes, dtype=np.uint8)

    if n_genes > 0:
        bin_offsets = _compute_bin_offsets(bin_counts)
        chunk_size = _ENRICHMENT_GENE_CHUNK_SIZE
        n_chunks = (n_genes + chunk_size - 1) // chunk_size
        n_workers = _ENRICHMENT_MAX_VIRTUAL_WORKERS if n_chunks >= _ENRICHMENT_MAX_VIRTUAL_WORKERS else n_chunks
        for w in prange(n_workers):
            _dense_enrichment_worker(
                expr_f,
                bin_ids,
                bin_counts,
                bin_offsets,
                use_wilcox,
                alt_code,
                require_max_in_bin0,
                use_median_bin_stat,
                w,
                n_workers,
                chunk_size,
                out_stat,
                out_pval_or_df,
                out_mean_diff,
                out_median_diff,
                out_mean0,
                out_mean1,
                out_median0,
                out_median1,
                out_max_bin0,
                nan_genes,
            )

    return (
        out_stat,
        out_pval_or_df,
        out_mean_diff,
        out_median_diff,
        out_mean0,
        out_mean1,
        out_median0,
        out_median1,
        out_max_bin0,
        nan_genes,
    )


def _compute_gene_enrichment_dense_jit(
    expr_f: np.ndarray,
    bin_ids: np.ndarray,
    bin_counts: np.ndarray,
    use_wilcox: bool,
    alt_code: int,
    require_max_in_bin0: bool,
    use_median_bin_stat: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute all per-(archetype, gene) statistics on Fortran-ordered dense array with one sort per gene."""
    n_cells, n_genes = expr_f.shape
    n_work = int(n_cells) * int(n_genes)
    if n_genes > 1 and _can_use_numba_parallel(n_work, min_work=_ENRICHMENT_PARALLEL_MIN_WORK):
        with _capped_threadpool_limits(4):
            if _can_use_numba_parallel(n_work, min_work=_ENRICHMENT_PARALLEL_MIN_WORK):
                return _compute_gene_enrichment_dense_parallel_jit(
                    expr_f=expr_f,
                    bin_ids=bin_ids,
                    bin_counts=bin_counts,
                    use_wilcox=use_wilcox,
                    alt_code=alt_code,
                    require_max_in_bin0=require_max_in_bin0,
                    use_median_bin_stat=use_median_bin_stat,
                )
    return _compute_gene_enrichment_dense_serial_jit(
        expr_f=expr_f,
        bin_ids=bin_ids,
        bin_counts=bin_counts,
        use_wilcox=use_wilcox,
        alt_code=alt_code,
        require_max_in_bin0=require_max_in_bin0,
        use_median_bin_stat=use_median_bin_stat,
    )
