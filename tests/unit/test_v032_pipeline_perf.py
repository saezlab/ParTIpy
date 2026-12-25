from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import anndata
import numba
import numpy as np
import pandas as pd
import partipy as pt
import pytest
import scipy.sparse as sp
from partipy import _threading, arch
from partipy._enrichment_jit import (
    _compute_gene_enrichment_csc_jit,
    _compute_gene_enrichment_csc_parallel_jit,
    _compute_gene_enrichment_csc_serial_jit,
    _compute_gene_enrichment_dense_jit,
    _compute_gene_enrichment_dense_parallel_jit,
    _compute_gene_enrichment_dense_serial_jit,
)
from partipy._optim import active_set
from partipy._threading import (
    _NUMBA_PARALLEL,
    _can_use_numba_parallel,
    _capped_threadpool_limits,
    _python_thread_count,
    _resolve_n_jobs,
)
from partipy._threading import _available_cpu_count as _available_cpus
from partipy.decomposition import (
    _shuffle_columns_parallel,
    _shuffle_columns_serial,
)
from partipy.enrichment import compute_quantile_based_gene_enrichment
from partipy.initialize import _init_A
from partipy.simulate import simulate_archetypes
from scipy.stats import chisquare
from threadpoolctl import threadpool_info, threadpool_limits


@pytest.mark.github_actions
def test_v032_numba_cache_isolation_enrichment_and_shuffle() -> None:
    pairs: tuple[tuple[Any, Any], ...] = (
        (_compute_gene_enrichment_csc_serial_jit, _compute_gene_enrichment_csc_parallel_jit),
        (_compute_gene_enrichment_dense_serial_jit, _compute_gene_enrichment_dense_parallel_jit),
        (_shuffle_columns_serial, _shuffle_columns_parallel),
    )
    for ser_fn, par_fn in pairs:
        assert ser_fn._cache._cache_file._index_name != par_fn._cache._cache_file._index_name
        assert not ser_fn.targetoptions.get("parallel", False)
        assert par_fn.targetoptions.get("parallel", False) == _NUMBA_PARALLEL


@pytest.mark.github_actions
@pytest.mark.parametrize("use_wilcox", [True, False])
@pytest.mark.parametrize("alt_code", [0, 1, 2])
@pytest.mark.parametrize("use_median_bin_stat", [False, True])
def test_v032_enrichment_kernels_bit_exact_serial_vs_parallel(
    use_wilcox: bool,
    alt_code: int,
    use_median_bin_stat: bool,
) -> None:
    rng = np.random.default_rng(2026032)
    # 600 * 560 = 336,000 (~210,000 CSC nonzeros >= 200,000; 9 chunks of 64 genes, partial tail chunk)
    n_cells, n_genes, n_archetypes, n_bins = 600, 560, 4, 10

    bin_ids = np.empty((n_archetypes, n_cells), dtype=np.int32)
    bin_counts = np.empty((n_archetypes, n_bins), dtype=np.int64)
    for k in range(n_archetypes):
        perm = rng.permutation(n_cells)
        bid = np.minimum((perm * n_bins) // n_cells, n_bins - 1).astype(np.int32)
        bin_ids[k] = bid
        bin_counts[k] = np.bincount(bid, minlength=n_bins)[:n_bins]

    # Dense matrix with ties, zeros, negative values, all-zero column, constant column, NaN, and +-Inf
    expr = rng.choice([-2.5, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 5.5], size=(n_cells, n_genes)).astype(np.float64)
    expr[:, 0] = 0.0
    expr[:, 1] = 3.25
    expr[4, 7] = np.nan
    expr[9, 71] = np.inf
    expr[12, 205] = -np.inf
    expr_f = np.asfortranarray(expr)

    res_dense_ser = _compute_gene_enrichment_dense_serial_jit(
        expr_f, bin_ids, bin_counts, use_wilcox, alt_code, True, use_median_bin_stat
    )
    with _capped_threadpool_limits(4):
        res_dense_par = _compute_gene_enrichment_dense_parallel_jit(
            expr_f, bin_ids, bin_counts, use_wilcox, alt_code, True, use_median_bin_stat
        )
        res_dense_disp = _compute_gene_enrichment_dense_jit(
            expr_f, bin_ids, bin_counts, use_wilcox, alt_code, True, use_median_bin_stat
        )
    for a_ser, a_par, a_disp in zip(res_dense_ser, res_dense_par, res_dense_disp, strict=True):
        np.testing.assert_array_equal(a_ser, a_par)
        np.testing.assert_array_equal(a_ser, a_disp)

    # CSC sparse matrix including explicit stored 0.0, NaN/+-Inf columns, and non-canonical duplicate row index
    csc = sp.csc_matrix(expr)
    csc_data = np.ascontiguousarray(csc.data, dtype=np.float64)
    csc_indices = np.ascontiguousarray(csc.indices, dtype=np.int32)
    csc_indptr = np.ascontiguousarray(csc.indptr, dtype=np.int64)
    # Inject an explicit stored 0.0 in column 2
    col2_start, col2_end = int(csc_indptr[2]), int(csc_indptr[3])
    if col2_end > col2_start:
        csc_data[col2_start] = 0.0
    # Inject duplicate row index in column 130 to exercise fallback detection across chunks
    col130_start, col130_end = int(csc_indptr[130]), int(csc_indptr[131])
    if col130_end - col130_start >= 2:
        csc_indices[col130_start + 1] = csc_indices[col130_start]

    res_csc_ser = _compute_gene_enrichment_csc_serial_jit(
        csc_data,
        csc_indices,
        csc_indptr,
        n_cells,
        bin_ids,
        bin_counts,
        use_wilcox,
        alt_code,
        True,
        use_median_bin_stat,
    )
    with _capped_threadpool_limits(4):
        res_csc_par = _compute_gene_enrichment_csc_parallel_jit(
            csc_data,
            csc_indices,
            csc_indptr,
            n_cells,
            bin_ids,
            bin_counts,
            use_wilcox,
            alt_code,
            True,
            use_median_bin_stat,
        )
        res_csc_disp = _compute_gene_enrichment_csc_jit(
            csc_data,
            csc_indices,
            csc_indptr,
            n_cells,
            bin_ids,
            bin_counts,
            use_wilcox,
            alt_code,
            True,
            use_median_bin_stat,
        )
    assert res_csc_ser[-1][7] == 1 and res_csc_ser[-1][71] == 1 and res_csc_ser[-1][130] == 1
    for a_ser, a_par, a_disp in zip(res_csc_ser, res_csc_par, res_csc_disp, strict=True):
        np.testing.assert_array_equal(a_ser, a_par)
        np.testing.assert_array_equal(a_ser, a_disp)


@pytest.mark.github_actions
def test_v032_enrichment_end_to_end_1thread_vs_4thread_and_zero_gene_edges() -> None:
    rng = np.random.default_rng(32)
    n_cells, n_genes, n_pcs, k = 800, 600, 3, 3
    X_pca, _, _ = simulate_archetypes(n_samples=n_cells, n_archetypes=k, n_dimensions=n_pcs, noise_std=0.05, seed=32)
    expr_dense = rng.choice([0.0, 0.0, 0.0, -1.0, 1.5, 3.0], size=(n_cells, n_genes)).astype(np.float64)
    expr_dense[:, 0] = 0.0
    expr_dense[5, 11] = np.nan

    adata_dense = anndata.AnnData(X=expr_dense.copy(), obsm={"X_pca": X_pca.copy()})
    adata_dense.var_names = [f"g_{i}" for i in range(n_genes)]
    pt.set_obsm(adata_dense, "X_pca", n_pcs)
    pt.compute_archetypes(adata_dense, n_archetypes=k, n_restarts=1, n_jobs=1, seed=32)

    adata_sparse = adata_dense.copy()
    adata_sparse.X = sp.csr_matrix(expr_dense)

    nb_before = int(numba.get_num_threads())
    blas_before = [(i.get("filepath"), int(i.get("num_threads", 1))) for i in threadpool_info()]

    for test_kind in ("wilcox", "ttest"):
        for ad in (adata_dense, adata_sparse):
            with threadpool_limits(limits=1):
                df_1t = compute_quantile_based_gene_enrichment(ad, test=test_kind)  # type: ignore[arg-type]
            with _capped_threadpool_limits(4):
                df_4t = compute_quantile_based_gene_enrichment(ad, test=test_kind)  # type: ignore[arg-type]
            pd.testing.assert_frame_equal(df_1t, df_4t, check_exact=True)

    assert int(numba.get_num_threads()) == nb_before
    assert [(i.get("filepath"), int(i.get("num_threads", 1))) for i in threadpool_info()] == blas_before

    # Zero-gene direct kernel safety
    empty_f = np.asfortranarray(np.empty((20, 0), dtype=np.float64))
    bid_small = np.tile(np.arange(20, dtype=np.int32) % 2, (2, 1))
    bcnt_small = np.full((2, 2), 10, dtype=np.int64)
    out_empty_d = _compute_gene_enrichment_dense_parallel_jit(empty_f, bid_small, bcnt_small, True, 0, True, False)
    assert out_empty_d[0].shape == (0,) and out_empty_d[-1].shape == (0,)
    out_empty_c = _compute_gene_enrichment_csc_parallel_jit(
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.int32),
        np.zeros(1, dtype=np.int64),
        20,
        bid_small,
        bcnt_small,
        True,
        0,
        True,
        False,
    )
    assert out_empty_c[0].shape == (0,) and out_empty_c[-1].shape == (0,)


@pytest.mark.github_actions
def test_v032_shuffle_columns_uniformity_independence_and_bit_parity() -> None:
    rng = np.random.default_rng(77)
    for dtype in (np.float32, np.float64):
        X_src = np.asfortranarray(rng.standard_normal((520, 410)).astype(dtype))
        X_orig = X_src.copy()
        Y_ser = np.empty_like(X_src)
        Y_par = np.empty_like(X_src)
        _shuffle_columns_serial(X_src, Y_ser, np.uint64(987654321))
        with _capped_threadpool_limits(4):
            _shuffle_columns_parallel(X_src, Y_par, np.uint64(987654321))
        np.testing.assert_array_equal(X_src, X_orig)
        np.testing.assert_array_equal(Y_ser, Y_par)
        np.testing.assert_array_equal(np.sort(Y_ser, axis=0), np.sort(X_src, axis=0))

    # Edge cases: 0 rows and 1 row
    for n_r in (0, 1):
        X_edge = np.asfortranarray(np.arange(n_r * 3, dtype=np.float64).reshape(n_r, 3))
        Y_edge = np.empty_like(X_edge)
        _shuffle_columns_serial(X_edge, Y_edge, np.uint64(1))
        np.testing.assert_array_equal(X_edge, Y_edge)

    # Chi-squared uniformity over all 4! = 24 permutations and cross-column independence
    X4 = np.asfortranarray(np.tile(np.arange(4, dtype=np.float64)[:, None], (1, 3)))
    Y4 = np.empty_like(X4)
    perm_to_id: dict[tuple[int, ...], int] = {}
    counts_col = np.zeros((3, 24), dtype=np.int64)
    joint_01 = np.zeros((24, 24), dtype=np.int64)
    n_trials = 4800
    for s in range(n_trials):
        _shuffle_columns_serial(X4, Y4, np.uint64(10_000 + s))
        ids = []
        for c in range(3):
            key = tuple(int(v) for v in Y4[:, c])
            pid = perm_to_id.setdefault(key, len(perm_to_id))
            counts_col[c, pid] += 1
            ids.append(pid)
        joint_01[ids[0], ids[1]] += 1

    assert len(perm_to_id) == 24
    for c in range(3):
        _, pval = chisquare(counts_col[c])
        assert float(pval) > 0.01
    # Marginal expected count per cell in 24x24 joint table is 4800 / 576 = 8.33
    _, pval_joint = chisquare(joint_01.ravel())
    assert float(pval_joint) > 0.01


@pytest.mark.github_actions
def test_v032_shuffled_pca_resolve_n_jobs_and_solver_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PARTIPY_N_JOBS", raising=False)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)

    avail = _available_cpus()
    assert _resolve_n_jobs(None, 50) == min(avail, 4, 50)
    assert _resolve_n_jobs(None, 2) == min(avail, 2)
    assert _resolve_n_jobs(-1, 50) == min(avail, 50)
    assert _resolve_n_jobs(-2, 50) == min(max(1, avail - 1), 50)
    assert _resolve_n_jobs(-(avail + 10), 50) == 1
    assert _resolve_n_jobs(1, 50) == 1
    assert _resolve_n_jobs(3, 2) == 2

    for bad_jobs in (0, True, False):
        with pytest.raises(ValueError, match="n_jobs"):
            _resolve_n_jobs(bad_jobs, 10)  # type: ignore[arg-type]

    monkeypatch.setenv("PARTIPY_N_JOBS", "2")
    assert _resolve_n_jobs(None, 50) == min(2, avail, 50)
    monkeypatch.setenv("PARTIPY_N_JOBS", "1")
    assert _resolve_n_jobs(None, 50) == 1
    monkeypatch.setenv("PARTIPY_N_JOBS", "-1")
    assert _resolve_n_jobs(None, 50) == min(avail, 50)
    monkeypatch.setenv("PARTIPY_N_JOBS", "invalid")
    with pytest.raises(ValueError, match="PARTIPY_N_JOBS"):
        _resolve_n_jobs(None, 50)
    monkeypatch.delenv("PARTIPY_N_JOBS")

    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    assert _resolve_n_jobs(None, 50) == 1
    assert _resolve_n_jobs(-1, 50) == 1
    monkeypatch.delenv("SLURM_CPUS_PER_TASK")

    # End-to-end parity across default n_jobs=None, n_jobs=1, n_jobs=2, n_jobs=-1, solvers, and copy=False
    X, _, _ = simulate_archetypes(n_samples=260, n_archetypes=4, n_dimensions=25, noise_std=0.03, seed=42)
    adata = anndata.AnnData(X=X.astype(np.float32))
    adata.layers["raw_f64"] = X.astype(np.float64)
    adata.var["keep"] = np.array([i < 20 for i in range(25)], dtype=bool)

    nb_before = int(numba.get_num_threads())
    blas_before = [(i.get("filepath"), int(i.get("num_threads", 1))) for i in threadpool_info()]

    df_default = pt.compute_shuffled_pca(adata, n_components=10, n_shuffle=6, seed=123, save_to_anndata=False)
    df_1 = pt.compute_shuffled_pca(adata, n_components=10, n_shuffle=6, seed=123, n_jobs=1, save_to_anndata=False)
    df_2 = pt.compute_shuffled_pca(adata, n_components=10, n_shuffle=6, seed=123, n_jobs=2, save_to_anndata=False)
    df_all = pt.compute_shuffled_pca(adata, n_components=10, n_shuffle=6, seed=123, n_jobs=-1, save_to_anndata=False)
    assert df_default is not None and df_1 is not None and df_2 is not None and df_all is not None
    assert int(df_default["included"].sum()) == 3
    pd.testing.assert_frame_equal(df_default, df_1, rtol=1e-5, atol=1e-6)
    pd.testing.assert_frame_equal(df_default, df_2, rtol=1e-5, atol=1e-6)
    pd.testing.assert_frame_equal(df_default, df_all, rtol=1e-5, atol=1e-6)

    for solver in ("full", "covariance_eigh", "randomized", "arpack"):
        df_s1 = pt.compute_shuffled_pca(
            adata,
            layer_key="raw_f64",
            mask_var="keep",
            n_components=8,
            n_shuffle=4,
            seed=9,
            n_jobs=1,
            save_to_anndata=False,
            svd_solver=solver,
            copy=False,
        )
        df_s2 = pt.compute_shuffled_pca(
            adata,
            layer_key="raw_f64",
            mask_var="keep",
            n_components=8,
            n_shuffle=4,
            seed=9,
            n_jobs=2,
            save_to_anndata=False,
            svd_solver=solver,
            copy=False,
        )
        assert df_s1 is not None and df_s2 is not None
        pd.testing.assert_frame_equal(df_s1, df_s2, rtol=1e-6, atol=1e-7)

    with pytest.raises(ValueError, match="n_jobs"):
        pt.compute_shuffled_pca(adata, n_components=5, n_shuffle=4, n_jobs=0)

    # Verify float16, longdouble ('g' on macOS arm64 / 80-bit on x86_64), and big-endian float inputs cast to canonical 'd'
    X_small_counts = np.random.default_rng(0).poisson(2.0, size=(80, 18)).astype(np.float64)
    for dt in (np.dtype("f2"), np.dtype(">f4"), np.dtype(">f8"), np.dtype(np.longdouble)):
        ad_dt = anndata.AnnData(X=np.zeros((80, 18), dtype=np.float32))
        ad_dt.layers["custom_dt"] = X_small_counts.astype(dt)
        df_dt = pt.compute_shuffled_pca(
            ad_dt,
            layer_key="custom_dt",
            n_components=3,
            n_shuffle=2,
            n_jobs=1,
            save_to_anndata=False,
            svd_solver="full",
        )
        assert df_dt is not None and df_dt.shape[0] == 3

    assert int(numba.get_num_threads()) == nb_before
    assert [(i.get("filepath"), int(i.get("num_threads", 1))) for i in threadpool_info()] == blas_before


@pytest.mark.github_actions
def test_active_set_python_threads_follow_the_limit_and_keep_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """On macOS, active_set updates A with Python threads. Only the switch depends on the system, so test it everywhere."""
    pools: list[int] = []

    class RecordingPool(ThreadPoolExecutor):
        def __init__(self, max_workers: int) -> None:
            pools.append(max_workers)
            super().__init__(max_workers)

    monkeypatch.setattr(_threading, "_NUMBA_PARALLEL", False)
    monkeypatch.setattr(numba.config, "NUMBA_NUM_THREADS", 8)
    monkeypatch.setattr(active_set, "ThreadPoolExecutor", RecordingPool)
    X = simulate_archetypes(n_samples=8_500, n_archetypes=4, n_dimensions=5, noise_std=0.1, seed=0)[0].astype("f4")

    def update_A(n_threads: int, n_archetypes: int = 4) -> np.ndarray:
        pools.clear()
        A = _init_A(8_500, n_archetypes, seed=0)
        with threadpool_limits(4), _capped_threadpool_limits(n_threads):
            for i in range(3):  # as in a fit that has almost converged, where some rows are returned unchanged
                A = active_set._compute_A_active_set(X, X[:n_archetypes] + i * 1e-5, A)
        return A

    A_serial = update_A(1)
    assert pools == []
    for n_threads in (2, 4):
        np.testing.assert_array_equal(update_A(n_threads), A_serial)
        assert pools == [n_threads] * 3
    pools.clear()
    with threadpool_limits(4), _capped_threadpool_limits(1):
        A_cold_serial = active_set._compute_A_active_set(X, X[:4], A=None)
    assert pools == []
    with threadpool_limits(4), _capped_threadpool_limits(4):
        A_cold_threaded = active_set._compute_A_active_set(X, X[:4], A=None)
    assert pools == [4]
    np.testing.assert_array_equal(A_cold_threaded, A_cold_serial)
    update_A(4, n_archetypes=2)
    assert pools == []  # with 2 archetypes, threads only pay off for more cells

    with threadpool_limits(4):
        pt.AA(n_archetypes=4, optim="active_set", max_iter=2).fit(X).transform(X)
        assert set(pools) == {4}
        pools.clear()
        with _capped_threadpool_limits(1):  # as in the workers for restarts and bootstraps
            pt.AA(n_archetypes=4, optim="active_set", max_iter=2).fit(X).transform(X)
        assert pools == []


@pytest.mark.github_actions
def test_python_thread_count_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_threading, "_NUMBA_PARALLEL", False)
    monkeypatch.setattr(numba.config, "NUMBA_NUM_THREADS", 8)

    def count_below(limit: int) -> int:
        with _capped_threadpool_limits(limit):
            return _python_thread_count(2_048, min_work=2_048)

    assert _python_thread_count(2_048, min_work=2_048) == 1  # no limit set
    with threadpool_limits(4):
        assert [count_below(limit) for limit in (1, 2, 4, 8)] == [1, 2, 4, 4]
        with _capped_threadpool_limits(1):
            assert count_below(4) == 1
        with _capped_threadpool_limits(4):
            assert _python_thread_count(2_047, min_work=2_048) == 1
            monkeypatch.setattr(numba.config, "NUMBA_NUM_THREADS", 3)
            assert _python_thread_count(2_048, min_work=2_048) == 3
            monkeypatch.setattr(_threading, "_NUMBA_PARALLEL", True)
            assert _python_thread_count(2_048, min_work=2_048) == 1  # other systems use Numba's threads
            monkeypatch.setattr(_threading, "_NUMBA_PARALLEL", False)
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(count_below, 4).result() == 1  # not the main thread
    with threadpool_limits(1):
        assert count_below(4) == 1  # limit set by the user

    if hasattr(os, "fork"):
        code = (
            "import atexit, os, numba\n"
            "from threadpoolctl import threadpool_limits\n"
            "from partipy import _threading as t\n"
            "t._NUMBA_PARALLEL, numba.config.NUMBA_NUM_THREADS = False, 8\n"
            "def count():\n"
            "    with threadpool_limits(4), t._capped_threadpool_limits(4):\n"
            "        return t._python_thread_count(2_048, min_work=2_048)\n"
            "assert count() == 4\n"
            "atexit.register(lambda: print(count()))\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    os._exit(10 + count())\n"
            "assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 11\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout == "1\n"  # Python can't start threads while it shuts down


def _openblas_thread_counts(library: str = "") -> set[int]:
    return {
        lib["num_threads"]
        for lib in threadpool_info()
        if lib["internal_api"] == "openblas" and lib["threading_layer"] == "pthreads" and library in lib["filepath"]
    }


needs_numba_and_openblas_threads = pytest.mark.skipif(
    not _NUMBA_PARALLEL
    or getattr(numba.config, "NUMBA_NUM_THREADS", 1) < 2
    or min(_openblas_thread_counts(), default=1) < 2,
    reason="needs two threads each for Numba and OpenBLAS",
)


@pytest.mark.github_actions
@needs_numba_and_openblas_threads
def test_openblas_uses_one_thread_if_cores_are_scarce(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    before = _openblas_thread_counts()

    def count_openblas_threads(n_cores: int = 2, n_work: int = 2_048, layer: str = "omp") -> set[int]:
        monkeypatch.setattr(numba.config, "NUMBA_DEFAULT_NUM_THREADS", n_cores)
        monkeypatch.setattr(_threading, "_probe_numba_layer", lambda: layer)
        with _capped_threadpool_limits(2):
            _can_use_numba_parallel(n_work, min_work=2_048)
            return _openblas_thread_counts()

    assert count_openblas_threads() == {1}
    assert count_openblas_threads(n_cores=3) == {2}  # enough, because OpenBLAS and Numba share the calling thread
    assert count_openblas_threads(n_work=2_047) == {2}  # Numba's threads are not used
    assert count_openblas_threads(layer="tbb") == {2}  # idle threads of this layer do not block a core
    assert _openblas_thread_counts() == before
    with ThreadPoolExecutor(1) as pool:  # only the main thread may change the number of OpenBLAS threads
        assert pool.submit(count_openblas_threads).result() == before


@pytest.mark.github_actions
@needs_numba_and_openblas_threads
@pytest.mark.parametrize(
    ("optim", "n_samples"),
    [("projected_gradients", 9_000), ("frank_wolfe", 9_000), ("active_set", 9_000), ("projected_gradients", 2_000)],
)
def test_threads_of_a_fit_do_not_block_each_other(monkeypatch: pytest.MonkeyPatch, optim: str, n_samples: int) -> None:
    """With 2 to 6 cores, waiting threads of one library blocked the working ones of another, so fits took much longer."""
    seen: list[tuple[set[int], set[int]]] = []
    compute_B_stats = arch._compute_B_sufficient_stats_f64

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append((_openblas_thread_counts("numpy.libs"), _openblas_thread_counts()))
        return compute_B_stats(*args, **kwargs)

    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.setattr(numba.config, "NUMBA_DEFAULT_NUM_THREADS", 2)
    monkeypatch.setattr(_threading, "_probe_numba_layer", lambda: "omp")
    monkeypatch.setattr(arch, "_compute_B_sufficient_stats_f64", spy)
    X = simulate_archetypes(n_samples, n_archetypes=4, n_dimensions=20, noise_std=0.1, seed=0)[0].astype("f4")
    before = _openblas_thread_counts()
    model = pt.AA(4, optim=optim, max_iter=5).fit(X)
    assert _openblas_thread_counts() == before
    assert len(seen) == 5
    for numpy_threads, openblas_threads in seen:
        assert numpy_threads <= {1}  # empty if NumPy has no copy of its own, as in conda environments
        if n_samples == 9_000:
            assert openblas_threads == {1}
        else:
            assert max(openblas_threads) == 2  # Numba's threads are not used, so the solver keeps the OpenBLAS threads

    if n_samples == 9_000:
        with _capped_threadpool_limits(1):
            serial = pt.AA(4, optim=optim, max_iter=5).fit(X)
        np.testing.assert_array_equal(model.A, serial.A)
        np.testing.assert_array_equal(model.Z, serial.Z)


class FakeOpenBLAS:
    user_api, internal_api, threading_layer = "blas", "openblas", "pthreads"

    def __init__(self, filepath: str | None) -> None:
        self.filepath, self.num_threads = filepath, 8

    def get_num_threads(self) -> int:
        return self.num_threads

    def set_num_threads(self, num_threads: int) -> None:
        self.num_threads = num_threads


@pytest.mark.github_actions
@pytest.mark.parametrize("cores_from", ["numba", "slurm"])
@pytest.mark.parametrize(
    ("n_threads", "n_cores", "numpy_threads", "scipy_threads"),
    [
        (1, 1, 1, 1),
        (2, 2, 1, 1),
        (2, 3, 1, 2),
        (2, 4, 2, 2),
        (3, 4, 1, 1),
        (3, 5, 1, 3),
        (3, 6, 1, 3),
        (3, 7, 3, 3),
        (4, 6, 1, 1),
        (4, 7, 1, 4),
        (4, 9, 1, 4),
        (4, 10, 4, 4),
    ],
)
def test_openblas_threads_fit_into_the_cores(
    monkeypatch: pytest.MonkeyPatch,
    n_threads: int,
    n_cores: int,
    numpy_threads: int,
    scipy_threads: int,
    cores_from: str,
) -> None:
    """Numba and SciPy's OpenBLAS need 2n - 1 cores. NumPy's OpenBLAS is the third library, so it needs 3n - 2."""
    numpy_lib = FakeOpenBLAS("/site-packages/numpy.libs/libscipy_openblas64_.so")
    scipy_lib = FakeOpenBLAS("/site-packages/scipy.libs/libscipy_openblas.so")
    none_path_lib = FakeOpenBLAS(None)
    controller = SimpleNamespace(lib_controllers=[numpy_lib, scipy_lib, none_path_lib])
    monkeypatch.setattr(_threading, "ThreadpoolController", lambda: controller)
    # A SLURM job without a CPU mask sees all cores of its node
    monkeypatch.setattr(numba.config, "NUMBA_DEFAULT_NUM_THREADS", n_cores if cores_from == "numba" else 64)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", str(n_cores) if cores_from == "slurm" else "")
    with _capped_threadpool_limits(n_threads):
        _threading._limit_openblas_if_cores_are_scarce(4, library="numpy.libs")  # as at the start of a fit
        _threading._limit_openblas_if_cores_are_scarce(n_threads)  # as when a solver uses Numba's threads
        assert (numpy_lib.num_threads, scipy_lib.num_threads, none_path_lib.num_threads) == (
            numpy_threads,
            scipy_threads,
            scipy_threads,
        )
    assert (numpy_lib.num_threads, scipy_lib.num_threads, none_path_lib.num_threads) == (8, 8, 8)
