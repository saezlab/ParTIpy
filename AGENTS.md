# AGENTS.md — ParTIpy Developer & Invariant Guide

`partipy` implements scalable Archetypal Analysis (AA) and Pareto Task Inference (ParTI) for `AnnData` / `scverse` workflows.

## Verification Gates

Run all four checks before opening or updating a PR:

```bash
ruff check partipy tests
ruff format --check partipy tests
mypy partipy tests
MPLBACKEND=agg pytest -m "github_actions"   # fast CI gate (~1-2 min)
MPLBACKEND=agg pytest                       # full suite (~2,100+ tests)
```

- **Wheel / dual-OpenMP parity (macOS):** run `PYTEST_ADDOPTS="-p no:xvfb" uvx hatch run hatch-test.py3.12-stable:pytest` when changing `partipy/_threading.py`, `partipy/__init__.py`, or `pyproject.toml`. PyPI wheels bundle `torch/lib/libomp.dylib` separately from Numba's OpenMP runtime, unlike unified conda environments.
- **Performance changes:** benchmark with interleaved paired `ABBA` runs across `1`-thread (restart/bootstrap worker regime) and `4`-thread regimes, from `N = 500` to `N >= 100,000`. Keep complexity only when empirical speedups are substantial and small-`N` / `1`-thread latency does not regress.

## Architectural Invariants & Non-Obvious Landmines

### 1. Mathematical Methods Synchronization (`docs/methods/methods.tex`)
- `docs/methods/methods.tex` and `docs/methods/methods.pdf` are the exact mathematical specification of the code (algorithms, centering/scaling, stopping tolerances, penalty constants, robust IRLS, and enrichment formulas).
- Every change to solver equations, tolerances, initialization, model-selection penalties, or enrichment rules requires updating `docs/methods/methods.tex` and recompiling `docs/methods/methods.pdf` (`tectonic -X compile docs/methods/methods.tex` or `latexmk -pdf`) in the same PR.

### 2. Modular Solver Layout & Numba Cache Invalidation (`partipy/_optim/`)
- `partipy/optim.py` is a backwards-compatible re-export facade over `partipy/_optim/{stats,nnls,pcha,frank_wolfe,active_set}.py`. Preserve existing symbols re-exported from `partipy/optim.py`.
- **Cross-module Numba cache hazard:** `@jit(..., cache=True)` in `pcha.py`, `frank_wolfe.py`, and `active_set.py` inlines helpers from `partipy/_optim/stats.py`, and Numba does **not** automatically invalidate cached callers when an imported `@jit` helper changes. After editing `partipy/_optim/stats.py` (or any cross-module `@jit` helper, or `_NUMBA_PARALLEL`), delete the `*.nbi` and `*.nbc` files in `partipy/__pycache__/` and `partipy/_optim/__pycache__/` before running manual Python scripts (`tests/conftest.py` purges `__pycache__` automatically at `pytest` startup).
- **Thread-count determinism:** parallel (`prange`) and serial solver paths must produce deterministic, thread-count-invariant results (`threads = 1, 2, 4` and `n_jobs = 1` vs `2` agree). Avoid thread-dependent floating-point reduction orders; use per-row independent loops or fixed-size chunked summation trees shared across serial and parallel execution.

### 3. Threading, OpenMP, and POSIX `fork()` Safety (`partipy/_threading.py`)
- **No Numba threads on macOS:** `_NUMBA_PARALLEL` is `False` on macOS, so every kernel is compiled without parallel code there. Numba's threads can crash Python: its `omp` layer clashes with the OpenMP library that PyTorch bundles, and its `workqueue` layer aborts when two Python threads use it at the same time. Decorate parallel kernels with `parallel=_NUMBA_PARALLEL`, never with `parallel=True`, because merely loading a function that contains parallel code starts the threads. `numba.get_num_threads()` and `numba.set_num_threads()` start them too: `partipy/` must never call these on macOS, and on other systems never during `import partipy` (this would prevent user `numba.config.THREADING_LAYER` overrides).
- **Parallel dispatch guard:** gate every `@jit(parallel=_NUMBA_PARALLEL)` kernel with `_can_use_numba_parallel(n_work, min_work=...)`. It disables `prange` on macOS, below `min_work`, when `numba.get_num_threads() == 1`, on non-main threads under Numba's non-threadsafe `workqueue` layer, and inside post-`os.fork()` child processes (`_FORKED_AFTER_PARALLEL_INIT`).
- **Python threads on macOS (`active_set` only):** `_compute_A_active_set` solves chunks of rows with its serial `nogil` kernel in a `ThreadPoolExecutor`, which never touches Numba's threads. Take the number of threads from `_python_thread_count(n_work, min_work=...)`. It follows `_capped_threadpool_limits` and `NUMBA_NUM_THREADS`, and returns 1 outside the main thread, in forked child processes, while Python shuts down, and on other systems. Open the pool in each call and close it again, so that no threads are left when the process forks. The other solvers run serially on macOS.
- **Linux/OpenBLAS thread-control ownership:** `libscipy_openblas` binds `openblas_set_num_threads` control to the main thread; `_capped_threadpool_limits` intentionally mutates `user_api == "blas"` controllers only on `threading.main_thread()` while tracking OpenMP and Numba limits per thread in `threading.local()`. Users running concurrent `AA.fit` calls directly inside their own Python `ThreadPoolExecutor` or `joblib` `"threading"` backend on OpenBLAS should set `OPENBLAS_NUM_THREADS=1` before launching Python.
- **Few cores (`_limit_openblas_if_cores_are_scarce`):** after a call, the threads of Numba's `omp` layer and of every OpenBLAS copy (the NumPy and SciPy wheels contain one each) keep their cores busy for up to 0.1 s. Two such groups with `n` threads each need `2 * n - 1` cores, and three need `3 * n - 2`. With fewer cores they block each other, and fits took many times longer (7 s instead of 0.9 s). `_can_use_numba_parallel` therefore also gives OpenBLAS one thread until the current `_capped_threadpool_limits` ends, and `AA.fit` does so for NumPy's copy from the start. NumPy's copy counts as the third group, because robust fits use it in every iteration. It often has only one thread, so use SciPy's copy (`scipy.linalg.blas`) for large products in Python, as the search for inliers does. The number of cores is the one that Numba found at its import, or `SLURM_CPUS_PER_TASK` if that is smaller. Keep this limit to OpenBLAS with its own threads (`pthreads`) and the `omp` layer: MKL, OpenBLAS with OpenMP, and the `tbb` layer do not have the problem, and PCHA with many features would take 1.4 to 1.7 times longer. OpenBLAS's results depend slightly on its number of threads. With 4 threads, PCHA can therefore differ slightly between up to 6 and at least 7 cores, and robust and `float64` fits between up to 9 and at least 10 (before this limit: between 1 core and 2 or more). Benchmark changes to threads or solvers with 4 cores, too (`taskset -c 0-3`).
- **macOS Apple Accelerate `fork()` hazard:** avoid 1-row/1-column `np.dot` (`cblas_xgemv`) in post-fit Python paths via `_matmul_fork_safe`. Legacy `optim="regularized_nnls"` calls LAPACK `np.linalg.lstsq`, which is not fork-safe on Apple Accelerate (use `"spawn"` multiprocessing if parallelizing `regularized_nnls` on macOS).
- **Polite workstation parallelism (`_resolve_n_jobs`):** high-level parallel APIs default to `n_jobs=None`, capping automatic worker pools at `min(avail_cpus, 4, n_tasks)` (overridable via `PARTIPY_N_JOBS`, `SLURM_CPUS_PER_TASK`, explicit `n_jobs=-1`, or joblib negative conventions `n_jobs < -1`). Keep single-fit `AA.fit` capped via `_capped_threadpool_limits(2 or 4)` and multi-worker restarts/bootstraps capped to `1` thread per worker to prevent oversubscription.

### 4. Public API & `AnnData` Cache Compatibility
- `partipy` ships `partipy/py.typed` (PEP 561). Keep `partipy/__init__.py` `__all__` synchronized with all top-level exports.
- Cached `adata.uns` stores (`AA_results`, `AA_selection_metrics`, `AA_cell_weights`, `AA_bootstrap`, `AA_t_ratio`, `AA_permutation`) are keyed by frozen `ArchetypeConfig` instances (`partipy/schema.py`) and serialized to JSON-prefixed `"ArchetypeConfig::..."` strings by `partipy/io.py` (`write_h5ad` / `read_h5ad`). Preserve backwards-compatible deserialization when adding or modifying `ArchetypeConfig` fields.
