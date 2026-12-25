# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## Unreleased

### Added
- `t_ratio_significance` now accepts `n_restarts: int | None = None` to override the number of random restarts used per dataset during permutation testing without overwriting stored archetypes.

### Changed
- `compute_archetypes` and `compute_selection_metrics` now have the default `n_restarts=None` instead of `5`. New fits still run 5 restarts. A stored fit is used again whatever its number of restarts is, unless you ask for more restarts than it has.
- `t_ratio_significance` now fits each permuted dataset with the same number of restarts as the evaluated reference fit (by default the stored fit's `n_restarts`, instead of `1`) and uses the `(1 + count) / (1 + n_iter)` Monte Carlo permutation estimator so null false-positive rates are calibrated at the nominal level.
- Cell weights are now stored together with the names of the cells: `adata.uns["AA_cell_weights"]` contains DataFrames instead of NumPy arrays. `get_aa_cell_weights` still returns a NumPy array, which is now a copy. Weights that older versions have stored can still be used.
- When stored archetypes are replaced by different ones, ParTIpy now removes the cell weights, t-ratio, and permutation results that were computed from the old archetypes, and shows a warning.
- Functions that read stored results, such as plots, now show a warning if the coordinates of the cells have changed since then, or if selection metrics or bootstrap results do not belong to the stored archetypes. `get_aa_result` also shows it if the result was computed for other cells or for another order of the cells, because the rows of `A` then do not match the cells.

### Fixed
- **Fixed ParTIpy using old results after the data had changed** (versions 0.0.5 to 0.3.4). It used each result in `adata.uns` again if the settings were the same, even if the result belonged to other cells or to an embedding that had been replaced. For example, after a fit on all cells, `compute_archetypes(adata[adata.obs["condition"] == "control"].copy(), ...)` returned the archetypes of all cells. Selection metrics and bootstrap variances were wrong as well, or the call failed with a shape error. ParTIpy now fits the archetypes again, with a warning, if the cells, their order, or their coordinates have changed. If you have used ParTIpy in this way without `force_recompute=True`, please compute these results again.
  - Fits that older versions have stored do not contain the necessary information about the coordinates, so only the names and the order of the cells can be checked. If you load such a file and replace the embedding, use `force_recompute=True` once.
- Fixed cell weights being used for the wrong cells after the order of the cells had changed. `get_aa_cell_weights`, `compute_archetype_expression`, and `compute_meta_enrichment` now raise an error if the stored weights belong to other cells.
- Fixed ParTIpy changing the results in the original object when it was called with a view, such as `adata[adata.obs["condition"] == "control"]` without `.copy()`.
- Fixed `n_restarts` having no effect if a fit with the same settings was already stored. Selection metrics then also contained the wrong number of restarts.
- Fixed `compute_archetypes`, `compute_selection_metrics`, and `compute_bootstrap_variance` raising an error after `compute_archetypes` had been called with the same settings and `archetypes_only=True`.
- Fixed `t_ratio_significance` producing anti-conservative p-values when the observed archetypes were selected from multiple restarts while permuted datasets were fitted only once.
- Fixed `compute_archetypes` returning cached outputs when `return_result=False` on repeated calls, and returning `None` when `save_to_anndata=False` without `return_result=True`.
- Fixed `set_obsm`, `compute_selection_metrics`, and `compute_bootstrap_variance` rejecting scalar NumPy integers (such as `np.int64(3)`).
- Fixed `compute_shuffled_pca` raising `InvalidIndexError` when `adata.var_names` contains duplicate gene names and `mask_var` is `None`.
- Fixed `compute_t_ratio` raising `UFuncTypeError` when `adata.obsm` stores integer coordinates.
- Fixed `AA` accepting `coreset_size < n_archetypes` (or out-of-range `coreset_fraction` values outside `(0, 1)` when a coreset algorithm is enabled) instead of raising a `ValueError`.

## 0.3.4

### Fixed
- Fixed robust fits (`weight="bisquare"` or `"huber"`) taking up to 5 times longer on Linux when Python can use 7 to 9 CPU cores. In these fits, Numba and the OpenBLAS libraries in the NumPy and SciPy wheels all use their own threads, and 0.3.3 left enough cores for only two of the three. Results of robust fits and of data with the type `float64` can differ slightly from before.
- Fixed fits taking several times longer in SLURM jobs on busy nodes if the cluster does not restrict a job to its cores. ParTIpy now also uses `SLURM_CPUS_PER_TASK` to find out whether there are enough cores for all threads. In such jobs, results can differ slightly from before.
- Fixed type checkers rejecting `optim="auto"` and `DEFAULT_OPTIM` for `ArchetypeConfig`.
- Fixed `AA.fit` changing `optim_used`, `n_samples`, `n_features`, and `RSS_trace` of an already fitted model when a new fit fails or is interrupted.
- Fixed placeholders such as `%(optim)s` in the documentation of `compute_selection_metrics`.

## 0.3.3

### Added
- Added `AA.fit_transform(X)`, which fits the archetypes and returns the archetype weights `A` in one call.

### Changed
- **The default solver is now `optim="auto"`** (previously `"projected_gradients"`, also known as PCHA) for `AA`, `ArchetypeConfig`, `compute_archetypes`, `compute_selection_metrics`, and `compute_bootstrap_variance`. It uses `"active_set"` for data with up to 100 features (e.g. principal components), and `"projected_gradients"` for data with more features.
  - Up to 100 features, `"active_set"` finds better solutions: on 15 real datasets with 5 restarts, it came within 0.5% of the lowest RSS found in 93% of cases, compared with 49% for PCHA. For data with more features, it can be many times slower, while the difference in RSS becomes small.
  - For data with up to 100 features, results for a fixed `seed` change, and the order of the archetypes can differ. Pass `optim="projected_gradients"` to reproduce earlier results.
  - Results cached with the previous default remain in `adata.uns`, but calls without `optim` can compute new ones next to them. Pass `optim="projected_gradients"` to use the cached results. When both are present, functions that read results need a filter, such as `result_filters={"optim": "auto"}` for the new ones.
  - Cached results record the solver that was used, never `"auto"`. `AA.optim_used` contains the solver of the last fit.
- On macOS, ParTIpy no longer uses Numba's threads, because they can crash Python (see "Fixed"). Results are bit-identical. With `"active_set"`, `AA.fit` and `AA.transform` use Python threads instead and are as fast as before. Other work on large data in the main process takes longer: `AA.fit` with `"projected_gradients"` and `"frank_wolfe"` 1.5 to 3 times with 20,000 to 100,000 cells (2 to 3 s instead of 1 s for 100,000 cells), `AA.transform` 2 to 3 times (0.1 s for 100,000 cells), and gene enrichment twice (0.2 s for 20,000 cells and 2,000 genes). Functions that start several workers, such as `compute_archetypes` with its default settings, are as fast as before.
- On macOS, importing ParTIpy no longer changes how other packages use Numba's threads, as 0.3.2 did. With Python from conda, their Numba code can therefore crash next to PyTorch again, as it did before 0.3.2 and does without ParTIpy. To prevent this, run `import numba; numba.config.THREADING_LAYER = "workqueue"` before these packages use Numba. With this setting, they must not run Numba code in two threads at the same time.
- With Python 3.11 and newer, ParTIpy now requires `decoupler` 2.1.6 or newer. `dc.op.translate` fails with older versions, because the file they download no longer exists.

### Fixed
- Fixed Python aborting on macOS with "Numba workqueue threading layer is terminating: Concurrent access has been detected" when ParTIpy ran in one thread while another package used Numba's threads in a second one. With Numba from conda-forge, `import partipy` 0.3.2 also caused this abort in other packages. ParTIpy no longer starts Numba's threads on macOS, and it no longer changes `numba.config.THREADING_LAYER_PRIORITY`. Using it together with PyTorch stays safe.
- Fixed `optim="regularized_nnls"` raising `LinAlgError: Matrix is singular` with SciPy 1.13 and 1.14 when cells are duplicated, as in bootstrap samples.
- Fixed fits taking many times longer on Linux when Python can use only 2 to 6 CPU cores, for example in a SLURM job with `--cpus-per-task=4`. The threads of Numba and of the OpenBLAS libraries in the NumPy and SciPy wheels kept cores busy while waiting for work, and blocked each other. With 4 cores and 20,000 cells, `AA.fit` now takes 0.9 s instead of 7 s with `"projected_gradients"` and 200 features, and 0.4 s instead of 1.1 s with `"active_set"` and 50 features. `"frank_wolfe"` and robust fits were affected as well. With 2 to 6 cores, results can differ slightly from before and from those with more cores. With 1 or at least 7 cores, on macOS, and in most conda environments, which use other thread libraries, nothing changes.
- Fixed `compute_shuffled_pca` raising `TypeError: array type float64 is unsupported in linalg` on Macs with Apple silicon when the data have the type `np.longdouble`.

## 0.3.2

### Added
- PEP 561 `partipy/py.typed` marker, explicit `__all__` in `partipy/__init__.py`, and root developer/coding-agent invariant guides (`AGENTS.md` and `CLAUDE.md`).
- Polite shared-workstation parallelism (`n_jobs: int | None = None`) across `compute_archetypes`, `compute_selection_metrics`, `compute_bootstrap_variance`, `t_ratio_significance`, and `compute_shuffled_pca`: `None` caps default worker pools at `min(avail_cpus, 4, n_tasks)` while honoring `PARTIPY_N_JOBS`, `SLURM_CPUS_PER_TASK`, and `os.sched_getaffinity(0)`; `-1` uses all available cores; negative values `n_jobs < -1` follow `joblib`'s `max(1, avail_cpus + 1 + n_jobs)` convention; and `0`, booleans, or non-integers raise `ValueError`.

### Changed
- **Performance (Per-row curvature-preconditioned PCHA `A` solver)**:
  - Replaced the matrix-wide shared-step-size PCHA `A` update with a unified per-row register-resident `float64` solver using local-plus-nearest-edge inverse-curvature preconditioning, exact Cauchy step seeding, strictly row-local residual early stopping, and 256-row parallel chunks (`N >= 8192`), accelerating PCHA `AA.fit` by 1.4×–2.4× and `AA.transform` by 1.4×–3.4× over `v0.3.1` while eliminating batch cross-talk across mixed normal/outlier rows.
- **Performance (Parallel quantile gene enrichment & zero-copy shuffled PCA)**:
  - Parallelized `compute_quantile_based_gene_enrichment` dense and CSC `@njit` kernels over cyclic 64-gene `prange` chunks with L2-resident buffers and two-stage size/thread gating (2.5×–2.9× faster at 4 threads with bit-identical outputs).
  - Accelerated `compute_shuffled_pca` (2.6×–21.6× faster) via a SplitMix64 + Lemire divisionless Fisher–Yates `@njit` column-permutation kernel and zero-copy `ThreadPoolExecutor` execution with 1-thread worker BLAS (avoiding `loky` matrix pickling and dual-OpenBLAS spin contention on Linux wheels).
- **Reproducibility & user-visible behavioral notes** (outputs for a fixed `seed` may differ slightly from `v0.3.0`/`v0.3.1` at equivalent fit quality):
  - `compute_bootstrap_variance` now spawns independent per-replicate RNG streams via `np.random.SeedSequence([n_archetypes, seed_u64]).spawn(n_bootstrap)` so each replicate draws both an independent resample and a distinct solver initialization seed, and cached results for a given `K` are invariant to other `K` values in `n_archetypes_list`.
  - `compute_shuffled_pca` uses the new SplitMix64/Lemire column-permutation generator (producing uniform, column-independent permutations with different draws for a given `seed` than `v0.3.1`).
  - `AA.transform` initializes iterative solvers from the deterministic simplex barycenter `1 / K` rather than batch-position-dependent random Dirichlet draws, making `transform` row-order and slice invariant.
  - `AA.fit` refreshes `self.A` against the final post-`B` archetypes `self.Z` before returning, and post-coreset full-data `A` projection now dispatches to the configured solver (`active_set`, `frank_wolfe`, or `projected_gradients`, with at least `200` inner iterations for iterative solvers).
  - `extract_enriched_processes` and `extract_specific_processes` now key returned dictionaries by `est.index` archetype labels (preserving `0..K-1` integer keys when `est.index` is default `RangeIndex(K)`).
  - Users running concurrent `AA.fit` calls directly inside a custom Python `ThreadPoolExecutor` or `joblib` `"threading"` backend on OpenBLAS should set `OPENBLAS_NUM_THREADS=1` before starting Python (ParTIpy's built-in parallel functions use process-based `loky` or pre-capped worker BLAS automatically).
- **Packaging & CI**:
  - Declared all eager runtime imports (`anndata`, `docrep`, `mizani`, `scikit-learn`, `statsmodels`) in `pyproject.toml`, deferred optional `pybiomart` import inside `load_fibroblast_data()`, fixed `project.urls.Changelog`, gated Linux-only `PyQt5`/`pytest-qt` test extras, and expanded CI to Python `3.10` and `3.12` (including `macos-latest` on `main`, scheduled, and manual runs).

### Fixed
- Fixed macOS `import partipy` before `import torch` crashing or hanging PyTorch in environments with separate `libomp.dylib` runtimes by setting `numba.config.THREADING_LAYER_PRIORITY = ["tbb", "workqueue", "omp"]` without eagerly starting Numba's OpenMP runtime at import time (also preserving post-import `numba.config.THREADING_LAYER` overrides).
- Fixed `frank_wolfe`, `active_set`, and `projected_gradients` `A` updates stopping prematurely when *all* `K` archetypes lie simultaneously at `10^3×–10^6×` the bulk cell spread by bounding per-row stopping tolerances with each row's own reconstruction residual `||x_n - Z^T a_n||_2^2`, and scaled `active_set` `B`-step KKT tolerances and `float32` pricing thresholds by outlier-immune bulk cell spread.
- Fixed `optim="regularized_nnls"` raising `RuntimeError` (SciPy 1.13–1.14) or returning suboptimal weights (SciPy 1.15) on Python 3.10 by verifying per-column NNLS KKT conditions and falling back to `scipy.optimize.lsq_linear(..., method="bvls")`.
- Fixed `compute_archetype_weights` underflowing to `0/0 = NaN` on distant cells or small `length_scale` values via two-stage `float64` log-sum-exp normalization, added `length_scale` validation and zero-spread handling, and hardened sparse/view handling in `compute_archetype_expression`.
- Fixed `AA` upfront input validation (`n_archetypes >= 2`, 2D `X`, `n_samples >= n_archetypes`, `n_features >= 1`, finite `X` and `Z` in `fit` and `transform`, and 0-row `transform` batches), `pd.DataFrame` `adata.obsm` slicing across `paretoti`, `enrichment`, and `plotting`, non-native/half-precision float casting (`float16`, `longdouble`, big-endian floats) in `compute_shuffled_pca`, and non-`0..K-1` / `K = 1` / empty-table archetype index handling across `enrichment` and `plotting` (plus a complete NumPy-style docstring for `plot_top_genes`).

## 0.3.1

### Changed
- **Architecture (Modular `partipy._optim` solver layout)**:
  - Split the monolithic `partipy/optim.py` solver file into single-algorithm internal submodules under `partipy/_optim/` (`stats.py`, `nnls.py`, `pcha.py`, `frank_wolfe.py`, and `active_set.py`), preserving `partipy.optim` as a backwards-compatible re-export facade.
- **Performance (Fast Frank-Wolfe & two-level Active-Set kernels)**:
  - Rewrote `_compute_A_frank_wolfe` as a size- and thread-gated (`N >= 4096`) per-row register-resident `float64` Away-Step Frank-Wolfe solver with $O(K)$ incremental Hessian-product maintenance, outlier-robust per-row best-vertex-improvement simplex duality-gap early stopping, and row-wise monotone `float32` exit verification; rewrote `_compute_B_frank_wolfe` around $O(K \cdot |\text{supp}|)$ sparse-support maintenance, L2-tiled (`4096`-row) scale-normalized argmin scans (`N >= 8192` parallel tiles, zero `K × N` gradient matrix allocation), and cyclic per-row exact 1D quadratic step sizes.
  - Accelerated `_compute_A_active_set` with an $O(K |\mathcal{A}|)$ per-row duality-gap warm-start stationarity short-circuit and exact closed-form 1D edge solves for $|\mathcal{A}| = 2$, and replaced the `N × D` `float64` `Xc64` dictionary buffer in `_compute_B_active_set` with a dynamically expandable two-level working-set convex-hull projection verified to global KKT optimality over all `N` cells (plus coupled-row-aware batched sweep-2 KKT short-circuiting).
- **Performance (Parallel PCHA kernels & thread-safe Numba dispatch)**:
  - Added size- and thread-count-gated Numba `prange` PCHA `A` and `B` kernels (`N >= 8192`, `numba.get_num_threads() > 1`, and thread-safe Numba layer check protecting non-main Python threads under `workqueue`): fused `A @ ZZT` simplex gradient projection (`K <= 32`) with deterministic `4096`-row IEEE-754 objective chunks for `A`, and `2048`-cell L2-tiled `B` line-search evaluation without materializing `K × N` `B_cand` on rejected steps (sharing identical chunked floating-point arithmetic between `1`-thread and multi-thread runs at `N >= 8192` so `n_jobs` and thread counts produce identical archetypes).
  - Applied thread-local (`threading.local()`) OpenMP/Numba cap stacks with main-thread-owned BLAS capping in `_capped_threadpool_limits` (pre-initializing Numba's runtime before snapshotting outer limits and before `decoupler`/`torch` loads a wheel-bundled `libomp.dylib` on macOS—or preferring `tbb`/`workqueue` when wheel-bundled `torch` was already imported first—honoring outer user `threadpool_limits`, avoiding concurrent thread-limit leaks on OpenBLAS and OpenMP, routing forked child processes after OpenMP/TBB initialization to serial `@njit` kernels via `os.register_at_fork`, and avoiding macOS Apple Accelerate fork-unsafe `cblas_xgemv` / multi-RHS `dgetrs` paths across `projected_gradients`, `frank_wolfe`, `active_set`, and hull pruning; note legacy `regularized_nnls` calls LAPACK `lstsq` and should use `"spawn"` multiprocessing on macOS), capped large-batch `AA.transform` (`N >= 2048` or `N * D >= 50,000`) without adding `ThreadpoolController()` latency to small queries, and gated `optim="active_set"` onto a serial fallback for `N < 2048`, `1`-thread workers, forked children, and `workqueue` calls.
- **Performance (Zero-allocation AA sufficient statistics & outer RSS)**:
  - Replaced per-iteration `N × D` `float64` heap allocations in `_center_XZ_stats_for_simplex_A`, `_compute_B_sufficient_stats_f64`, and `_compute_B_active_set` with L2-cached `4096`-row blocked `@njit` kernels, hoisted invariant dictionary variance/norms out of the inner `B` loop, converted `_centered_mean_sq_f64` to contiguous row-major passes, and evaluated outer-loop `RSS` in $O(K^2 D)$ directly from `B`-step sufficient statistics.

### Fixed
- Fixed `compute_shuffled_pca` reproducibility across repeated calls and `n_jobs` settings on matrices with `> 500` cells or features by forwarding deterministic 31-bit `random_state` seeds into `sklearn.decomposition.PCA` (supporting `seed=None`, seeds `>= 2**32`, and `np.random.RandomState` instances), and validated `n_components <= min(n_samples, n_features)` after `mask_var` filtering.
- Fixed `plot_weighted_network` in `partipy.crosstalk` dropping archetypes with zero interactions above `threshold` and raising `IndexError`/`KeyError` when archetype identifiers are not `0..K-1`.
- Fixed PCHA (`optim="projected_gradients"`) `AA.fit` prematurely stalling on the `A` step when an extreme cell (`~60×–250×` typical cell radius) is selected as an initial archetype under default `scaling=True`.
- Fixed `compute_shuffled_pca` raising `UFuncTypeError` on integer count matrices (`int32`/`int64`/`uint16`).
- Fixed `regularized_nnls` simplex penalty scaling and translation invariance across extreme scales, large uncentered coordinate offsets, and distant outlier cells by centering both subproblems, scaling `LAMBDA` per row by `max(archetype/dictionary RMS, target row RMS)`, and renormalizing positive NNLS rows onto the unit simplex.
- Lowered the absolute zero-variance floor in `AA.varexpl` (from `1e-24` to `1e-300`) and `AA.transform` (`z_scale` from `1e-12` to `1e-150`), and projected extreme distant query rows onto `max_rel_dist = 1e5` relative to archetype spread in `AA.transform` so tiny-magnitude `float64` inputs (`RMS ~ 1e-14`) and astronomically far queries (`10^6×`–`10^{42}×` archetype spread) fit and transform without overflow or penalty wipe-out.
- Enabled GitHub Actions `Test` and `Check Build` workflows on pull requests targeting non-`main` branches.

## 0.3.0

### Added
- Exact simplex active-set QP solver (`optim="active_set"`, alias `"AS"`, after Chen, Mairal & Harchaoui, CVPR 2014) for `A` and `B` subproblems across `AA`, `compute_archetypes`, `compute_selection_metrics`, `compute_bootstrap_variance`, `t_ratio_significance`, and `ArchetypeConfig` (18×–123× faster than `regularized_nnls` on `1k`–`50k × 20`, `K = 4`–`8` single-fit 4-thread benchmarks while strictly enforcing simplex constraints).
- Optional `n_jobs` parallel execution parameter for `compute_shuffled_pca` and `compute_selection_metrics`, with oversubscription-free BLAS/OpenMP/Numba thread capping via `threadpoolctl` and `numba.set_num_threads`.
- Benjamini–Hochberg FDR adjustment (`pval_adj` column and `p_adjust_scope: Literal["global", "per_archetype", "none"] = "per_archetype"`) in `compute_quantile_based_continuous_enrichment` and `compute_quantile_based_categorical_enrichment`, plus `"none"` scope support in `compute_quantile_based_gene_enrichment`.
- High-dimensional convex-hull guardrail (`max_hull_dim: int | None = 8`) and exact inscribed-simplex interior-point pruning in `compute_t_ratio` and `t_ratio_significance`.

### Changed
- **Performance (AA core & initialization)**:
  - Rewrote PCHA (`projected_gradients`), Frank-Wolfe (`frank_wolfe`, now using zero-allocation per-row Away-Step Frank-Wolfe for `A` and incremental $O(K^2 D)$ exact-line-search updates for `B`), and relaxed `alpha` inner updates around precomputed sufficient statistics and `@njit(nogil=True, cache=True)` fused kernels, yielding 7×–55× speedups vs `v0.2.0` on large single-cell embeddings (`10k`–`250k × 20`, `K = 4`–`8`, single-fit 4-thread benchmarks on idle hardware).
  - Replaced repeated $O(K N D)$ `cdist` calls in `_init_furthest_sum` with incremental $O(N D)$ distance updates (preserving identical selected indices up to floating-point distance ties) and accelerated `_init_plus_plus` with exact closed-form $k = 2$ segment projection and warm-started convex weights (6×–7× faster).
  - Capped inner BLAS/OpenMP threads via `threadpoolctl` inside `AA.fit` and `joblib.Parallel` workers to eliminate multi-core / dual-socket thread oversubscription.
- **Performance (Quantile gene enrichment)**:
  - Replaced the pure-Python per-gene CSR slicing loop in `compute_quantile_based_gene_enrichment` with compiled `@njit(nogil=True, cache=True)` CSC-sparse and Fortran-dense kernels matching `scipy.stats.mannwhitneyu` (with exact tie and continuity corrections) and Welch's $t$-test (`scipy.stats.ttest_ind`), accelerating 12k–20k-gene sparse single-cell runs by >1,000×.
- **Numerical & mathematical definitions** (note: outputs may differ slightly from `v0.2.0`; paper reproducibility remains pinned to `v0.2.0` and `saezlab/ParTIpy_paper`):
  - `AA.varexpl` now computes centered total sum of squares $\text{TSS} = \|\mathbf{X} - \mathbf{1}\bar{\mathbf{x}}^T\|_F^2$ per Eq. (39) of the published Methods (`10.1038/s44320-026-00209-6`), ensuring translation invariance.
  - `compute_IC` now divides the complexity penalty $(K_\mu + K_\beta + 1)$ by `n_samples` instead of `n_features` per Suleman (2017) Eq. (12). Pre-`v0.3.0` `.h5ad` files containing cached `adata.uns["AA_selection_metrics"]` entries should pass `force_recompute=True` to `compute_selection_metrics` (and `compute_archetypes` when changing `n_restarts`) to recompute cached metrics under `v0.3.0`.
  - Redesigned robust archetypal analysis (`weight="huber"` and `weight="bisquare"`) via Majorization-Minimization / $\sqrt{w}$-IRLS (Chen, Mairal & Harchaoui, CVPR 2014) with robust median/row-norm centering & scaling, kNN-density outlier-safe initialization, isotropic $\ell_2$ bisquare weights, M-estimator loss tracking (enabling `early_stopping=True` by default in robust mode), and removal of the post-loop unweighted `B` overwrite.

### Fixed
- Fixed `AA.transform(X)` on query matrices with `X.shape[0] != self.n_samples`, unfitted models, non-contiguous inputs, large coordinate offsets/scales, and custom `optim_kwargs`.
- Fixed stale `alpha_B_X` gradient across multi-step `_compute_alpha_jit` iterations, non-monotone inner line-search acceptance (`rel_tol_ls`), missing line-search fallback revert in Frank-Wolfe, and unconditional `+ 1e-9` simplex projection bias in PCHA.
- Fixed `AA.fit` mutating `self.coreset_size` in-place, dropping exact `0.0` entries from `RSS_trace`, and raising `UnboundLocalError` when `max_iter=0` with `verbose=True`.
- Fixed off-by-one 0-based index bounds validation in `set_obsm` and `_validate_aa_config`, and allowed passing `coreset_size` to `compute_archetypes`, `compute_selection_metrics`, and `compute_bootstrap_variance` without explicitly passing `coreset_fraction=None`.
- Fixed `compute_meta_enrichment(..., datatype="automatic")` rejecting `pd.Categorical`, `bool`, and `object` columns, and prevented `"continuous"` mode from mutating cached `adata.uns["AA_cell_weights"]` in-place.
- Fixed `plot_shuffled_pca` when zero PCs exceed the shuffled noise threshold.
- Fixed `ArchetypeConfig` rejecting default `coreset_algorithm=None` when both `coreset_fraction` and `coreset_size` are `None`.
- Fixed `barplot_enrichment_comparison` melting `act_*` / `pval_*` metadata columns, `barplot_functional_enrichment` mutating caller DataFrames and failing on integer archetype columns, 2D archetype color palette off-by-one for `n_archetypes == 8`, restored backwards-compatible `n_archetypes` keyword shorthand on `plot_bootstrap_2D/3D` and `plot_archetypes_2D/3D`, migrated `docs/notebooks/spatial.ipynb` to the `v0.0.5+` `result_filters` / `get_aa_cell_weights` API, and removed a stray unexecuted scratch cell in `docs/notebooks/cross_condition_fibroblast.ipynb`.
- Fixed BH-FDR multiple-testing correction poisoning all `pval_adj` values to `NaN` whenever any single gene or column has an undefined `NaN` p-value (e.g., zero-variance genes under `test="ttest"` or constant-tie vectors under `scipy.stats.mannwhitneyu(..., alternative="two-sided")` on SciPy >= 1.18), and normalized constant-tie Mann–Whitney p-values to `1.0` across SciPy versions.
- Fixed `DeprecationWarning` from `scipy.spatial.distance_matrix` on SciPy >= 1.18 and gated `pytest-xvfb` to Linux so `pytest` runs natively on macOS.

## 0.2.0

### Added
- ParTI-style quantile-based distance-ranking enrichment methods are now part of `partipy`, see for example `pt.compute_quantile_based_gene_enrichment`.

## 0.1.0

### Added
- Added optimizer aliases (`"PCHA"` for `"projected_gradients"` and `"FW"` for `"frank_wolfe"`) across the public API, including caching filters and documentation, plus regression tests to ensure both names yield identical results.
- Added quantile-based continuous enrichment for gene expression and numeric `adata.obs` columns with ParTI-style binning, max-in-bin0 criteria, and optional NaN ignoring for obs columns.
- Added quantile-based categorical enrichment for `adata.obs` labels with ParTI-style binning, max-in-bin0 filtering, hypergeometric over-representation testing, configurable background contrast, and minimum category count filtering.

## 0.0.6

### Added
- `partipy.write_h5ad` and `partipy.read_h5ad` helpers that make the `AnnData.uns` caches HDF5-compatible by serializing and restoring `ArchetypeConfig` keys.
- Automatic restoration of cached dictionaries keyed by `ArchetypeConfig` when using the public accessors, enabling use of `.h5ad` files saved with the helper utilities.

## 0.0.5

### Added
- Public accessor layer for cached archetypal analysis artifacts (`get_aa_result`, `get_aa_cell_weights`, `get_aa_metrics`, `get_aa_bootstrap`, `summarize_aa_metrics`) with consistent filtering semantics.
- Comprehensive documentation on caching and retrieval flows, including the new `docs/notebooks/data_access.ipynb` tutorial and updates to other notebooks.
- New bootstrap and selection-metric plotting enhancements that rely on the unified accessors.

### Changed
- Reworked AA caching to remove the eagerly stored `adata.uns['AA_metrics_df']`, generating summaries on demand instead using `summarize_aa_metrics`
- Refactored t-ratio significance testing and AA result handling to better reuse cached runs and ensure typing/mypy compliance.
- Updated plotting APIs (`plot_var_explained`, `plot_IC`, `plot_bootstrap_*`, `plot_archetypes_*`) to require precomputed caches and use the new result filters.
- Streamlined schema defaults and test fixtures after the accessor refactor.
- Multiple unit-test adjustments to align with the new caching workflow.

## 0.0.4

First release alpha version of `partipy`
