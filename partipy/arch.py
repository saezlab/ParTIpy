"""Class for for fitting archetypal analysis models"""

import numpy as np
from scipy.linalg.blas import dgemm

from ._docs import docs
from ._threading import _capped_threadpool_limits, _limit_openblas_if_cores_are_scarce
from .coreset import construct_lightweight_coreset, construct_standard_coreset, construct_uniform_coreset
from .initialize import _init_A, _init_furthest_sum, _init_plus_plus, _init_uniform
from .optim import (
    _centered_mean_sq_f64,
    _compute_A_active_set,
    _compute_A_frank_wolfe,
    _compute_A_projected_gradients,
    _compute_A_regularized_nnls,
    _compute_alpha,
    _compute_B_active_set,
    _compute_B_frank_wolfe,
    _compute_B_projected_gradients,
    _compute_B_regularized_nnls,
    _compute_B_sufficient_stats_f64,
    _compute_RSS_AZ,
    _eval_rss_from_b_stats,
    _matmul_BX_f32,
    _prepare_active_set_B_dict_jit,
    _sum_sq_f64,
)
from .schema import (
    CORESET_ALGS,
    DEFAULT_INIT,
    DEFAULT_MAX_ITER,
    DEFAULT_OPTIM,
    DEFAULT_REL_TOL,
    DEFAULT_WEIGHT,
    INIT_ALGS,
    MIN_ITERATIONS,
    OPTIM_ALGS_TYPES,
    WEIGHT_ALGS,
    canonicalize_optim,
    resolve_optim,
)
from .weights import _estimate_residual_scale, compute_bisquare_weights, compute_huber_weights


def _matmul_fork_safe(L: np.ndarray, R: np.ndarray) -> np.ndarray:
    """2D matrix product avoiding Apple Accelerate 1-column/1-row cblas_xgemv libdispatch after fork."""
    if L.shape[0] == 1 or L.shape[1] == 1 or R.shape[1] == 1:
        if L.shape[1] == 1:
            return L * R
        if R.shape[1] == 1:
            return np.sum(L * R[:, 0], axis=1, keepdims=True)
        return np.sum(L[0, :, None] * R, axis=0, keepdims=True)
    return np.dot(L, R)


def _compute_robust_inlier_indices(X: np.ndarray, n_archetypes: int, seed: int) -> np.ndarray:
    """Identify high-support candidate inliers via local kNN density to prevent outlier seeding."""
    n_samples = X.shape[0]
    if n_samples <= max(2 * n_archetypes, 10):
        return np.arange(n_samples, dtype=int)
    rng = np.random.default_rng(seed)
    ref_size = min(n_samples, 2048)
    ref = X if ref_size == n_samples else X[rng.choice(n_samples, size=ref_size, replace=False)]
    k_nn = min(max(5, int(0.05 * ref_size)), ref_size - 1)
    ref64 = np.ascontiguousarray(ref, dtype=np.float64)
    ref_sq = np.sum(ref64**2, axis=1)[None, :]
    knn_dists = np.empty(n_samples, dtype=np.float64)
    for start in range(0, n_samples, 512):
        chunk = np.ascontiguousarray(X[start : start + 512], dtype=np.float64)
        # SciPy's copy of OpenBLAS keeps its threads here, while NumPy's can be limited to one (see AA.fit)
        chunk_ref = dgemm(1.0, ref64.T, chunk.T, trans_a=True).T
        d2 = np.maximum(np.sum(chunk * chunk, axis=1, keepdims=True) + ref_sq - 2.0 * chunk_ref, 0.0)
        knn_dists[start : start + 512] = np.sqrt(np.partition(d2, kth=k_nn, axis=1)[:, k_nn])
    med = float(np.median(knn_dists))
    mad = float(np.median(np.abs(knn_dists - med)))
    threshold = med + 4.0 * max(1.4826 * mad, 0.25 * med, 1e-6)
    mask = knn_dists <= threshold
    min_keep = max(2 * n_archetypes, min(n_samples, max(10, n_samples // 2)))
    if int(np.sum(mask)) < min_keep:
        order = np.argsort(knn_dists)
        return np.sort(order[:min_keep])
    return np.where(mask)[0]


@docs.dedent
class AA:
    r"""
    Archetypal Analysis approximates data points as a convex combination of a set of archetypes, which are themselves convex combinations of the data points.
    The goal is to find the best approximation for a given number of archetypes, representing the structure of the data in a lower-dimensional space.

    The model is defined as follows:

    .. math::

        \hat{X} = A B X = A Z

    where:
        - :math:`X \in \mathbb{R}^{N \times D}` is the data matrix, where :math:`N` is the number of samples and :math:`D` is the number of featurs.
        - :math:`A \in \mathbb{R}^{N \times K}` is the coefficient matrix mapping each data point to a convex combination of archetypes.
        - :math:`B \in \mathbb{R}^{K \times N}` is the coefficient matrix mapping each archetype to a convex combination of data points.
        - :math:`Z = B X` is the matrix containing the archetypes coordinates.

    The optimization problem minimalizes the residual sum of squares (RSS) :math:`\text{RSS} = \| X - A Z \|_F^2`
    subject to the constraints that :math:`A` and :math:`B` are non-negative and their rows sum to 1, ensuring convex combinations.

    Parameters
    ----------
    n_archetypes : int
        Number of archetypes to compute.
    %(init)s
    %(optim)s
    %(weight)s
    %(max_iter)s
    %(rel_tol)s
    %(early_stopping)s
    %(coreset_algorithm)s
    %(coreset_fraction)s
    %(coreset_size)s
    %(delta)s
    centering : bool, default `True`
        Whether to center the data by subtracting the feature means before optimization.
    scaling : bool, default `True`
        Whether to scale the data globally by dividing by the global norm before optimization.
    %(verbose)s
    %(seed)s
    optim_kwargs : dict
        Additional arguments that are passed to `compute_A` and `compute_B`.

    Attributes
    ----------
    optim_used : str
        Solver that the last completed `fit` used (`"active_set"`, `"projected_gradients"`, `"frank_wolfe"`, or
        `"regularized_nnls"`). It differs from `optim` only for `"auto"`.
    """

    def __init__(
        self,
        n_archetypes: int,
        init: str = DEFAULT_INIT,
        optim: str = DEFAULT_OPTIM,
        weight: None | str = DEFAULT_WEIGHT,
        max_iter: int = DEFAULT_MAX_ITER,
        rel_tol: float = DEFAULT_REL_TOL,
        early_stopping: bool = True,
        coreset_algorithm: None | str = None,
        coreset_fraction: float = 0.1,
        coreset_size: None | int = None,
        delta: float = 0.0,
        centering: bool = True,
        scaling: bool = True,
        verbose: bool = False,
        seed: int = 42,
        **optim_kwargs,
    ):
        normalized_optim = canonicalize_optim(optim)

        if isinstance(n_archetypes, bool) or not isinstance(n_archetypes, int | np.integer) or int(n_archetypes) < 2:
            raise ValueError(f"n_archetypes must be an integer >= 2, got {n_archetypes!r}.")
        if isinstance(max_iter, bool) or not isinstance(max_iter, int | np.integer) or int(max_iter) < 0:
            raise ValueError(f"max_iter must be a non-negative integer, got {max_iter!r}.")
        if (
            isinstance(rel_tol, bool)
            or not isinstance(rel_tol, int | float | np.number)
            or not np.isfinite(rel_tol)
            or not (0.0 < float(rel_tol) < 1.0)
        ):
            raise ValueError(f"rel_tol must be a finite float in (0, 1), got {rel_tol!r}.")
        if (
            isinstance(delta, bool)
            or not isinstance(delta, int | float | np.number)
            or not np.isfinite(delta)
            or not (0.0 <= float(delta) < 1.0)
        ):
            raise ValueError(f"delta must be in the interval [0, 1), got {delta!r}.")

        self.n_archetypes = int(n_archetypes)
        self.init = init
        self.optim = normalized_optim
        # solver used by the last fit; differs from `optim` only for "auto"
        self.optim_used: OPTIM_ALGS_TYPES = None  # type: ignore[assignment]
        self.weight = weight
        self.max_iter = int(max_iter)
        self.rel_tol = float(rel_tol)
        self.early_stopping = early_stopping
        self.coreset_algorithm = coreset_algorithm
        self.coreset_fraction = coreset_fraction
        self.coreset_size = coreset_size
        self.delta = float(delta)
        self.use_delta = self.delta > 0.0
        self.centering = centering
        self.scaling = scaling
        self.verbose = verbose
        self.seed = seed
        valid_optim_kwargs = {"derivative_max_iter", "line_search_max_iter", "rel_tol_ls", "rel_tol_conv"}
        unknown_optim_kwargs = set(optim_kwargs) - valid_optim_kwargs
        if unknown_optim_kwargs:
            unknown_str = ", ".join(sorted(unknown_optim_kwargs))
            raise TypeError(f"Unexpected optimizer keyword argument(s): {unknown_str}")
        self.optim_kwargs = optim_kwargs
        # NOTE: I don't want to use here type annotation np.ndarray: None | np.ndarray
        # because it makes little sense for downstream type checking
        self.A: np.ndarray = None  # type: ignore[assignment]
        self.B: np.ndarray = None  # type: ignore[assignment]
        self.Z: np.ndarray = None  # type: ignore[assignment]
        self.alpha: np.ndarray = None  # type: ignore[assignment]
        self.n_samples: int = None  # type: ignore[assignment]
        self.n_features: int = None  # type: ignore[assignment]
        self.RSS: float = None  # type: ignore[assignment]
        self.RSS_trace: np.ndarray = np.zeros(self.max_iter, dtype=np.float64)
        self.varexpl: float = None  # type: ignore[assignment]
        self.fitting_info: dict

        # checks
        if self.init not in INIT_ALGS:
            raise ValueError(f"Initialization method '{self.init}' is not supported. Must be one of {INIT_ALGS}.")

        if self.weight not in WEIGHT_ALGS:
            raise ValueError(f"Weighting method '{self.weight}' is not supported. Must be one of {WEIGHT_ALGS}.")

        if self.coreset_algorithm not in CORESET_ALGS:
            raise ValueError(
                f"Coreset algorithm '{self.coreset_algorithm}' is not supported. Must be one of {CORESET_ALGS}."
            )

        if self.coreset_algorithm and self.weight:
            raise ValueError(
                "It is not yet implemented to use robust archetypal analysis and coresets at the same time"
            )

        if self.coreset_size is not None:
            if isinstance(self.coreset_size, bool) or not isinstance(self.coreset_size, int | np.integer):
                raise ValueError(
                    f"coreset_size must be an integer >= n_archetypes ({self.n_archetypes}), got {self.coreset_size!r}."
                )
            if int(self.coreset_size) < self.n_archetypes:
                raise ValueError(
                    f"coreset_size ({int(self.coreset_size)}) must be >= n_archetypes ({self.n_archetypes})."
                )
            self.coreset_size = int(self.coreset_size)
        elif self.coreset_algorithm is not None:
            if (
                self.coreset_fraction is None
                or isinstance(self.coreset_fraction, bool)
                or not isinstance(self.coreset_fraction, int | float | np.number)
                or not np.isfinite(self.coreset_fraction)
                or not (0.0 < float(self.coreset_fraction) < 1.0)
            ):
                raise ValueError(f"coreset_fraction must be in the interval (0, 1), got {self.coreset_fraction!r}.")

        if self.use_delta:
            if not ((self.delta < 1.0) and (self.delta > 0.0)):
                raise ValueError("delta must be in the interval [0, 1)")

    def fit(self, X: np.ndarray):
        """
        Computes the archetypes and the RSS from the data X, which are stored
        in the corresponding attributes.

        Parameters
        ----------
        X : `np.ndarray`
            Data matrix with shape (n_samples, n_features).

        Returns
        -------
        self : AA
            The instance of the AA class, with computed archetypes and RSS stored as attributes.
        """
        X_in_arr = np.asarray(X)
        if X_in_arr.ndim != 2:
            raise ValueError(
                f"Expected 2D input matrix X with shape (n_samples, n_features), got shape {X_in_arr.shape}."
            )
        if X_in_arr.shape[1] < 1:
            raise ValueError("Input X must have at least 1 feature (n_features >= 1).")
        if X_in_arr.shape[0] < self.n_archetypes:
            raise ValueError(f"n_samples ({X_in_arr.shape[0]}) must be >= n_archetypes ({self.n_archetypes}).")
        X64_raw = np.asarray(X_in_arr, dtype=np.float64)
        if not bool(np.isfinite(X64_raw).all()):
            raise ValueError("Input X contains NaN or Inf values.")
        optim_used = resolve_optim(self.optim, n_features=X_in_arr.shape[1])
        max_blas_threads = 4 if (X_in_arr.shape[0] >= 8192 or (X_in_arr.shape[0] * X_in_arr.shape[1]) >= 200_000) else 2
        with _capped_threadpool_limits(max_blas_threads):
            # The solvers use SciPy's copy of OpenBLAS, and the few products in NumPy's copy don't need several threads
            _limit_openblas_if_cores_are_scarce(max_blas_threads, library="numpy.libs")
            return self._fit_impl(X_in_arr, X64_raw, optim_used)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Computes the archetypes from the data X and returns the archetype weights of X.

        Equivalent to calling `fit(X)` and reading the attribute `A`. The archetypes are stored in the attribute `Z`.

        Parameters
        ----------
        X : `np.ndarray`
            Data matrix with shape (n_samples, n_features).

        Returns
        -------
        np.ndarray
            The matrix A with shape (n_samples, n_archetypes).
        """
        return self.fit(X).A

    def _fit_impl(self, X: np.ndarray, X64_raw: np.ndarray, optim_used: OPTIM_ALGS_TYPES):
        n_samples, n_features = X.shape

        # set the initalization function
        if self.init == "uniform":
            initialize_B = _init_uniform
        elif self.init == "furthest_sum":
            initialize_B = _init_furthest_sum
        elif self.init == "plus_plus":
            initialize_B = _init_plus_plus
        else:
            raise NotImplementedError()

        # set the optimization functions
        if optim_used == "regularized_nnls":
            compute_A = _compute_A_regularized_nnls
            compute_B = _compute_B_regularized_nnls
        elif optim_used == "projected_gradients":
            compute_A = _compute_A_projected_gradients  # type: ignore[assignment]
            compute_B = _compute_B_projected_gradients  # type: ignore[assignment]
        elif optim_used == "frank_wolfe":
            compute_A = _compute_A_frank_wolfe  # type: ignore[assignment]
            compute_B = _compute_B_frank_wolfe  # type: ignore[assignment]
        elif optim_used == "active_set":
            compute_A = _compute_A_active_set  # type: ignore[assignment]
            compute_B = _compute_B_active_set  # type: ignore[assignment]
        else:
            raise NotImplementedError()

        # set the weight function
        if self.weight:
            if self.weight == "bisquare":
                compute_weights = compute_bisquare_weights
            elif self.weight == "huber":
                compute_weights = compute_huber_weights
            else:
                raise NotImplementedError()

        # Center and scale in float64 before float32 solver cast to preserve variance under large offsets
        X_in_arr = np.asarray(X)
        out_dtype = np.float32 if X_in_arr.dtype == np.float32 else np.float64
        X64_work = X64_raw.copy()
        rss_trace = np.zeros(self.max_iter, dtype=np.float64)

        if self.centering:
            if self.weight:
                feature_means64 = np.median(X64_work, axis=0, keepdims=True)
            else:
                feature_means64 = X64_work.mean(axis=0, keepdims=True)
            X64_work -= feature_means64
        else:
            feature_means64 = np.zeros((1, n_features), dtype=np.float64)

        if self.scaling:
            if self.weight:
                row_norms = np.linalg.norm(X64_work, axis=1)
                robust_scale = float(np.median(row_norms)) / np.sqrt(float(n_features))
                if robust_scale > 1e-30:
                    global_scale64 = robust_scale
                else:
                    raw_norm = float(np.linalg.norm(X64_work)) / np.sqrt(float(X64_work.size))
                    global_scale64 = raw_norm if raw_norm > 1e-30 else 1.0
            else:
                raw_norm = float(np.linalg.norm(X64_work)) / np.sqrt(float(X64_work.size))
                global_scale64 = raw_norm if raw_norm > 1e-30 else 1.0
            X64_work /= global_scale64
        else:
            global_scale64 = 1.0

        X = np.ascontiguousarray(X64_work, dtype=np.float32)
        X_raw = X.copy()

        # construct the coreset and initialize A
        if self.coreset_algorithm:
            coreset_size = (
                max(int(n_samples * self.coreset_fraction), self.n_archetypes)
                if self.coreset_size is None
                else int(self.coreset_size)
            )

            if self.coreset_algorithm == "standard":
                coreset_indices, W = construct_standard_coreset(X=X, coreset_size=coreset_size, seed=self.seed)
            elif self.coreset_algorithm == "lightweight_kmeans":
                coreset_indices, W = construct_lightweight_coreset(X=X, coreset_size=coreset_size, seed=self.seed)
            elif self.coreset_algorithm == "uniform":
                coreset_indices, W = construct_uniform_coreset(X=X, coreset_size=coreset_size, seed=self.seed)
            else:
                raise NotImplementedError()

            if self.verbose:
                print(f"coreset size = {coreset_size} | coreset flavor = {self.coreset_algorithm}")

            X = X[coreset_indices, :].copy()
            A = _init_A(n_samples=coreset_size, n_archetypes=self.n_archetypes, seed=self.seed)

        else:
            A = _init_A(n_samples=n_samples, n_archetypes=self.n_archetypes, seed=self.seed)

        # initialize B and the archetypes Z
        if self.weight:
            inlier_indices = _compute_robust_inlier_indices(X=X, n_archetypes=self.n_archetypes, seed=self.seed)
            X_inliers = np.ascontiguousarray(X[inlier_indices, :], dtype=np.float32)
            B_sub, sub_initial_indices = initialize_B(
                X=X_inliers, n_archetypes=self.n_archetypes, seed=self.seed, return_indices=True
            )
            inital_indices = [int(inlier_indices[i]) for i in sub_initial_indices]
            B = np.zeros((self.n_archetypes, X.shape[0]), dtype=np.float32)
            B[:, inlier_indices] = B_sub
            Z = np.ascontiguousarray(_matmul_fork_safe(B_sub, X_inliers), dtype=np.float32)
        else:
            B, inital_indices = initialize_B(X=X, n_archetypes=self.n_archetypes, seed=self.seed, return_indices=True)
            Z = np.ascontiguousarray(_matmul_fork_safe(B, X), dtype=np.float32)

        # initialize alpha if delta is non-zero
        if self.use_delta:
            alpha = np.ones(self.n_archetypes, dtype=np.float32)

        # initialize weights and invariant outer-loop sufficient-statistic scalars
        fixed_x_var: np.float64 | None = None
        fixed_norm_wx_sq: np.float64 | None = None
        as_dict_cache: tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None = None
        if self.weight:
            W = np.zeros(X.shape[0], dtype=np.float32)
            W[inlier_indices] = np.float32(1.0)
        elif self.coreset_algorithm:
            # if we use coreset we only have to weight X a single time
            WX = np.ascontiguousarray(W[:, None] * X, dtype=np.float32)  # same as np.diag(W) @ X
            fixed_x_var = _centered_mean_sq_f64(X)
            fixed_norm_wx_sq = _sum_sq_f64(WX)
            if optim_used == "active_set":
                x_mean64, Xc_norms_sq, x_scale, max_raw_norm_sq = _prepare_active_set_B_dict_jit(X)
                as_dict_cache = (X, x_mean64, Xc_norms_sq, x_scale, max_raw_norm_sq)
        else:
            fixed_x_var = _centered_mean_sq_f64(X)
            fixed_norm_wx_sq = _sum_sq_f64(X)
            if optim_used == "active_set":
                x_mean64, Xc_norms_sq, x_scale, max_raw_norm_sq = _prepare_active_set_B_dict_jit(X)
                as_dict_cache = (X, x_mean64, Xc_norms_sq, x_scale, max_raw_norm_sq)

        RSS = float(_sum_sq_f64(X))

        def _update_A_robust(
            X_all: np.ndarray, Z_curr: np.ndarray, A_curr: np.ndarray, W_curr: np.ndarray
        ) -> np.ndarray:
            active_mask = W_curr >= np.float32(0.1)
            if bool(np.all(active_mask)) or not bool(np.any(active_mask)):
                A_next = compute_A(X=X_all, Z=Z_curr, A=A_curr, **self.optim_kwargs)
            else:
                A_next = A_curr.copy()
                A_next[active_mask] = compute_A(
                    X=np.ascontiguousarray(X_all[active_mask], dtype=np.float32),
                    Z=Z_curr,
                    A=np.ascontiguousarray(A_curr[active_mask], dtype=np.float32),
                    **self.optim_kwargs,
                )
                inactive_mask = ~active_mask
                A_next[inactive_mask] = compute_A(
                    X=np.ascontiguousarray(X_all[inactive_mask], dtype=np.float32),
                    Z=Z_curr,
                    A=np.ascontiguousarray(A_curr[inactive_mask], dtype=np.float32),
                    **self.optim_kwargs,
                )
            diff_old64 = X_all.astype(np.float64) - _matmul_fork_safe(A_curr, Z_curr).astype(np.float64)
            diff_new64 = X_all.astype(np.float64) - _matmul_fork_safe(A_next, Z_curr).astype(np.float64)
            r_old_sq = np.einsum("ij,ij->i", diff_old64, diff_old64)
            r_new_sq = np.einsum("ij,ij->i", diff_new64, diff_new64)
            return np.ascontiguousarray(np.where((r_new_sq <= r_old_sq)[:, None], A_next, A_curr), dtype=np.float32)

        convergence_flag = False
        n_steps_run = 0
        last_iter: int | None = None
        if self.weight and self.max_iter > 0:
            A = _update_A_robust(X_all=X, Z_curr=Z, A_curr=A, W_curr=W)
            R_curr = X.astype(np.float64) - _matmul_fork_safe(A, Z).astype(np.float64)
            robust_step_rel_deltas = np.zeros(self.max_iter, dtype=np.float64)

        for n_iter in range(self.max_iter):
            n_steps_run = n_iter + 1
            last_iter = n_iter
            if self.weight:
                r_prev = np.sqrt(np.einsum("ij,ij->i", R_curr, R_curr))
                s_iter = _estimate_residual_scale(r_prev)
                W_iter_arr, loss_before = compute_weights(R_curr, return_loss=True, scale=s_iter)
                W_iter = np.asarray(W_iter_arr, dtype=np.float32)
                if self.weight == "bisquare":
                    cand_indices = np.where(W_iter > np.float32(0.0))[0]
                else:
                    # Huber weight >= 1.345 / (6 * 0.6745) corresponds to ||r_n||_2 <= 6 * scale
                    cand_indices = np.where(W_iter >= np.float32(1.345 / (6.0 * 0.6745)))[0]
                if cand_indices.size < self.n_archetypes:
                    cand_indices = inlier_indices
                X_cand = np.ascontiguousarray(X[cand_indices, :], dtype=np.float32)
                B_cand = B[:, cand_indices].copy()
                b_kept_mass = float(B_cand.sum())
                support_evicted = b_kept_mass < (float(self.n_archetypes) - 1e-4)
                b_row_sums = B_cand.sum(axis=1, keepdims=True)
                B_cand = np.ascontiguousarray(
                    np.where(b_row_sums > 1e-8, B_cand / np.maximum(b_row_sums, 1e-8), 1.0 / float(cand_indices.size)),
                    dtype=np.float32,
                )
                # Keep ALL N observations in weighted targets WX_all and design WA_all, restricting only dictionary X_cand
                sqrt_w_all = np.sqrt(W_iter)[:, None].astype(np.float32)
                WX_all = np.ascontiguousarray(sqrt_w_all * X, dtype=np.float32)
                WA_all = np.ascontiguousarray(sqrt_w_all * A, dtype=np.float32)
                if self.use_delta:
                    B_cand_new = compute_B(X=X_cand, WX=WX_all, A=WA_all, B=B_cand, alpha=alpha, **self.optim_kwargs)
                    alpha_new = _compute_alpha(
                        X=X_cand,
                        WX=WX_all,
                        B=B_cand_new,
                        A=WA_all,
                        alpha=alpha,
                        delta=self.delta,
                        **self.optim_kwargs,
                    )
                    Z_cand = np.ascontiguousarray(
                        _matmul_fork_safe(alpha_new[:, None] * B_cand_new, X_cand), dtype=np.float32
                    )
                else:
                    B_cand_new = compute_B(X=X_cand, WX=WX_all, A=WA_all, B=B_cand, **self.optim_kwargs)
                    alpha_new = None
                    Z_cand = np.ascontiguousarray(_matmul_fork_safe(B_cand_new, X_cand), dtype=np.float32)
                A_cand = _update_A_robust(X_all=X, Z_curr=Z_cand, A_curr=A, W_curr=W_iter)
                R_cand = X.astype(np.float64) - _matmul_fork_safe(A_cand, Z_cand).astype(np.float64)
                _, loss_after = compute_weights(R_cand, return_loss=True, scale=s_iter)
                if support_evicted or (loss_after <= loss_before + 1e-6 * max(loss_before, 1.0)):
                    A = A_cand
                    B.fill(0.0)
                    B[:, cand_indices] = B_cand_new
                    if self.use_delta and alpha_new is not None:
                        alpha = alpha_new
                    Z = Z_cand
                    R_curr = R_cand
                    rel_step = (loss_after - loss_before) / max(loss_before, 1.0)
                    robust_step_rel_deltas[n_iter] = min(rel_step, 0.0) if not support_evicted else -abs(rel_step)
                else:
                    A = _update_A_robust(X_all=X, Z_curr=Z, A_curr=A, W_curr=W_iter)
                    R_curr = X.astype(np.float64) - _matmul_fork_safe(A, Z).astype(np.float64)
                    _, loss_a_only = compute_weights(R_curr, return_loss=True, scale=s_iter)
                    robust_step_rel_deltas[n_iter] = min((loss_a_only - loss_before) / max(loss_before, 1.0), 0.0)
                W_post, post_loss = compute_weights(R_curr, return_loss=True)
                W = np.asarray(W_post, dtype=np.float32)
                RSS = float(post_loss)

            elif self.coreset_algorithm:
                # compute A using the unweighted data X, because optimal A is the same if we consider the weights or not
                A = compute_A(X=X, Z=Z, A=A, **self.optim_kwargs)
                WA = np.ascontiguousarray(W[:, None] * A, dtype=np.float32)
                if optim_used == "regularized_nnls":
                    if self.use_delta:
                        B = compute_B(X=X, WX=WX, A=WA, B=B, alpha=alpha, **self.optim_kwargs)
                        alpha = _compute_alpha(
                            X=X, WX=WX, B=B, A=WA, alpha=alpha, delta=self.delta, **self.optim_kwargs
                        )
                        Z = _matmul_BX_f32(B, X, alpha=alpha)
                    else:
                        B = compute_B(X=X, WX=WX, A=WA, B=B, **self.optim_kwargs)
                        Z = _matmul_BX_f32(B, X)
                    RSS = float(_compute_RSS_AZ(X=WX, A=WA, Z=Z))
                else:
                    b_extra: dict = {}
                    if optim_used == "projected_gradients":
                        b_extra["x_var"] = fixed_x_var
                    elif optim_used == "active_set":
                        b_extra["dict_cache"] = as_dict_cache
                    b_stats_unscaled = _compute_B_sufficient_stats_f64(WA, WX, precomputed_norm_wx_sq=fixed_norm_wx_sq)
                    if self.use_delta:
                        if optim_used == "active_set":
                            b_stats_for_B = b_stats_unscaled
                        else:
                            a64 = np.asarray(alpha, dtype=np.float64)
                            b_stats_for_B = (
                                np.ascontiguousarray((a64[:, None] * a64[None, :]) * b_stats_unscaled[0]),
                                np.ascontiguousarray(a64[:, None] * b_stats_unscaled[1]),
                                b_stats_unscaled[2],
                            )
                        B = compute_B(
                            X=X, WX=WX, A=WA, B=B, alpha=alpha, b_stats=b_stats_for_B, **b_extra, **self.optim_kwargs
                        )
                        alpha = _compute_alpha(
                            X=X,
                            WX=WX,
                            B=B,
                            A=WA,
                            alpha=alpha,
                            delta=self.delta,
                            b_stats=b_stats_unscaled,
                            **self.optim_kwargs,
                        )
                        Z = _matmul_BX_f32(B, X, alpha=alpha)
                    else:
                        B = compute_B(X=X, WX=WX, A=WA, B=B, b_stats=b_stats_unscaled, **b_extra, **self.optim_kwargs)
                        Z = _matmul_BX_f32(B, X)
                    RSS = _eval_rss_from_b_stats(Z=Z, WX=WX, A_target=WA, b_stats=b_stats_unscaled)

            else:
                # NOTE: For the optimization of alpha nothing changes if we use delta, except that Z = diag(a) B X
                A = compute_A(X=X, Z=Z, A=A, **self.optim_kwargs)
                if optim_used == "regularized_nnls":
                    if self.use_delta:
                        B = compute_B(X=X, WX=X, A=A, B=B, alpha=alpha, **self.optim_kwargs)
                        alpha = _compute_alpha(X=X, WX=X, B=B, A=A, alpha=alpha, delta=self.delta, **self.optim_kwargs)
                        Z = _matmul_BX_f32(B, X, alpha=alpha)
                    else:
                        B = compute_B(X=X, WX=X, A=A, B=B, **self.optim_kwargs)
                        Z = _matmul_BX_f32(B, X)
                    RSS = float(_compute_RSS_AZ(X=X, A=A, Z=Z))
                else:
                    b_extra = {}
                    if optim_used == "projected_gradients":
                        b_extra["x_var"] = fixed_x_var
                    elif optim_used == "active_set":
                        b_extra["dict_cache"] = as_dict_cache
                    b_stats_unscaled = _compute_B_sufficient_stats_f64(A, X, precomputed_norm_wx_sq=fixed_norm_wx_sq)
                    if self.use_delta:
                        if optim_used == "active_set":
                            b_stats_for_B = b_stats_unscaled
                        else:
                            a64 = np.asarray(alpha, dtype=np.float64)
                            b_stats_for_B = (
                                np.ascontiguousarray((a64[:, None] * a64[None, :]) * b_stats_unscaled[0]),
                                np.ascontiguousarray(a64[:, None] * b_stats_unscaled[1]),
                                b_stats_unscaled[2],
                            )
                        B = compute_B(
                            X=X, WX=X, A=A, B=B, alpha=alpha, b_stats=b_stats_for_B, **b_extra, **self.optim_kwargs
                        )
                        alpha = _compute_alpha(
                            X=X,
                            WX=X,
                            B=B,
                            A=A,
                            alpha=alpha,
                            delta=self.delta,
                            b_stats=b_stats_unscaled,
                            **self.optim_kwargs,
                        )
                        Z = _matmul_BX_f32(B, X, alpha=alpha)
                    else:
                        B = compute_B(X=X, WX=X, A=A, B=B, b_stats=b_stats_unscaled, **b_extra, **self.optim_kwargs)
                        Z = _matmul_BX_f32(B, X)
                    RSS = _eval_rss_from_b_stats(Z=Z, WX=X, A_target=A, b_stats=b_stats_unscaled)

            # Check for convergence
            rss_trace[n_iter] = float(RSS)
            max_window = min(n_iter, 20)
            if self.weight:
                win_start = max(0, n_iter - 19)
                rel_delta_RSS_mean_last_n = float(np.mean(robust_step_rel_deltas[win_start : (n_iter + 1)]))
            elif n_iter > 0:
                prev_slice = rss_trace[(n_iter - max_window) : n_iter]
                curr_slice = rss_trace[(n_iter - max_window + 1) : (n_iter + 1)]
                denom = np.where(prev_slice > 0.0, prev_slice, 1.0)
                rel_delta_RSS_mean_last_n = float(np.mean((curr_slice - prev_slice) / denom))
            else:
                rel_delta_RSS_mean_last_n = np.nan
            if self.verbose:
                print(
                    f"\riter: {n_iter} | RSS: {RSS:.3f} | rel_delta_RSS: {rel_delta_RSS_mean_last_n:.6f}",
                    end="",
                    flush=True,
                )
            if np.isnan(RSS) or np.isinf(RSS):
                print("\nWarning: RSS is NaN or Inf. Stopping optimization.")
                break

            if (n_iter >= MIN_ITERATIONS) and self.early_stopping:
                if (RSS == 0.0) or (np.abs(rel_delta_RSS_mean_last_n) < self.rel_tol):
                    convergence_flag = True
                    break
        if self.verbose and last_iter is not None:
            message = (
                f"\nAlgorithm converged after {last_iter} iterations."
                if convergence_flag
                else f"\nAlgorithm did not converge after {last_iter} iterations."
            )
            print(message)

        if self.coreset_algorithm:
            Z_f32 = _matmul_BX_f32(B, X, alpha=alpha if self.use_delta else None)
            B_full = np.zeros((self.n_archetypes, n_samples), dtype=np.float32)
            np.add.at(B_full.T, coreset_indices, B.T)
            B = B_full
            Z = Z_f32
            A = _init_A(n_samples=n_samples, n_archetypes=self.n_archetypes, seed=self.seed)
            if optim_used == "active_set":
                A = _compute_A_active_set(
                    X=X_raw,
                    Z=Z_f32,
                    A=A,
                    **self.optim_kwargs,
                )
            elif optim_used == "frank_wolfe":
                fw_kwargs = dict(self.optim_kwargs)
                fw_kwargs["derivative_max_iter"] = max(int(fw_kwargs.get("derivative_max_iter", 200)), 200)
                A = _compute_A_frank_wolfe(
                    X=X_raw,
                    Z=Z_f32,
                    A=A,
                    **fw_kwargs,
                )
            else:
                pg_kwargs = dict(self.optim_kwargs)
                pg_kwargs["derivative_max_iter"] = max(int(pg_kwargs.get("derivative_max_iter", 200)), 200)
                A = _compute_A_projected_gradients(
                    X=X_raw,
                    Z=Z_f32,
                    A=A,
                    **pg_kwargs,
                )
        elif (not self.weight) and self.max_iter > 0:
            # Refresh A against the final post-B archetypes Z so returned A and Z are mutually consistent
            A = compute_A(X=X, Z=Z, A=A, **self.optim_kwargs)

        # Finalize robust convex projections A and weights W when max_iter == 0
        if self.weight and self.max_iter == 0:
            A = _update_A_robust(X_all=X, Z_curr=Z, A_curr=A, W_curr=W)
            W = np.asarray(compute_weights(X - _matmul_fork_safe(A, Z)), dtype=np.float32)

        Z64_out = Z.astype(np.float64) * global_scale64 + feature_means64
        Z_out = np.ascontiguousarray(Z64_out, dtype=out_dtype)
        if out_dtype == np.float64:
            A64_pos = np.maximum(A.astype(np.float64), 0.0)
            a_sums = A64_pos.sum(axis=1, keepdims=True)
            A_out = np.ascontiguousarray(
                np.where(a_sums > 0.0, A64_pos / np.maximum(a_sums, 1e-30), 1.0 / float(self.n_archetypes)),
                dtype=np.float64,
            )
        else:
            A_out = A

        # save the output (centered TSS per methods Eq. 39, evaluated in float64 on raw input)
        X_centered64 = X64_raw - X64_raw.mean(axis=0, keepdims=True)
        TSS = float(np.sum(X_centered64 * X_centered64))
        diff_full64 = X64_raw - _matmul_fork_safe(A_out.astype(np.float64), Z_out.astype(np.float64))
        RSS = float(np.sum(diff_full64 * diff_full64))
        self.n_samples = n_samples
        self.n_features = n_features
        self.optim_used = optim_used
        self.RSS = RSS
        raw_scale_sq = float(np.sum(X64_raw * X64_raw))
        tss_zero_tol = max(1e-300, 1e-25 * raw_scale_sq)
        rss_zero_tol = max(1e-290, 1e-11 * raw_scale_sq)
        if TSS > tss_zero_tol:
            self.varexpl = (TSS - RSS) / TSS
        else:
            self.varexpl = 1.0 if RSS <= rss_zero_tol else 0.0
        self.Z = Z_out
        self.A = A_out
        self.B = B
        if self.use_delta:
            self.alpha = alpha
        if self.weight or self.coreset_algorithm:
            self.W = W
        self.RSS_trace = rss_trace[:n_steps_run]
        self.fitting_info = {
            "conv": convergence_flag if self.max_iter > 0 else None,
            "n_iter": last_iter if self.max_iter > 0 else None,
            "coreset_indices": coreset_indices if self.coreset_algorithm else None,
            "weights": W if (self.coreset_algorithm or self.weight) else None,
            "inital_indices": inital_indices,
        }
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Computes the best convex approximation A of X by the archetypes Z.

        Parameters
        ----------
        X : `np.ndarray`
            Data matrix with shape (n_samples, n_features).

        Returns
        -------
        np.ndarray
            The matrix A with shape (n_samples, n_archetypes).
        """
        if self.Z is None:
            raise ValueError("AA model has not been fitted yet. Call `fit` before `transform`.")
        X64 = np.asarray(X, dtype=np.float64)
        Z64 = np.asarray(self.Z, dtype=np.float64)
        if X64.ndim != 2 or X64.shape[1] != Z64.shape[1]:
            raise ValueError(
                f"Expected 2D input X with {Z64.shape[1]} features matching fitted archetypes, got shape {X64.shape}."
            )
        if not bool(np.isfinite(X64).all()):
            raise ValueError("Input X contains NaN or Inf values.")
        if not bool(np.isfinite(Z64).all()):
            raise ValueError("Fitted archetypes Z contain NaN or Inf values.")
        if X64.shape[0] == 0:
            return np.empty((0, self.n_archetypes), dtype=np.float32)
        # Center and scale relative to Z in float64 before float32 solver dispatch for translation/scale invariance
        z_mean = Z64.mean(axis=0, keepdims=True)
        Z_centered = Z64 - z_mean
        X_centered = X64 - z_mean
        z_scale = float(np.linalg.norm(Z_centered)) / np.sqrt(float(Z_centered.size))
        max_rel_dist = 1e5
        row_max_abs = np.max(np.abs(X_centered), axis=1, keepdims=True)
        if z_scale > 1e-150:
            Z_centered /= z_scale
            thresh = np.inf if z_scale > 1e290 else (max_rel_dist * z_scale)
            far_mask = row_max_abs > thresh
            if bool(np.any(far_mask)):
                X_pre = X_centered / np.where(far_mask, row_max_abs, 1.0)
                unit_dirs = X_pre / np.maximum(np.linalg.norm(X_pre, axis=1, keepdims=True), 1e-300)
                X_centered = np.where(far_mask, unit_dirs * max_rel_dist, X_centered / z_scale)
            else:
                X_centered /= z_scale
        else:
            far_mask = row_max_abs > max_rel_dist
            if bool(np.any(far_mask)):
                X_pre = X_centered / np.where(far_mask, row_max_abs, 1.0)
                unit_dirs = X_pre / np.maximum(np.linalg.norm(X_pre, axis=1, keepdims=True), 1e-300)
                X_centered = np.where(far_mask, unit_dirs * max_rel_dist, X_centered)
        X_arr = np.ascontiguousarray(X_centered, dtype=np.float32)
        Z_arr = np.ascontiguousarray(Z_centered, dtype=np.float32)
        n_query = X_arr.shape[0]
        if n_query >= 2048 or X_arr.size >= 50_000:
            max_blas_threads = 4 if (n_query >= 8192 or X_arr.size >= 200_000) else 2
            with _capped_threadpool_limits(max_blas_threads):
                return self._transform_dispatch(X_arr, Z_arr)
        return self._transform_dispatch(X_arr, Z_arr)

    def _transform_dispatch(self, X_arr: np.ndarray, Z_arr: np.ndarray) -> np.ndarray:
        n_query = X_arr.shape[0]
        A = np.full((n_query, self.n_archetypes), 1.0 / float(self.n_archetypes), dtype=np.float32)
        # resolved here, so that models with manually set archetypes also work
        solver = resolve_optim(self.optim, n_features=Z_arr.shape[1])
        if solver == "regularized_nnls":
            return _compute_A_regularized_nnls(X=X_arr, Z=Z_arr, A=A)
        elif solver == "projected_gradients":
            return _compute_A_projected_gradients(X=X_arr, Z=Z_arr, A=A, **self.optim_kwargs)
        elif solver == "frank_wolfe":
            return _compute_A_frank_wolfe(X=X_arr, Z=Z_arr, A=A, **self.optim_kwargs)
        elif solver == "active_set":
            return _compute_A_active_set(X=X_arr, Z=Z_arr, A=A, **self.optim_kwargs)
        else:
            raise NotImplementedError()
