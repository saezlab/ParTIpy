from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from typing import Any, cast

import anndata
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import cdist
from tqdm import tqdm

from ._cache import (
    _DEPENDENT_RESULTS,
    _belongs_to_fit,
    _describe_data_change,
    _extract_obsm_array,
    _get_current_fit,
    _get_n_restarts,
    _get_stored,
    _has_same_cells,
    _hash_coordinates,
    _remove_results,
    _resolve_n_restarts,
    _show_messages_once,
    _store_result,
    _warn,
    _warn_if_fit_is_outdated,
    _warn_if_tables_are_outdated,
    _weights_of_current_cells,
)
from ._docs import docs
from ._threading import _capped_threadpool_limits, _resolve_n_jobs
from .arch import AA
from .io import ensure_archetype_config_keys
from .schema import (
    CORESET_ALGS,
    CORESET_ALGS_TYPES,
    DEFAULT_INIT,
    DEFAULT_MAX_ITER,
    DEFAULT_OPTIM,
    DEFAULT_REL_TOL,
    DEFAULT_WEIGHT,
    INIT_ALG_TYPES,
    INIT_ALGS,
    OPTIM_ALGS_TYPES,
    WEIGHT_ALGS,
    WEIGHT_ALGS_TYPES,
    ArchetypeConfig,
    query_configs_by_signature,
    resolve_optim,
)
from .selection import compute_IC


def set_obsm(
    adata: anndata.AnnData, obsm_key: str, n_dimensions: int | np.integer | Iterable[int | np.integer]
) -> None:
    """
    Sets the `obsm` key and dimensionality to be used as input for archetypal analysis (AA).

    This function verifies that the specified `obsm_key` exists in `adata.obsm` and that the
    requested number of dimensions does not exceed the available dimensions in that matrix.
    The configuration is stored in `adata.uns["AA_config"]`.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object containing single-cell data. The specified `obsm_key` should refer to
        a matrix in `adata.obsm` to be used as input for AA.

    obsm_key : str
        Key in `adata.obsm` pointing to the matrix to be used for AA.

    n_dimensions : int | list[int]
        Number of dimensions to retain from `adata.obsm[obsm_key]`. Must be less than or equal
        to the number of columns in that matrix.

    Returns
    -------
    None
        The AA configuration is stored in `adata.uns["AA_config"]`.
    """
    if obsm_key not in adata.obsm:
        raise ValueError(f"'{obsm_key}' not found in adata.obsm. Available keys are: {list(adata.obsm.keys())}")

    obsm_matrix = _extract_obsm_array(adata, obsm_key)
    available_dim = int(obsm_matrix.shape[1])

    if isinstance(n_dimensions, bool):
        raise TypeError("`n_dimensions` must be an integer or an iterable of integers, not bool.")
    if isinstance(n_dimensions, int | np.integer):
        n_dim = int(n_dimensions)
        if n_dim < 1:
            raise ValueError(f"Requested {n_dim} dimensions from '{obsm_key}', but at least 1 is required.")
        if n_dim > available_dim:
            raise ValueError(f"Requested {n_dim} dimensions from '{obsm_key}', but only {available_dim} are available.")
        resolved_dimensions = list(range(n_dim))
    else:
        resolved_dimensions = []
        for d in n_dimensions:
            if isinstance(d, bool) or not isinstance(d, int | np.integer):
                raise TypeError("All entries in `n_dimensions` must be integers.")
            resolved_dimensions.append(int(d))
        if len(resolved_dimensions) == 0:
            raise ValueError("`n_dimensions` must contain at least one dimension index.")
        if min(resolved_dimensions) < 0 or max(resolved_dimensions) >= available_dim:
            raise ValueError(
                f"Requested dimension indices {resolved_dimensions} are out of bounds for '{obsm_key}' with {available_dim} columns."
            )
        if len(set(resolved_dimensions)) != len(resolved_dimensions):
            raise ValueError("`n_dimensions` must not contain duplicate dimension indices.")

    if "AA_config" in adata.uns:
        print('Warning: "AA_config" already exists in adata.uns and will be overwritten.')

    adata.uns["AA_config"] = {
        "obsm_key": obsm_key,
        "n_dimensions": resolved_dimensions,
    }


def _validate_aa_results(adata: anndata.AnnData) -> None:
    """
    Validates that the result from Archetypal Analysis is present in the AnnData object.

    Parameters
    ----------
    adata : anndata.AnnData
        Annotated data matrix.

    Raises
    ------
    ValueError
        If the archetypal analysis result is not found in `adata.uns["AA_results"]`.
    """
    if "AA_results" not in adata.uns:
        raise ValueError(
            "Result from Archetypal Analysis not found in `adata.uns['AA_results']`. "
            "Please run the AA() function first."
        )


def _validate_aa_config(adata: anndata.AnnData) -> None:
    """
    Validates that the AnnData object is properly configured for archetypal analysis (AA).

    This function checks that:
    - `adata.uns["AA_config"]` exists,
    - it contains the keys "obsm_key" and "n_dimensions",
    - the specified `obsm_key` exists in `adata.obsm`,
    - and that the requested number of dimensions does not exceed the available dimensions.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object expected to contain AA configuration in `adata.uns["AA_config"]`.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the configuration is missing, incomplete, or inconsistent with the contents of `adata.obsm`.
    """
    if "AA_config" not in adata.uns:
        raise ValueError("AA configuration not found in `adata.uns['AA_config']`.")

    config = adata.uns["AA_config"]

    if not isinstance(config, dict):
        raise ValueError("`adata.uns['AA_config']` must be a dictionary.")

    required_keys = {"obsm_key", "n_dimensions"}
    missing = required_keys - config.keys()
    if missing:
        raise ValueError(f"Missing keys in `aa_config`: {missing}")

    obsm_key = config["obsm_key"]
    n_dimensions = config["n_dimensions"]

    if obsm_key not in adata.obsm:
        raise ValueError(f"'{obsm_key}' not found in `adata.obsm`. Available keys: {list(adata.obsm.keys())}")

    available_dim = int(_extract_obsm_array(adata, obsm_key).shape[1])
    if len(n_dimensions) == 0:
        raise ValueError(f"Configured `n_dimensions` for `adata.obsm['{obsm_key}']` must not be empty.")
    if min(n_dimensions) < 0 or max(n_dimensions) >= available_dim:
        raise ValueError(
            f"Configured dimension indices ({min(n_dimensions)}..{max(n_dimensions)}) are out of bounds for available dimensions ({available_dim}) in `adata.obsm['{obsm_key}']`."
        )
    if len(set(n_dimensions)) != len(n_dimensions):
        raise ValueError(
            f"Configured `n_dimensions` for `adata.obsm['{obsm_key}']` must not contain duplicate dimension indices."
        )


def _validate_n_archetype_list(
    *,
    min_k: int | np.integer | None,
    max_k: int | np.integer | None,
    n_archetypes_list: int | np.integer | Iterable[int | np.integer] | None,
    default_range: range,
) -> list[int]:
    deprecated_bounds_used = min_k is not None or max_k is not None

    if n_archetypes_list is not None:
        if deprecated_bounds_used:
            warnings.warn(
                "`min_k` and `max_k` are deprecated and ignored when `n_archetypes_list` is provided.",
                DeprecationWarning,
                stacklevel=3,
            )
        if isinstance(n_archetypes_list, bool):
            raise TypeError("`n_archetypes_list` must be an integer or an iterable of integers, not bool.")
        values: list[Any] = (
            [int(n_archetypes_list)] if isinstance(n_archetypes_list, int | np.integer) else list(n_archetypes_list)
        )
    else:
        if deprecated_bounds_used:
            warnings.warn(
                "`min_k` and `max_k` are deprecated. Use `n_archetypes_list` instead.",
                DeprecationWarning,
                stacklevel=3,
            )
            if min_k is None or max_k is None:
                raise ValueError("Both `min_k` and `max_k` must be provided when using the deprecated arguments.")
            min_k_int, max_k_int = int(min_k), int(max_k)
            if min_k_int < 2:
                raise ValueError("`min_k` must be at least 2.")
            if max_k_int < min_k_int:
                raise ValueError("`max_k` must be greater than or equal to `min_k`.")
            values = list(range(min_k_int, max_k_int + 1))
        else:
            values = list(default_range)

    if not values:
        raise ValueError("`n_archetypes_list` must contain at least one archetype count.")

    seen: set[int] = set()
    unique_values: list[int] = []
    for k_val in values:
        if isinstance(k_val, bool) or not isinstance(k_val, int | np.integer):
            raise TypeError("All entries in `n_archetypes_list` must be integers.")
        k_int = int(k_val)
        if k_int in seen:
            continue
        if k_int < 2:
            raise ValueError("All entries in `n_archetypes_list` must be >= 2.")
        seen.add(k_int)
        unique_values.append(k_int)

    return unique_values


def _normalize_init_literal(init_value: str | None) -> INIT_ALG_TYPES:
    resolved = init_value if init_value is not None else DEFAULT_INIT
    if resolved not in INIT_ALGS:
        raise ValueError(f"Initialization method '{resolved}' is not supported. Must be one of {INIT_ALGS}.")
    return cast(INIT_ALG_TYPES, resolved)


def _normalize_weight_literal(weight_value: str | None) -> WEIGHT_ALGS_TYPES:
    resolved = weight_value if weight_value is not None else DEFAULT_WEIGHT
    if resolved not in WEIGHT_ALGS:
        raise ValueError(f"Weighting method '{resolved}' is not supported. Must be one of {WEIGHT_ALGS}.")
    return cast(WEIGHT_ALGS_TYPES, resolved)


def _normalize_coreset_literal(coreset_value: str | None) -> CORESET_ALGS_TYPES:
    if coreset_value is None:
        return None
    if coreset_value not in CORESET_ALGS:
        raise ValueError(f"Coreset algorithm '{coreset_value}' is not supported. Must be one of {CORESET_ALGS}.")
    return cast(CORESET_ALGS_TYPES, coreset_value)


def _resolve_coreset_fraction_and_size(
    coreset_fraction: float | None,
    coreset_size: int | None,
) -> tuple[float | None, int | None]:
    if coreset_fraction is None and coreset_size is None:
        return 0.1, None
    return coreset_fraction, coreset_size


def _normalize_optim_literal(optim_value: str | None, n_features: int) -> OPTIM_ALGS_TYPES:
    return resolve_optim(optim_value if optim_value is not None else DEFAULT_OPTIM, n_features=n_features)


@docs.dedent
@_show_messages_once
def compute_selection_metrics(
    adata: anndata.AnnData,
    min_k: int | np.integer | None = None,
    max_k: int | np.integer | None = None,
    n_archetypes_list: int | np.integer | Iterable[int | np.integer] | None = None,
    n_restarts: int | None = None,
    init: str | None = None,
    optim: str | None = None,
    weight: None | str = None,
    max_iter: int | None = None,
    early_stopping: bool = True,
    rel_tol: float | None = None,
    coreset_algorithm: None | str = None,
    coreset_fraction: float | None = None,
    coreset_size: None | int = None,
    delta: float = 0.0,
    seed: int = 42,
    save_to_anndata: bool = True,
    return_result: bool = False,
    verbose: bool = False,
    force_recompute: bool = False,
    *,
    n_jobs: int | None = None,
    **optim_kwargs,
) -> None | pd.DataFrame:
    """
    Compute selection diagnostics for Archetypal Analysis (AA) across different archetype counts.

    This function fits AA models for each value in `n_archetypes_list`, optionally across multiple restarts,
    and records variance explained, information criterion, and residual sum of squares. Results are cached in
    `adata.uns["AA_selection_metrics"]` keyed by the AA optimization configuration, and the corresponding AA fits
    are stored in `adata.uns["AA_results"]` via :func:`~partipy.compute_archetypes`. Metrics that are already stored are
    used again if they describe the stored fit, and if this fit can be used, too.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object containing the matrix configured through `set_obsm`.
    min_k : int | None, optional
        Deprecated. Minimum number of archetypes to test. Use `n_archetypes_list` instead.
    max_k : int | None, optional
        Deprecated. Maximum number of archetypes to test. Use `n_archetypes_list` instead.
    n_archetypes_list : int | list[int] | None, optional
        Number(s) of archetypes to evaluate. Defaults to `range(2, 11)` when not provided.
    n_restarts : int | None, default `None`
        Number of random restarts per archetype count. `None` uses stored fits whatever their number of restarts is, and
        runs 5 restarts for new ones. With a number, stored fits with fewer restarts are replaced.
    %(init)s
    %(optim)s
    %(weight)s
    %(max_iter)s
    %(early_stopping)s
    %(rel_tol)s
    %(coreset_algorithm)s
    %(coreset_fraction)s
    %(coreset_size)s
    %(delta)s
    %(seed)s
    save_to_anndata : bool, default `True`
        Whether to cache the results in the AnnData object.
    return_result : bool, default `False`
        If True, return the aggregated results DataFrame.
    verbose : bool, default `False`
        Whether to run AA in verbose mode.
    force_recompute : bool, default `False`
        Fit the archetypes and compute the metrics again, even if the stored results can be used.
    n_jobs : int | None, default `None`
        Number of parallel restart workers. `None` uses up to 4 workers (or `PARTIPY_N_JOBS`); `-1` uses all available cores.
    **optim_kwargs :
        Additional keyword arguments forwarded to the `AA` class.

    Returns
    -------
    None | pandas.DataFrame
        Returns None unless `return_result` is True, in which case the aggregated DataFrame is returned.
        Cached per-configuration tables can later be concatenated via :func:`~partipy.summarize_aa_metrics`.
    """
    _validate_aa_config(adata=adata)

    if n_restarts is not None and n_restarts < 1:
        raise ValueError("`n_restarts` must be at least 1.")
    _resolve_n_jobs(n_jobs, n_tasks=1)  # only to check `n_jobs`

    n_archetypes_seq = _validate_n_archetype_list(
        min_k=min_k,
        max_k=max_k,
        n_archetypes_list=n_archetypes_list,
        default_range=range(2, 11),
    )

    obsm_key = adata.uns["AA_config"]["obsm_key"]
    n_dimensions = adata.uns["AA_config"]["n_dimensions"]
    X = _extract_obsm_array(adata, obsm_key, n_dimensions)

    init = _normalize_init_literal(init)
    optim = _normalize_optim_literal(optim, n_features=len(n_dimensions))
    weight = _normalize_weight_literal(weight)
    coreset_algorithm = _normalize_coreset_literal(coreset_algorithm)
    coreset_fraction, coreset_size = _resolve_coreset_fraction_and_size(coreset_fraction, coreset_size)
    max_iter = max_iter if max_iter is not None else DEFAULT_MAX_ITER
    rel_tol = rel_tol if rel_tol is not None else DEFAULT_REL_TOL

    if not isinstance(adata.uns.get("AA_selection_metrics", {}), dict):
        raise ValueError("`adata.uns['AA_selection_metrics']` must be a dictionary if present.")

    data_hash = _hash_coordinates(X)
    metrics_frames: list[pd.DataFrame] = []

    base_compute_kwargs = {
        "init": init,
        "optim": optim,
        "weight": weight,
        "max_iter": max_iter,
        "early_stopping": early_stopping,
        "rel_tol": rel_tol,
        "coreset_algorithm": coreset_algorithm,
        "coreset_fraction": coreset_fraction,
        "coreset_size": coreset_size,
        "delta": delta,
        "n_jobs": n_jobs,
        "verbose": verbose,
    }

    def _compute_best_result(
        n_archetypes: int, n_restarts: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float] | np.ndarray, float]:
        if save_to_anndata:
            payload = compute_archetypes(
                adata=adata,
                n_archetypes=n_archetypes,
                n_restarts=n_restarts,
                seed=seed,
                save_to_anndata=True,
                return_result=True,
                archetypes_only=False,
                force_recompute=force_recompute,
                **base_compute_kwargs,
                **optim_kwargs,
            )

        else:
            payload = compute_archetypes(
                adata=adata,
                n_archetypes=n_archetypes,
                n_restarts=n_restarts,
                seed=seed,
                save_to_anndata=False,
                return_result=True,
                archetypes_only=False,
                force_recompute=force_recompute,
                **base_compute_kwargs,
                **optim_kwargs,
            )

        if payload is None:
            raise RuntimeError("Failed to retrieve archetypal analysis results for selection metrics.")

        return payload

    for n_archetypes in n_archetypes_seq:
        archetype_config = ArchetypeConfig(
            n_archetypes=n_archetypes,
            init=init,
            optim=optim,
            weight=weight,
            max_iter=max_iter,
            rel_tol=rel_tol,
            early_stopping=early_stopping,
            coreset_algorithm=coreset_algorithm,
            coreset_fraction=coreset_fraction,
            coreset_size=coreset_size,
            delta=delta,
            seed=seed,
            optim_kwargs=optim_kwargs,
            obsm_key=obsm_key,
            n_dimensions=tuple(n_dimensions),
        )

        fit = None if force_recompute else _get_current_fit(adata, archetype_config, data_hash)
        fit_restarts = _resolve_n_restarts(n_restarts, fit, adata, archetype_config)

        cached_df: pd.DataFrame | None = None
        candidate = None if force_recompute else _get_stored(adata, "AA_selection_metrics", archetype_config)
        if candidate is not None:
            if not isinstance(candidate, pd.DataFrame):
                raise ValueError(
                    "`adata.uns['AA_selection_metrics']` must contain pandas DataFrames for each configuration."
                )
            # The metrics can only be used if they describe the stored fit, and this fit can be used, too
            if (
                fit is not None
                and fit_restarts == _get_n_restarts(fit, adata, archetype_config)
                and not candidate.empty
                and _belongs_to_fit(candidate, archetype_config, fit)
            ):
                cached_df = candidate

        if cached_df is None:
            A, _B, Z, _rss_trace, varexpl = _compute_best_result(n_archetypes=n_archetypes, n_restarts=fit_restarts)
            X_tilde = np.asarray(A, dtype=np.float64) @ np.asarray(Z, dtype=np.float64)
            diff_raw = np.asarray(X, dtype=np.float64) - X_tilde
            rss_full = float(np.sum(diff_raw * diff_raw))
            ic = float(compute_IC(X=X, X_tilde=X_tilde, n_archetypes=n_archetypes))

            record = {
                "k": n_archetypes,
                "n_archetypes": n_archetypes,
                "n_restarts": fit_restarts,
                "seed": seed,
                "varexpl": float(varexpl),
                "IC": ic,
                "RSS": rss_full,
            }

            df = pd.DataFrame([record])
            df["seed"] = pd.Categorical(df["seed"])

            if save_to_anndata:
                _store_result(adata, "AA_selection_metrics", archetype_config, df.copy())

            cached_df = df
        else:
            cached_df = cached_df.copy()

        metrics_frames.append(cached_df)

    result_df = pd.concat(metrics_frames, axis=0, ignore_index=True)

    if return_result or not save_to_anndata:
        return result_df

    return None


def summarize_aa_metrics(adata: anndata.AnnData, /, **filters) -> pd.DataFrame:
    """
    Concatenate cached selection metrics across archetype counts for a single AA configuration.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object containing cached selection metrics in ``adata.uns["AA_selection_metrics"]``.
    **filters :
        ArchetypeConfig fields used to select which configuration(s) to summarize. All matched entries
        must share identical parameters except for ``n_archetypes``.

    Returns
    -------
    pandas.DataFrame
        Concatenated metrics with an added ``n_archetypes`` column if missing.

    Raises
    ------
    ValueError
        If no cached metrics match the filters, or if the matched configurations differ in fields other than ``n_archetypes``.
    """
    metrics_dict = _ensure_metrics_dict(adata)
    if not metrics_dict:
        raise ValueError("`adata.uns['AA_selection_metrics']` is empty.")

    filters = dict(filters or {})
    matching_items = [(cfg, df) for cfg, df in metrics_dict.items() if not filters or _matches(cfg, filters)]

    if not matching_items:
        raise ValueError(
            "No selection metrics match the provided filters. "
            "Ensure `compute_selection_metrics` was run with matching parameters."
        )

    configs = [cfg for cfg, _ in matching_items]
    reference = configs[0]
    equivalent = set(
        query_configs_by_signature(
            configs,
            reference,
            ignore_fields=("n_archetypes",),
        )
    )

    if any(cfg not in equivalent for cfg in configs):
        raise ValueError(
            "Multiple optimization configurations match the provided filters. "
            "Please add more specific filters (e.g., init, optim, weight)."
        )

    _warn_if_tables_are_outdated(
        adata, dict(matching_items), content="selection metrics", function="compute_selection_metrics"
    )

    matching_items.sort(key=lambda item: item[0].n_archetypes)
    frames: list[pd.DataFrame] = []
    for cfg, df in matching_items:
        if not isinstance(df, pd.DataFrame):
            continue
        copy_df = df.copy()
        if "n_archetypes" not in copy_df.columns:
            copy_df["n_archetypes"] = cfg.n_archetypes
        if "k" not in copy_df.columns:
            copy_df["k"] = cfg.n_archetypes
        frames.append(copy_df)

    if not frames:
        raise ValueError("Matched selection metrics but no tabular data available.")

    return pd.concat(frames, axis=0, ignore_index=True)


@docs.dedent
@_show_messages_once
def compute_bootstrap_variance(
    adata: anndata.AnnData,
    n_bootstrap: int,
    n_archetypes_list: int | np.integer | Iterable[int | np.integer] | None = None,
    init: str | None = None,
    optim: str | None = None,
    weight: None | str = None,
    max_iter: int | None = None,
    early_stopping: bool = True,
    rel_tol: float | None = None,
    coreset_algorithm: None | str = None,
    coreset_fraction: float | None = None,
    coreset_size: None | int = None,
    delta: float = 0.0,
    seed: int = 42,
    save_to_anndata: bool = True,
    return_result: bool = False,
    n_jobs: int | None = None,
    verbose: bool = False,
    force_recompute: bool = False,
    **optim_kwargs,
) -> None | dict[str, pd.DataFrame]:
    """
    Perform bootstrap sampling to compute archetypes and assess their stability.

    This function generates bootstrap samples from the data, computes archetypes for each sample,
    aligns them with the reference archetypes, and stores the results in `adata.uns["AA_bootstrap"]`.
    It allows assessing the stability of the archetypes across multiple bootstrap iterations.

    The reference archetypes are those that :func:`~partipy.compute_archetypes` has stored for the same data and settings,
    whatever their number of restarts is. If there are none, they are fitted with 5 restarts. Bootstrap results that are
    already stored are used again if they have the same reference archetypes and number of samples.

    Parameters
    ----------
    adata : anndata.AnnData
        The AnnData object containing the data to fit the archetypes. The data should be available in
        `adata.obsm[obsm_key]`.
    n_bootstrap : int
        The number of bootstrap samples to generate.
    n_archetypes_list : Union[int, List[int]], default `list(range(2, 8))`
        A list specifying the numbers of archetypes to evaluate. Can also be a single int.
    %(optim)s
    %(init)s
    %(seed)s
    save_to_anndata : bool, default `True`
        Whether to save the results to `adata.uns["AA_bootstrap"]`. If `False`, the result is returned.
    n_jobs : int | None, default `None`
        Number of parallel workers. `None` uses up to 4 workers (or `PARTIPY_N_JOBS`); `-1` uses all available cores.
    verbose : bool, default `False`
        Whether to print the progress
    force_recompute : bool, default `False`
        Fit the reference archetypes and the bootstrap samples again, even if the stored results can be used.
    **optim_kwargs:
        TODO: Additional keyword arguments passed to `AA` class.

    Returns
    -------
    None
        The results are stored in `adata.uns["AA_bootstrap"]` as a DataFrame with the following columns:
        - `x_i`: The coordinates of the archetypes in the i-th principal component.
        - `archetype`: The archetype index.
        - `iter`: The bootstrap iteration index (0 for the reference archetypes).
        - `reference`: A boolean indicating whether the archetype is from the reference model.
        - `mean_variance`: The mean variance of all archetype coordinates across bootstrap samples.
        - `variance_per_archetype`: The mean variance of each archetype coordinates across bootstrap samples.
    """
    # input validation
    _validate_aa_config(adata=adata)
    if n_bootstrap < 1:
        raise ValueError("`n_bootstrap` must be at least 1.")
    eff_jobs = _resolve_n_jobs(n_jobs, n_bootstrap)

    n_archetypes_list = _validate_n_archetype_list(
        min_k=None,
        max_k=None,
        n_archetypes_list=n_archetypes_list,
        default_range=range(2, 8),
    )

    obsm_key = adata.uns["AA_config"]["obsm_key"]
    n_dimensions = adata.uns["AA_config"]["n_dimensions"]
    X: np.ndarray = _extract_obsm_array(adata, obsm_key, n_dimensions)

    n_samples, n_features = X.shape
    data_hash = _hash_coordinates(X)
    should_return = return_result or not save_to_anndata

    if save_to_anndata and not isinstance(adata.uns.get("AA_bootstrap", {}), dict):
        raise ValueError("`adata.uns['AA_bootstrap']` must be a dictionary if present.")

    if should_return:
        df_dict = {}

    # Use the provided values or fall back to the defaults
    init = _normalize_init_literal(init)
    optim = _normalize_optim_literal(optim, n_features=len(n_dimensions))
    weight = _normalize_weight_literal(weight)
    max_iter = max_iter if max_iter is not None else DEFAULT_MAX_ITER
    rel_tol = rel_tol if rel_tol is not None else DEFAULT_REL_TOL
    coreset_algorithm = _normalize_coreset_literal(coreset_algorithm)
    coreset_fraction, coreset_size = _resolve_coreset_fraction_and_size(coreset_fraction, coreset_size)
    verbose = verbose if verbose is not None else False

    for n_archetypes in n_archetypes_list:
        archetype_config = ArchetypeConfig(
            n_archetypes=n_archetypes,
            init=init,
            optim=optim,
            weight=weight,
            max_iter=max_iter,
            rel_tol=rel_tol,
            early_stopping=early_stopping,
            coreset_algorithm=coreset_algorithm,
            coreset_fraction=coreset_fraction,
            coreset_size=coreset_size,
            delta=delta,
            seed=seed,
            optim_kwargs=optim_kwargs,
            obsm_key=obsm_key,
            n_dimensions=tuple(n_dimensions),
        )

        fit = _get_current_fit(adata, archetype_config, data_hash)

        cached_df = None
        if not force_recompute:
            candidate = _get_stored(adata, "AA_bootstrap", archetype_config)
            if isinstance(candidate, pd.DataFrame) and not candidate.empty:
                if "iter" in candidate.columns and int(candidate["iter"].max()) >= n_bootstrap:
                    # The results can only be used if their reference is the stored fit, and this fit can be used, too
                    if fit is not None and _belongs_to_fit(candidate, archetype_config, fit):
                        cached_df = candidate

        if cached_df is not None:
            if should_return:
                df_dict[str(n_archetypes)] = cached_df.copy()
            continue

        # Reference archetypes: the stored ones, or the same ones again with `force_recompute`
        _A, _B, ref_Z, _RSS, _varexpl = compute_archetypes(
            adata=adata,
            n_archetypes=n_archetypes,
            n_restarts=_resolve_n_restarts(None, fit, adata, archetype_config),
            init=init,
            optim=optim,
            weight=weight,
            max_iter=max_iter,
            early_stopping=early_stopping,
            rel_tol=rel_tol,
            coreset_algorithm=coreset_algorithm,
            coreset_fraction=coreset_fraction,
            coreset_size=coreset_size,
            delta=delta,
            seed=seed,
            n_jobs=n_jobs,
            save_to_anndata=save_to_anndata,
            return_result=True,
            archetypes_only=False,
            force_recompute=force_recompute,
            **optim_kwargs,
        )

        seed_u64 = int(seed) & ((1 << 64) - 1)
        child_seqs = np.random.SeedSequence([int(n_archetypes), seed_u64]).spawn(n_bootstrap)
        boot_seed_pairs = [
            (int(st[0]), int(st[1])) for cs in child_seqs for st in (cs.generate_state(2, dtype=np.uint32),)
        ]

        def compute_bootstrap_z(seed_pair: tuple[int, int], n_archetypes: int = n_archetypes) -> np.ndarray:
            resample_seed, fit_seed = seed_pair
            thread_cap = 1 if eff_jobs != 1 else (2 if (n_samples * n_features) < 200_000 else 4)
            with _capped_threadpool_limits(thread_cap):
                rng_boot = np.random.default_rng(resample_seed)
                idx = rng_boot.choice(n_samples, size=n_samples, replace=True)
                return (
                    AA(
                        n_archetypes=n_archetypes,
                        optim=optim,
                        init=init,
                        weight=weight,
                        max_iter=max_iter,
                        early_stopping=early_stopping,
                        rel_tol=rel_tol,
                        coreset_algorithm=coreset_algorithm,
                        coreset_fraction=coreset_fraction if coreset_fraction is not None else 0.1,
                        coreset_size=coreset_size,
                        delta=delta,
                        seed=fit_seed,
                        **optim_kwargs,
                    )
                    .fit(X[idx, :])
                    .Z
                )

        if eff_jobs == 1:
            iter_seeds = (
                tqdm(boot_seed_pairs, total=n_bootstrap, desc=f"Testing {n_archetypes} Archetypes")
                if verbose
                else boot_seed_pairs
            )
            Z_list = [compute_bootstrap_z(sp) for sp in iter_seeds]
        elif verbose:
            Z_list = Parallel(n_jobs=eff_jobs)(
                delayed(compute_bootstrap_z)(sp)
                for sp in tqdm(boot_seed_pairs, total=n_bootstrap, desc=f"Testing {n_archetypes} Archetypes")
            )
        else:
            Z_list = Parallel(n_jobs=eff_jobs)(delayed(compute_bootstrap_z)(sp) for sp in boot_seed_pairs)

        Z_list = [_align_archetypes(ref_arch=ref_Z.copy(), query_arch=query_Z.copy()) for query_Z in Z_list]

        Z_stack = np.stack(Z_list)
        assert Z_stack.shape == (n_bootstrap, n_archetypes, n_features)

        var_per_archetype_per_coordinate = Z_stack.var(axis=0)
        var_per_archetype = var_per_archetype_per_coordinate.mean(axis=1)
        var_mean = var_per_archetype.mean()

        bootstrap_data = [
            pd.DataFrame(Z, columns=[f"{obsm_key}_{dim}" for dim in n_dimensions]).assign(
                archetype=np.arange(n_archetypes), iter=i + 1
            )
            for i, Z in enumerate(Z_list)
        ]
        bootstrap_df = pd.concat(bootstrap_data)

        df = pd.DataFrame(ref_Z, columns=[f"{obsm_key}_{dim}" for dim in n_dimensions])
        df["archetype"] = np.arange(n_archetypes)
        df["iter"] = 0

        bootstrap_df = pd.concat((bootstrap_df, df), axis=0)
        bootstrap_df["reference"] = bootstrap_df["iter"] == 0
        bootstrap_df["archetype"] = pd.Categorical(bootstrap_df["archetype"])

        bootstrap_df["mean_variance"] = var_mean

        archetype_variance_map = dict(zip(np.arange(n_archetypes), var_per_archetype, strict=False))
        bootstrap_df["variance_per_archetype"] = bootstrap_df["archetype"].astype(int).map(archetype_variance_map)

        if save_to_anndata:
            _store_result(adata, "AA_bootstrap", archetype_config, bootstrap_df)

        if should_return:
            df_dict[str(n_archetypes)] = bootstrap_df.copy()

    if should_return:
        return df_dict

    return None


# TODO: I could also just use any of the compute_A functions to achieve this more robustly!
def _project_on_affine_subspace(X, Z) -> np.ndarray:
    """
    Projects a set of points X onto the affine subspace spanned by the vertices Z.

    Parameters
    ----------
    X : numpy.ndarray
        N x D array of N points in D-dimensional space to be projected.
    Z : numpy.ndarray
        K x D array of K vertices (archetypes) defining the affine subspace in D-dimensional space.

    Returns
    -------
    X_proj : numpy.ndarray
        The coordinates of the projected points in the subspace defined by Z.
    """
    X_arr = np.asarray(X)
    Z_arr = np.asarray(Z)
    if X_arr.dtype.char not in ("f", "d"):
        X_arr = X_arr.astype(np.float64)
    if Z_arr.dtype.char not in ("f", "d"):
        Z_arr = Z_arr.astype(np.float64)

    # arbitrarily define the first archetype as translation vector for the affine subspace spanned by the archetypes
    translation_vector = Z_arr[0, :]  # D x 1 dimensions

    # the other archetypes, then define the linear subspace onto which we project the data
    # (after we subtract the translation vector from the coordinates of the other archetypes)
    projection_matrix = Z_arr[1:, :].copy()
    projection_matrix -= translation_vector
    projection_matrix = projection_matrix.T  # D x (K-1) dimensions
    # pseudoinverse = np.linalg.inv(projection_matrix.T @ projection_matrix) @ projection_matrix.T
    pseudoinverse = np.linalg.pinv(projection_matrix)

    X_proj = X_arr.copy()
    X_proj -= translation_vector
    X_proj = X_proj @ pseudoinverse.T

    return X_proj


def _prune_interior_points_exact(points: np.ndarray, *, min_points_for_pruning: int = 512) -> np.ndarray:
    """Prune points strictly inside inscribed extreme-point d-simplices without altering conv(points)."""
    n_pts, dim = points.shape
    if n_pts < min_points_for_pruning or dim < 2:
        return points

    pts64 = np.asarray(points, dtype=np.float64)
    keep_mask = np.ones(n_pts, dtype=bool)
    rng = np.random.default_rng(0)

    for trial in range(4):
        active_indices = np.where(keep_mask)[0]
        if active_indices.size < max(dim + 2, 128):
            break

        # Greedily select dim + 1 extreme vertices of points spanning a non-degenerate d-simplex
        if trial == 0:
            d0 = np.zeros(dim, dtype=np.float64)
            d0[0] = 1.0
        else:
            d0 = rng.standard_normal(size=(dim,))
        v_indices = [int(np.argmax(np.sum(pts64 * d0, axis=1)))]
        v0 = pts64[v_indices[0]]
        basis: list[np.ndarray] = []

        for step in range(dim):
            dir_vec: np.ndarray
            if step == 0:
                dir_vec = -(pts64[v_indices[0]] - pts64.mean(axis=0))
                if np.linalg.norm(dir_vec) <= 1e-12:
                    dir_vec = rng.standard_normal(size=(dim,))
            else:
                dir_vec = rng.standard_normal(size=(dim,))
                for b_vec in basis:
                    dir_vec = dir_vec - float(np.dot(dir_vec, b_vec)) * b_vec
                norm_d = float(np.linalg.norm(dir_vec))
                if norm_d <= 1e-12:
                    break
                dir_vec /= norm_d

            proj = np.sum(pts64 * dir_vec, axis=1)
            i_max = int(np.argmax(proj))
            i_min = int(np.argmin(proj))
            v0_proj = float(np.dot(v0, dir_vec))
            cand = i_max if abs(float(proj[i_max]) - v0_proj) >= abs(float(proj[i_min]) - v0_proj) else i_min
            if cand in v_indices:
                break
            v_indices.append(cand)
            edge = pts64[cand] - v0
            for b_vec in basis:
                edge = edge - np.dot(edge, b_vec) * b_vec
            edge_norm = float(np.linalg.norm(edge))
            if edge_norm <= 1e-10:
                break
            basis.append(edge / edge_norm)

        if len(v_indices) != dim + 1:
            continue

        # Edge matrix T has columns (v_j - v_0); solve barycentric coordinates only when well-conditioned
        T = (pts64[v_indices[1:]] - v0).T  # (dim, dim)
        cond_T = float(np.linalg.cond(T))
        if not np.isfinite(cond_T) or cond_T >= 1e8:
            continue
        try:
            rel_pts = pts64[active_indices] - v0
            t_inv_t = np.linalg.solve(T, np.eye(dim, dtype=np.float64)).T
            bary_rest = np.dot(rel_pts, t_inv_t)
        except np.linalg.LinAlgError:
            continue

        margin = max(1e-6, 64.0 * float(np.finfo(np.float64).eps) * cond_T * float(dim))
        bary_0 = 1.0 - np.sum(bary_rest, axis=1)
        strictly_interior = (bary_0 > margin) & np.all(bary_rest > margin, axis=1)
        # Never drop the anchor vertices themselves
        keep_mask[active_indices[strictly_interior]] = False
        keep_mask[v_indices] = True

    return pts64[keep_mask]


def _compute_t_ratio(X: np.ndarray, Z: np.ndarray, *, max_hull_dim: int | None = 8) -> float:  # pragma: no cover
    """
    Compute the t-ratio: volume(polytope defined by Z) / volume(convex hull of X).

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Data matrix.
    Z : np.ndarray, shape (n_archetypes, n_features)
        Archetypes matrix.
    max_hull_dim : int | None, default ``8``
        Maximum effective convex-hull dimensionality permitted before raising a ``ValueError``
        guardrail (pass ``None`` to override).

    Returns
    -------
    float
        The t-ratio.
    """
    X_arr = np.asarray(X)
    Z_arr = np.asarray(Z)
    if X_arr.dtype.char not in ("f", "d"):
        X_arr = X_arr.astype(np.float64)
    if Z_arr.dtype.char not in ("f", "d"):
        Z_arr = Z_arr.astype(np.float64)

    n_features, n_archetypes = X_arr.shape[1], Z_arr.shape[0]

    if n_archetypes < 2:
        raise ValueError("At least 2 archetypes are required (k >= 2).")
    if n_features < 2:
        raise ValueError("t-ratio requires at least 2 embedding dimensions (n_dimensions >= 2).")

    eff_dim = (n_archetypes - 1) if n_archetypes < (n_features + 1) else n_features
    if max_hull_dim is not None and eff_dim > max_hull_dim:
        raise ValueError(
            f"Effective convex hull dimension ({eff_dim}) exceeds max_hull_dim={max_hull_dim}; "
            "exact Qhull volume scales exponentially in dimension and may hang or exhaust memory. "
            "Reduce n_archetypes/n_dimensions or pass max_hull_dim=None to override."
        )

    try:
        if n_archetypes < (n_features + 1):
            proj_X = _project_on_affine_subspace(X_arr, Z_arr)
            proj_Z = _project_on_affine_subspace(Z_arr, Z_arr)
            pruned_X = _prune_interior_points_exact(proj_X)
            convhull_volume = ConvexHull(pruned_X).volume
            polytope_volume = ConvexHull(proj_Z).volume
        else:
            pruned_X = _prune_interior_points_exact(X_arr)
            convhull_volume = ConvexHull(pruned_X).volume
            polytope_volume = ConvexHull(Z_arr).volume
    except QhullError as err:
        raise ValueError(
            "Unable to compute convex-hull volume for t-ratio because the coordinates or archetypes are "
            "rank-deficient, collinear, or degenerate."
        ) from err

    if convhull_volume <= 0.0:
        raise ValueError("Data convex-hull volume is zero; cannot compute t-ratio.")
    return float(polytope_volume / convhull_volume)


def _resolve_aa_result(
    adata: anndata.AnnData,
    result_filters: Mapping[str, Any] | None = None,
    *,
    allow_other_cells: bool = True,
) -> tuple[ArchetypeConfig, Mapping[str, Any]]:
    if "AA_results" not in adata.uns:
        raise ValueError("Missing archetypal analysis results in `adata.uns['AA_results']`.")

    ensure_archetype_config_keys(adata, uns_keys=("AA_results",))

    results = adata.uns["AA_results"]

    if not isinstance(results, Mapping) or not results:
        raise ValueError("`adata.uns['AA_results']` must be a non-empty mapping keyed by `ArchetypeConfig`.")

    if not all(isinstance(key, ArchetypeConfig) for key in results):
        raise TypeError("`adata.uns['AA_results']` must be keyed by `ArchetypeConfig` instances.")

    config, payload = _find_aa_result(adata, dict(result_filters or {}))
    # Archetypes of all cells can be used on purpose for some of them
    _warn_if_fit_is_outdated(adata, config, payload, allow_other_cells=allow_other_cells)
    if "Z" not in payload:
        raise ValueError("Selected AA result does not contain archetypes ('Z').")
    return config, payload


@_show_messages_once
def compute_t_ratio(
    adata: anndata.AnnData,
    /,
    *,
    result_filters: Mapping[str, Any] | None = None,
    max_hull_dim: int | None = 8,
    save_to_anndata: bool = True,
    return_result: bool = False,
) -> float | None:  # pragma: no cover
    """
    Compute the t-ratio from an AnnData object that contains archetypes.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object with AA configuration and stored archetypes.
    result_filters : Mapping[str, Any] | None, optional
        Filters passed to :func:`~partipy.get_aa_result` to disambiguate which AA result to use when multiple
        configurations are cached. Ignored when `adata.uns["AA_results"]` uses the legacy format.
    save_to_anndata : bool, default `True`
        Whether to store the computed t-ratio in `adata.uns["AA_t_ratio"]`.
    return_result : bool, default `False`
        If True, return the t-ratio value.

    Returns
    -------
    Optional[float]
        The computed t-ratio when `return_result` is True or `save_to_anndata` is False. Otherwise, None.
    """
    # input validation
    if "AA_config" in adata.uns:
        _validate_aa_config(adata=adata)

    # The t-ratio compares the archetypes with the convex hull of the cells, so both must belong to the same cells
    config, payload = _resolve_aa_result(adata, result_filters=result_filters, allow_other_cells=False)

    obsm_key = config.obsm_key
    n_dimensions = list(config.n_dimensions)
    if obsm_key not in adata.obsm:
        raise ValueError(f"Resolved AA embedding '{obsm_key}' is not present in `adata.obsm`.")
    X: np.ndarray = _extract_obsm_array(adata, obsm_key, n_dimensions)

    Z = payload["Z"]
    if Z.shape[0] <= 2:
        raise ValueError("Number of archetypes must be greater than 2")
    t_ratio = _compute_t_ratio(X, Z, max_hull_dim=max_hull_dim)

    if save_to_anndata:
        _store_result(adata, "AA_t_ratio", config, t_ratio)

    if return_result or not save_to_anndata:
        return t_ratio

    return None


@docs.dedent
@_show_messages_once
def t_ratio_significance(
    adata: anndata.AnnData,
    *,
    n_iter: int = 100,
    n_restarts: int | None = None,
    seed: int = 42,
    n_jobs: int | None = None,
    max_hull_dim: int | None = 8,
    save_permutation_results: bool = False,
    result_filters: Mapping[str, Any] | None = None,
) -> dict[str, float]:  # pragma: no cover
    """
    Assess the statistical significance of the archetypal polytope via a column-wise permutation test.

    Each randomized dataset permutes features independently across cells and fits an archetypal model with the same
    number of random restarts and restart-selection criterion as the evaluated reference fit. Empirical Monte Carlo
    p-values with the ``+1`` finite-sample correction ``(1 + count) / (1 + n_iter)`` are returned for both the
    polytope ``t``-ratio (closeness to ``1``) and the raw full-data residual sum of squares (``RSS``).

    Parameters
    ----------
    adata : anndata.AnnData
        An AnnData object containing `adata.obsm[obsm_key]` and `adata.uns["AA_config"]`, plus stored archetypes in
        `adata.uns["AA_results"]`. Stores the observed `t`-ratio in `adata.uns["AA_t_ratio"]`.
    n_iter : int, default `100`
        Number of randomized datasets to generate.
    n_restarts : int | None, default `None`
        Number of random restarts used per dataset. `None` uses the restart count of the stored fit so that the exact
        stored archetypes are tested against an identically fitted null distribution. Passing an integer evaluates both
        each permuted dataset and (when different from the stored restart count) the observed data with `n_restarts`
        restarts without overwriting `adata.uns["AA_results"]` or `adata.uns["AA_t_ratio"]`.
    %(seed)s
    n_jobs : int | None, default `None`
        Number of jobs for parallelization. `None` uses up to 4 workers (or `PARTIPY_N_JOBS`); `-1` uses all available cores.
    max_hull_dim : int | None, default `8`
        Maximum effective convex-hull dimensionality permitted before raising a `ValueError` guardrail.
    save_permutation_results : bool, default `False`
        If `True`, saves the permuted null arrays (`"AA_t_ratio"` and `"rss"`) to `adata.uns["AA_permutation"]`.
    result_filters : Mapping[str, Any] | None, optional
        Filters forwarded to :func:`~partipy.get_aa_result` to select which cached AA result is evaluated when multiple
        configurations are present.

    Returns
    -------
    dict[str, float]
        Dictionary with `"t_ratio_p_value"` and `"rss_p_value"`.
    """
    # input validation
    if "AA_config" in adata.uns:
        _validate_aa_config(adata=adata)
    if isinstance(n_iter, bool) or not isinstance(n_iter, int | np.integer) or int(n_iter) < 1:
        raise ValueError("`n_iter` must be at least 1.")
    n_iter = int(n_iter)
    if n_restarts is not None and (
        isinstance(n_restarts, bool) or not isinstance(n_restarts, int | np.integer) or int(n_restarts) < 1
    ):
        raise ValueError("`n_restarts` must be at least 1.")
    eff_jobs = _resolve_n_jobs(n_jobs, n_iter)

    stored_t_ratio = compute_t_ratio(
        adata,
        result_filters=result_filters,
        max_hull_dim=max_hull_dim,
        save_to_anndata=True,
        return_result=True,
    )
    assert stored_t_ratio is not None

    config, payload = _resolve_aa_result(adata, result_filters=result_filters, allow_other_cells=False)
    obsm_key = config.obsm_key
    n_dimensions = list(config.n_dimensions)
    if obsm_key not in adata.obsm:
        raise ValueError(f"Resolved AA embedding '{obsm_key}' is not present in `adata.obsm`.")
    X: np.ndarray = _extract_obsm_array(adata, obsm_key, n_dimensions)

    stored_restarts = _get_n_restarts(payload, adata, config)
    eff_restarts = stored_restarts if n_restarts is None else int(n_restarts)

    _n_samples, n_features = X.shape

    aa_kwargs: dict[str, Any] = {
        "n_archetypes": config.n_archetypes,
        "init": config.init,
        "optim": config.optim,
        "weight": config.weight,
        "max_iter": config.max_iter,
        "early_stopping": config.early_stopping,
        "rel_tol": config.rel_tol,
        "coreset_algorithm": config.coreset_algorithm,
        "coreset_fraction": config.coreset_fraction if config.coreset_fraction is not None else 0.1,
        "coreset_size": config.coreset_size,
        "delta": config.delta,
        **dict(config.optim_kwargs),
    }

    def _fit_best_restarts(X_mat: np.ndarray, restart_seeds: np.ndarray) -> tuple[np.ndarray, float]:
        best_z: np.ndarray | None = None
        best_rss = np.inf
        best_score = np.inf if config.weight is not None else -np.inf
        for restart_seed in restart_seeds:
            model = AA(seed=int(restart_seed), **aa_kwargs)
            model.fit(X_mat)
            if config.weight is not None:
                score = float(model.RSS_trace[-1]) if len(model.RSS_trace) > 0 else float(model.RSS)
                is_better = score < best_score
            else:
                score = float(model.varexpl)
                is_better = score > best_score
            if best_z is None or is_better:
                best_score = score
                best_z = model.Z
                best_rss = float(model.RSS)
        assert best_z is not None
        return best_z, best_rss

    if eff_restarts == stored_restarts:
        t_ratio = float(stored_t_ratio)
        rss_full_val = payload.get("RSS_full")
        if rss_full_val is not None:
            rss = float(rss_full_val)
        elif payload.get("A") is not None and payload.get("Z") is not None:
            diff_obs = np.asarray(X, dtype=np.float64) - (
                np.asarray(payload["A"], dtype=np.float64) @ np.asarray(payload["Z"], dtype=np.float64)
            )
            rss = float(np.sum(diff_obs * diff_obs))
        else:
            rss_trace = payload.get("RSS")
            if rss_trace is None:
                raise ValueError("Selected AA result does not contain 'RSS_full', ('A', 'Z'), or 'RSS'.")
            rss = float(np.asarray(rss_trace, dtype=np.float64).reshape(-1)[-1])
    else:
        obs_seeds = np.random.default_rng(config.seed).choice(a=int(1e9), size=eff_restarts, replace=False)
        obs_thread_cap = 2 if X.size < 200_000 else 4
        with _capped_threadpool_limits(obs_thread_cap):
            Z_obs, rss = _fit_best_restarts(X, obs_seeds)
            t_ratio = _compute_t_ratio(X, Z_obs, max_hull_dim=max_hull_dim)

    rng_master = np.random.default_rng(seed)
    rng_list = [np.random.default_rng(rng_master.integers(int(1e9))) for _ in range(n_iter)]

    def compute_randomized_metrics(rng_inner: np.random.Generator) -> tuple[float, float]:
        thread_cap = 1 if eff_jobs != 1 else (2 if X.size < 200_000 else 4)
        with _capped_threadpool_limits(thread_cap):
            X_perm = np.empty_like(X, order="F")
            for col_idx in range(n_features):
                X_perm[:, col_idx] = X[:, col_idx]
                rng_inner.shuffle(X_perm[:, col_idx])
            perm_seeds = rng_inner.choice(a=int(1e9), size=eff_restarts, replace=False)
            Z_perm, rss_perm_val = _fit_best_restarts(X_perm, perm_seeds)
            t_ratio_perm = _compute_t_ratio(X_perm, Z_perm, max_hull_dim=max_hull_dim)
            return t_ratio_perm, rss_perm_val

    if eff_jobs == 1:
        results = [compute_randomized_metrics(rng) for rng in tqdm(rng_list, desc="Randomizing")]
    else:
        results = Parallel(n_jobs=eff_jobs)(
            delayed(compute_randomized_metrics)(rng) for rng in tqdm(rng_list, desc="Randomizing")
        )

    t_ratios_perm, rss_perm = map(np.array, zip(*results, strict=False))

    if save_permutation_results:
        _store_result(adata, "AA_permutation", config, {"AA_t_ratio": t_ratios_perm, "rss": rss_perm})

    # Finite-sample (+1) Monte Carlo permutation p-values
    n_extreme_t = int(np.sum(np.abs(1.0 - t_ratios_perm) <= np.abs(1.0 - t_ratio)))
    n_extreme_rss = int(np.sum(rss_perm <= rss))
    t_ratio_p_value = float((1 + n_extreme_t) / (1 + n_iter))
    rss_p_value = float((1 + n_extreme_rss) / (1 + n_iter))

    return {"t_ratio_p_value": t_ratio_p_value, "rss_p_value": rss_p_value}


def _align_archetypes(ref_arch: np.ndarray, query_arch: np.ndarray) -> np.ndarray:
    """
    Align the archetypes of the query to match the order of archetypes in the reference.

    This function uses the Euclidean distance between archetypes in the reference and query sets
    to determine the optimal alignment. The Hungarian algorithm (linear sum assignment) is used
    to find the best matching pairs, and the query archetypes are reordered accordingly.

    Parameters
    ----------
    ref_arch : np.ndarray
        A 2D array of shape (n_archetypes, n_features) representing the reference archetypes.
    query_arch : np.ndarray
        A 2D array of shape (n_archetypes, n_features) representing the query archetypes.

    Returns
    -------
    np.ndarray
        A 2D array of shape (n_archetypes, n_features) containing the reordered query archetypes.
    """
    # Compute pairwise Euclidean distances
    euclidean_d = cdist(ref_arch, query_arch.copy(), metric="euclidean")

    # Find the optimal assignment using the Hungarian algorithm
    _ref_idx, query_idx = linear_sum_assignment(euclidean_d)

    return query_arch[query_idx, :]


@docs.dedent
def compute_archetypes(
    adata: anndata.AnnData,
    n_archetypes: int,
    n_restarts: int | None = None,
    init: str | None = None,
    optim: str | None = None,
    weight: None | str = None,
    max_iter: int | None = None,
    early_stopping: bool = True,
    rel_tol: float | None = None,
    coreset_algorithm: None | str = None,
    coreset_fraction: float | None = None,
    coreset_size: None | int = None,
    delta: float = 0.0,
    verbose: bool | None = None,
    seed: int = 42,
    n_jobs: int | None = None,
    save_to_anndata: bool = True,
    return_result: bool = False,
    archetypes_only: bool = False,
    force_recompute: bool = False,
    **optim_kwargs,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray, list[float] | np.ndarray, float] | None:
    """
    Perform Archetypal Analysis (AA) on the input data.

    This function is a wrapper around the AA class, offering a simplified interface for fitting the model
    and returning the results, or saving them to the AnnData object. It allows users to customize the
    archetype computation with various parameters for initialization, optimization, convergence, and output.

    A fit that is already stored in `adata.uns["AA_results"]` for the same settings is used again if the coordinates and
    the order of the cells are still the same. Otherwise the archetypes are fitted again, a warning says what has changed,
    and the new fit replaces the stored one. Cell weights, t-ratios, and permutation results that were computed from
    replaced archetypes are removed.

    Parameters
    ----------
    adata : anndata.AnnData
        The AnnData object containing the data to fit the archetypes. The data should be available in
        `adata.obsm[obsm_key]`.
    n_archetypes : int
        The number of archetypes to compute.
    n_restarts : int | None, default `None`
        Number of fits with different random seeds, of which the one with the lowest RSS is kept. `None` uses a stored fit
        whatever its number of restarts is, and runs 5 restarts for a new one. With a number, a stored fit with fewer
        restarts is replaced, and one with at least as many is used.
    %(init)s
    %(optim)s
    %(weight)s
    %(max_iter)s
    %(early_stopping)s
    %(rel_tol)s
    %(coreset_algorithm)s
    %(coreset_fraction)s
    %(coreset_size)s
    %(delta)s
    %(verbose)s
    %(seed)s
    n_jobs : int | None, default `None`
        Number of jobs for parallel computation. `None` uses up to 4 workers (or `PARTIPY_N_JOBS`); `-1` uses all available cores.
    save_to_anndata : bool, default `True`
        Whether to save the results to `adata.uns["AA_results"]`. If `False`, the results are returned even when
        `return_result` is `False`.
    return_result : bool, default `False`
        If `True`, return the fitted outputs even when `save_to_anndata` is `True`.
    archetypes_only : bool, default `False`
        Whether to save/return only the archetypes matrix `Z` (if set to True) or also the full outputs, including
        the matrices `A`, `B`, `RSS`, and variance explained `varexpl`.
    force_recompute : bool, default `False`
        Fit the archetypes again, even if the stored fit can be used.

    optim_kwargs : dict | None, default `None`
        Additional arguments that are passed to `partipy.arch.AA`

    Returns
    -------
    np.ndarray or tuple or None
        The output depends on `save_to_anndata`, `return_result`, and `archetypes_only`:

        - If `save_to_anndata` is `True` and `return_result` is `False`:
            Returns `None` (both on a fresh fit and when reusing a cached fit). Results are stored in
            `adata.uns["AA_results"]`.

        - If `return_result` is `True` or `save_to_anndata` is `False`:
            Returns `Z` when `archetypes_only` is `True`, or `(A, B, Z, RSS, varexpl)` when `archetypes_only` is
            `False`:

            - A : ndarray of shape (n_samples, n_archetypes)
                The matrix of weights for the data points.
            - B : ndarray of shape (n_archetypes, n_samples)
                The matrix of weights for the archetypes.
            - Z : ndarray of shape (n_archetypes, n_features)
                The archetypes matrix.
            - RSS : ndarray
                The residual sum of squares trace from optimization.
            - varexpl : float
                The variance explained by the model.

    """
    # Input validation
    _validate_aa_config(adata=adata)
    if n_restarts is not None and n_restarts < 1:
        raise ValueError("`n_restarts` must be at least 1.")
    _resolve_n_jobs(n_jobs, n_tasks=1)  # only to check `n_jobs`

    # Extract the data matrix used to fit the archetypes
    obsm_key = adata.uns["AA_config"]["obsm_key"]
    n_dimensions = adata.uns["AA_config"]["n_dimensions"]
    X = _extract_obsm_array(adata, obsm_key, n_dimensions)

    # Use the provided values or fall back to the defaults
    init = _normalize_init_literal(init)
    optim = _normalize_optim_literal(optim, n_features=len(n_dimensions))
    weight = _normalize_weight_literal(weight)
    max_iter = max_iter if max_iter is not None else DEFAULT_MAX_ITER
    rel_tol = rel_tol if rel_tol is not None else DEFAULT_REL_TOL
    coreset_algorithm = _normalize_coreset_literal(coreset_algorithm)
    coreset_fraction, coreset_size = _resolve_coreset_fraction_and_size(coreset_fraction, coreset_size)
    verbose = verbose if verbose is not None else False

    # Generate hash for the optimization and data parameters
    archetype_config = ArchetypeConfig(
        n_archetypes=n_archetypes,
        init=init,
        optim=optim,
        weight=weight,
        max_iter=max_iter,
        rel_tol=rel_tol,
        early_stopping=early_stopping,
        coreset_algorithm=coreset_algorithm,
        coreset_fraction=coreset_fraction,
        coreset_size=coreset_size,
        delta=delta,
        seed=seed,
        optim_kwargs=optim_kwargs,
        obsm_key=obsm_key,
        n_dimensions=tuple(n_dimensions),
    )

    should_return = return_result or not save_to_anndata

    # ------------------ cache short-circuit ------------------
    data_hash = _hash_coordinates(X)
    stored_fit = _get_stored(adata, "AA_results", archetype_config)
    data_change = None if stored_fit is None else _describe_data_change(adata, archetype_config, stored_fit, data_hash)
    cached = None if force_recompute or data_change is not None else stored_fit

    n_restarts = _resolve_n_restarts(n_restarts, cached, adata, archetype_config)
    if cached is not None and n_restarts == _get_n_restarts(cached, adata, archetype_config):
        # If only the archetypes were stored, the same restarts give the same archetypes and all other outputs
        needed = {"Z"} if archetypes_only else {"A", "B", "Z", "RSS", "varexpl"}
        if needed.issubset(cached):
            if save_to_anndata and not _has_same_cells(adata, cached):
                _store_result(
                    adata,
                    "AA_results",
                    archetype_config,
                    {**cached, "cell_index": adata.obs.index.to_numpy().copy()},
                )
            if verbose:
                print("Using cached AA result from `adata.uns['AA_results']`.")
            if not should_return:
                return None
            if archetypes_only:
                return cached["Z"]
            return cached["A"], cached["B"], cached["Z"], cached["RSS"], cached["varexpl"]

    if data_change is not None and save_to_anndata and not force_recompute:
        _warn(
            f"The archetypes stored in `adata.uns['AA_results']` were computed {data_change}. "
            "Fitting them again for the current data."
        )

    # ------------------ compute (cache miss or forced) ------------------
    eff_jobs = _resolve_n_jobs(n_jobs, n_restarts)
    seeds = np.random.default_rng(seed).choice(a=int(1e9), size=n_restarts, replace=False)

    def _compute_archetypes_single(seed_val: int):
        thread_cap = 1 if eff_jobs != 1 else (2 if X.size < 200_000 else 4)
        with _capped_threadpool_limits(thread_cap):
            model = AA(
                n_archetypes=n_archetypes,
                init=init,
                optim=optim,
                weight=weight,
                max_iter=max_iter,
                rel_tol=rel_tol,
                early_stopping=early_stopping,
                coreset_algorithm=coreset_algorithm,
                coreset_fraction=coreset_fraction if coreset_fraction is not None else 0.1,
                coreset_size=coreset_size,
                delta=delta,
                verbose=verbose,
                seed=seed_val,
                **optim_kwargs,
            )
            model.fit(X)
            return {
                "A": model.A,
                "B": model.B,
                "Z": model.Z,
                "RSS": model.RSS_trace,
                "RSS_full": model.RSS,
                "varexpl": model.varexpl,
                "seed": seed_val,
            }

    if eff_jobs == 1:
        results_list = [_compute_archetypes_single(seed_val=s) for s in seeds]
    else:
        results_list = Parallel(n_jobs=eff_jobs)(delayed(_compute_archetypes_single)(seed_val=s) for s in seeds)

    # Select the best restart (lowest final robust M-estimator loss when weighted, highest R^2 otherwise)
    if weight is not None:
        best_idx = int(
            np.argmin([float(r["RSS"][-1]) if len(r["RSS"]) > 0 else float(r["RSS_full"]) for r in results_list])
        )
    else:
        best_idx = int(np.argmax([r["varexpl"] for r in results_list]))
    best = results_list[best_idx]

    # ------------------ persist or return ------------------
    if save_to_anndata:
        outputs = ("Z", "RSS_full", "varexpl") if archetypes_only else ("A", "B", "Z", "RSS", "RSS_full", "varexpl")
        new_fit = {key: best[key] for key in outputs}
        new_fit["cell_index"] = adata.obs.index.to_numpy().copy()
        new_fit["data_hash"] = data_hash
        new_fit["n_restarts"] = n_restarts
        _store_result(adata, "AA_results", archetype_config, new_fit)

        if stored_fit is None or not np.array_equal(stored_fit.get("Z"), new_fit["Z"]):
            removed = _remove_results(adata, _DEPENDENT_RESULTS, archetype_config)
            if removed:
                _warn(
                    "Removed stored results that were computed from the previous archetypes: "
                    f"{', '.join(_DEPENDENT_RESULTS[uns_key] for uns_key in removed)}."
                )

    if should_return:
        if archetypes_only:
            return best["Z"]
        return best["A"], best["B"], best["Z"], best["RSS"], best["varexpl"]
    return None


def _ensure_results_dict(adata) -> dict:
    ensure_archetype_config_keys(adata, uns_keys=("AA_results",))
    try:
        d = adata.uns["AA_results"]
    except KeyError as kerr:
        raise KeyError("No AA_results found in `adata.uns`.") from kerr
    if not isinstance(d, dict) or len(d) == 0:
        raise ValueError("`adata.uns['AA_results']` is empty or not a dict.")
    if not all(isinstance(key, ArchetypeConfig) for key in d):
        raise TypeError("`adata.uns['AA_results']` must be keyed by `ArchetypeConfig` instances.")
    return d


def _normalize_query_kv(k: str, v: Any, n_features: int) -> Any:
    # Normalize query values to match ArchetypeConfig’s field types
    if k == "n_dimensions":
        # Accept list[int] in query; stored key uses tuple[int,...]
        if isinstance(v, list):
            return tuple(v)
        return v
    if k == "optim":
        return resolve_optim(v, n_features=n_features)
    if k == "optim_kwargs":
        # Accept dict-like and normalize to subset-dict for matching
        if isinstance(v, Mapping):
            return dict(v)
        raise TypeError("optim_kwargs filter must be a mapping (e.g., dict).")
    return v


def _matches(config, query: dict[str, Any]) -> bool:
    n_features = len(config.n_dimensions)
    for k, v in query.items():
        v = _normalize_query_kv(k, v, n_features)
        if not hasattr(config, k):
            raise KeyError(f"Unknown field in query: {k!r}")
        cfg_val = getattr(config, k)

        if k == "optim_kwargs":
            # config.optim_kwargs is already frozen+sorted; convert to dict for subset check
            cfg_ok = dict(cfg_val) if isinstance(cfg_val, tuple | list) else dict(cfg_val.items())
            for kk, vv in v.items():
                if kk not in cfg_ok or cfg_ok[kk] != vv:
                    return False
            continue

        # Plain equality for all other fields
        if cfg_val != v:
            return False
    return True


def _find_aa_result(adata: anndata.AnnData, filters: dict[str, Any]) -> tuple[ArchetypeConfig, dict[str, Any]]:
    """Return the only stored result that matches `filters`, and its configuration."""
    results = _ensure_results_dict(adata)

    if not filters:
        if len(results) == 1:
            ((cfg, payload),) = results.items()
            return cfg, payload
        else:
            raise ValueError(
                f"Multiple AA results present ({len(results)}). "
                "Specify filters (e.g., delta=..., init=..., n_archetypes=...)."
            )

    # Apply filters
    matches = [(cfg, payload) for cfg, payload in results.items() if _matches(cfg, filters)]

    if len(matches) == 0:
        raise ValueError(f"No AA result matches filters: {filters!r}")
    if len(matches) > 1:
        # Provide a short disambiguation hint (list a few distinguishing fields)
        examples = [
            {
                "n_archetypes": m[0].n_archetypes,
                "init": m[0].init,
                "optim": m[0].optim,
                "weight": m[0].weight,
                "delta": m[0].delta,
                "seed": m[0].seed,
            }
            for m in matches[:5]
        ]
        raise ValueError(
            f"{len(matches)} AA results match filters {filters!r}. "
            f"Please add more filters. First few matches: {examples}"
        )

    return matches[0]


def get_aa_result(adata, /, *, return_config: bool = False, **filters):
    """
    Fuzzy-get: with no filters require exactly one result; with filters require exactly one match.
    Filters may be any ArchetypeConfig field (e.g., delta=0.5, init="plus_plus", n_dimensions=[0,1,2]).
    For optim_kwargs, subset matching is used (e.g., optim_kwargs={"lr": 1e-2}).

    A warning is shown if the result was computed for other cells than `adata` contains now, for another order of the
    cells, or before their coordinates changed. The rows of `A` then do not describe the cells in `adata`.
    """
    cfg, payload = _find_aa_result(adata, filters)
    _warn_if_fit_is_outdated(adata, cfg, payload, allow_other_cells=False)
    return (cfg, payload) if return_config else payload


def delete_aa_result(adata: anndata.AnnData, /, **filters) -> dict[str, Any]:
    """
    Fuzzy-delete: same matching rules as get_aa_result.
    Deletes the uniquely identified entry from adata.uns['AA_results'] (along with dependent stores) and returns its payload.
    """
    cfg, payload = _find_aa_result(adata, filters)
    # Not `results.pop(cfg)`, which would also delete it from the parent of a view
    adata.uns["AA_results"] = {key: result for key, result in adata.uns["AA_results"].items() if key != cfg}
    _remove_results(adata, _DEPENDENT_RESULTS, cfg)
    return payload


def _ensure_cell_weights_dict(adata) -> dict:
    ensure_archetype_config_keys(adata, uns_keys=("AA_cell_weights",))
    weights = adata.uns.get("AA_cell_weights")
    if weights is None:
        raise ValueError(
            "No AA cell weights found in `adata.uns['AA_cell_weights']`. Run `compute_archetype_weights` first."
        )
    if not isinstance(weights, dict) or len(weights) == 0:
        raise ValueError("`adata.uns['AA_cell_weights']` is empty or not a dict.")
    return weights


def _ensure_metrics_dict(adata) -> dict:
    ensure_archetype_config_keys(adata, uns_keys=("AA_selection_metrics",))
    metrics = adata.uns.get("AA_selection_metrics")
    if metrics is None:
        raise ValueError(
            "No AA selection metrics found in `adata.uns['AA_selection_metrics']`. "
            "Run `compute_selection_metrics` first."
        )
    if not isinstance(metrics, dict) or len(metrics) == 0:
        raise ValueError("`adata.uns['AA_selection_metrics']` is empty or not a dict.")
    return metrics


def _ensure_bootstrap_dict(adata) -> dict:
    ensure_archetype_config_keys(adata, uns_keys=("AA_bootstrap",))
    bootstrap = adata.uns.get("AA_bootstrap")
    if bootstrap is None:
        raise ValueError(
            "No AA bootstrap results found in `adata.uns['AA_bootstrap']`. Run `compute_bootstrap_variance` first."
        )
    if not isinstance(bootstrap, dict) or len(bootstrap) == 0:
        raise ValueError("`adata.uns['AA_bootstrap']` is empty or not a dict.")
    return bootstrap


def get_aa_cell_weights(adata, /, *, return_config: bool = False, **filters):
    """
    Retrieve archetype-analysis cell weights stored in ``adata.uns['AA_cell_weights']``.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object containing stored cell weights.
    return_config : bool, default ``False``
        If True, return a tuple ``(ArchetypeConfig, weights)``, otherwise return only the weights.
    **filters :
        ArchetypeConfig fields used to disambiguate which weight matrix to return (e.g., ``n_archetypes=5``).

    Returns
    -------
    numpy.ndarray | tuple[ArchetypeConfig, numpy.ndarray]
        A copy of the cell-weight matrix, optionally with the associated ``ArchetypeConfig``.

    Raises
    ------
    ValueError
        If the weights were computed for other cells, or for the same cells in another order, because the rows would then
        belong to the wrong cells.

    Warns
    -----
    UserWarning
        If the coordinates of the cells have changed since the archetypes were computed.
    """
    weights_dict = _ensure_cell_weights_dict(adata)

    if not filters:
        if len(weights_dict) == 1:
            ((cfg, weights),) = weights_dict.items()
            weights = _weights_of_current_cells(adata, cfg, weights)
            return (cfg, weights) if return_config else weights
        raise ValueError(
            f"Multiple AA cell weight matrices present ({len(weights_dict)}). "
            "Specify filters (e.g., n_archetypes=..., init=...)."
        )

    matches = [(cfg, weights) for cfg, weights in weights_dict.items() if _matches(cfg, filters)]

    if len(matches) == 0:
        raise ValueError(f"No AA cell weights match filters: {filters!r}")
    if len(matches) > 1:
        examples = [
            {
                "n_archetypes": m[0].n_archetypes,
                "init": m[0].init,
                "optim": m[0].optim,
                "weight": m[0].weight,
                "delta": m[0].delta,
                "seed": m[0].seed,
            }
            for m in matches[:5]
        ]
        raise ValueError(
            f"{len(matches)} AA cell weight matrices match filters {filters!r}. "
            f"Please add more filters. First few matches: {examples}"
        )

    cfg, weights = matches[0]
    weights = _weights_of_current_cells(adata, cfg, weights)
    return (cfg, weights) if return_config else weights


def get_aa_metrics(adata, /, *, return_config: bool = False, **filters):
    """
    Retrieve archetypal analysis selection metrics stored in ``adata.uns['AA_selection_metrics']``.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object containing AA selection diagnostics.
    return_config : bool, default ``False``
        If True, return a tuple ``(ArchetypeConfig, dataframe)``, otherwise return only the DataFrame.
    **filters :
        ArchetypeConfig fields used to disambiguate which metrics table to return (e.g., ``n_archetypes=5``).

    Returns
    -------
    pandas.DataFrame | tuple[ArchetypeConfig, pandas.DataFrame]
        The selection-metrics DataFrame, optionally with the associated ``ArchetypeConfig``.

    Warns
    -----
    UserWarning
        If the table was computed from other data or other archetypes than `adata` contains now.
    """
    metrics_dict = _ensure_metrics_dict(adata)

    if not filters:
        if len(metrics_dict) == 1:
            ((cfg, df),) = metrics_dict.items()
            _warn_if_tables_are_outdated(
                adata, {cfg: df}, content="selection metrics", function="compute_selection_metrics"
            )
            return (cfg, df) if return_config else df
        raise ValueError(
            f"Multiple AA selection metrics present ({len(metrics_dict)}). "
            "Specify filters (e.g., n_archetypes=..., init=...)."
        )

    matches = [(cfg, df) for cfg, df in metrics_dict.items() if _matches(cfg, filters)]

    if len(matches) == 0:
        raise ValueError(f"No AA selection metrics match filters: {filters!r}")
    if len(matches) > 1:
        examples = [
            {
                "n_archetypes": m[0].n_archetypes,
                "init": m[0].init,
                "optim": m[0].optim,
                "weight": m[0].weight,
                "delta": m[0].delta,
                "seed": m[0].seed,
            }
            for m in matches[:5]
        ]
        raise ValueError(
            f"{len(matches)} AA selection metric tables match filters {filters!r}. "
            f"Please add more filters. First few matches: {examples}"
        )

    cfg, df = matches[0]
    _warn_if_tables_are_outdated(adata, {cfg: df}, content="selection metrics", function="compute_selection_metrics")
    return (cfg, df) if return_config else df


def get_aa_bootstrap(adata, /, *, return_config: bool = False, **filters):
    """
    Retrieve bootstrap variance results stored in ``adata.uns['AA_bootstrap']``.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object containing cached bootstrap runs.
    return_config : bool, default ``False``
        If True, return a tuple ``(ArchetypeConfig, dataframe)``, otherwise return only the DataFrame.
    **filters :
        ArchetypeConfig fields used to disambiguate which bootstrap table to return (e.g., ``n_archetypes=5``).

    Returns
    -------
    pandas.DataFrame | tuple[ArchetypeConfig, pandas.DataFrame]
        The bootstrap DataFrame, optionally with the associated ``ArchetypeConfig``.

    Warns
    -----
    UserWarning
        If the table was computed from other data or other archetypes than `adata` contains now.
    """
    bootstrap_dict = _ensure_bootstrap_dict(adata)

    if not filters:
        if len(bootstrap_dict) == 1:
            ((cfg, df),) = bootstrap_dict.items()
            _warn_if_tables_are_outdated(
                adata, {cfg: df}, content="bootstrap results", function="compute_bootstrap_variance"
            )
            return (cfg, df) if return_config else df
        raise ValueError(
            f"Multiple AA bootstrap entries present ({len(bootstrap_dict)}). "
            "Specify filters (e.g., n_archetypes=..., init=...)."
        )

    matches = [(cfg, df) for cfg, df in bootstrap_dict.items() if _matches(cfg, filters)]

    if len(matches) == 0:
        raise ValueError(f"No AA bootstrap entries match filters: {filters!r}")
    if len(matches) > 1:
        examples = [
            {
                "n_archetypes": m[0].n_archetypes,
                "init": m[0].init,
                "optim": m[0].optim,
                "weight": m[0].weight,
                "delta": m[0].delta,
                "seed": m[0].seed,
            }
            for m in matches[:5]
        ]
        raise ValueError(
            f"{len(matches)} AA bootstrap entries match filters {filters!r}. "
            f"Please add more filters. First few matches: {examples}"
        )

    cfg, df = matches[0]
    _warn_if_tables_are_outdated(adata, {cfg: df}, content="bootstrap results", function="compute_bootstrap_variance")
    return (cfg, df) if return_config else df
