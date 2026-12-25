"""Functions to calculate which features (e.g. genes or covariates) are enriched at each archetype."""

import warnings
from collections.abc import Mapping
from typing import Any, Literal

import anndata
import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.spatial.distance import cdist
from scipy.special import stdtr
from scipy.stats import hypergeom, mannwhitneyu, ttest_ind
from statsmodels.stats.multitest import multipletests

from ._cache import _store_result, _weights_to_frame
from ._enrichment_jit import _compute_gene_enrichment_csc_jit, _compute_gene_enrichment_dense_jit
from .paretoti import _resolve_aa_result, _validate_aa_config, _validate_aa_results, get_aa_cell_weights


def _extract_obsm_matrix(adata: anndata.AnnData, obsm_key: str, n_dimensions: list[int]) -> np.ndarray:
    """Extract selected embedding dimensions from ``adata.obsm[obsm_key]`` as a dense 2D float64 array."""
    obsm_raw = adata.obsm[obsm_key]
    if sp.issparse(obsm_raw):
        obsm_sp: Any = obsm_raw
        obsm_arr = np.asarray(obsm_sp.toarray(), dtype=np.float64)
    else:
        obsm_arr = np.asarray(obsm_raw, dtype=np.float64)
    return obsm_arr[:, n_dimensions]


def compute_archetype_weights(
    adata: anndata.AnnData,
    mode: str = "automatic",
    length_scale: None | float = None,
    save_to_anndata: bool = True,
    result_filters: Mapping[str, Any] | None = None,
) -> None | np.ndarray:
    """
    Calculate weights for the data points based on their distance to archetypes using a squared exponential kernel.

    Parameters
    ----------
    adata : anndata.AnnData
        An AnnData object containing the data and archetypes. The data should be stored in `adata.obsm[obsm_key]`
        and the archetypes in `adata.uns["AA_results"]["Z"]`.
    mode : str, default `automatic`
        The mode for determining the length scale of the kernel:
        - "automatic": The length scale is calculated as half the median distance from the data centroid to the archetypes.
        - "manual": The length scale is provided by the user via the `length_scale` parameter.
    length_scale : float, default `None`
        If `mode="manual"`, this is the user-defined length scale for the kernel. If `mode="automatic"`, it is calculated automatically.
    save_to_anndata : bool, default `True`
        If `True`, the weights are saved to `adata.uns["AA_cell_weights"]` under the resolved AA configuration, as a
        DataFrame with the names of the cells. Use `get_aa_cell_weights` to get them as a NumPy array. If `False`, the
        weights are returned as a NumPy array.
    result_filters : Mapping[str, Any] | None, default `None`
        Filters forwarded to ``_resolve_aa_result`` to select the AA configuration for which weights are computed.

    Returns
    -------
    np.ndarray
        - If `save_to_anndata` is True, weights are stored in ``adata.uns["AA_cell_weights"]`` and ``None`` is returned.
        - If `save_to_anndata` is False, the computed weights are returned as a NumPy array.
    """
    # input validation
    if "AA_config" in adata.uns:
        _validate_aa_config(adata=adata)
    _validate_aa_results(adata=adata)

    config, payload = _resolve_aa_result(adata, result_filters=result_filters)

    obsm_key = config.obsm_key
    n_dimensions = list(config.n_dimensions)
    X_arr = _extract_obsm_matrix(adata, obsm_key, n_dimensions)
    Z = payload.get("Z")
    if Z is None:
        raise ValueError("Matched AA payload does not contain 'Z'.")
    Z_arr = np.asarray(Z, dtype=np.float64)

    if X_arr.shape[0] == 0 or Z_arr.shape[0] == 0:
        raise ValueError("Input coordinates `X` and archetype coordinates `Z` must be non-empty.")
    if not (np.all(np.isfinite(X_arr)) and np.all(np.isfinite(Z_arr))):
        raise ValueError("Input coordinates `X` and archetype coordinates `Z` must contain only finite values.")

    # Calculate or validate length_scale based on mode
    if mode == "automatic":
        centroid = np.mean(X_arr, axis=0, keepdims=True)
        ls_val = float(np.median(cdist(centroid, Z_arr)) / 2.0)
    elif mode == "manual":
        if length_scale is None:
            raise ValueError("For 'manual' mode, 'length_scale' must be provided.")
        if (
            isinstance(length_scale, bool)
            or not isinstance(length_scale, (int, float, np.number))
            or not np.isfinite(length_scale)
            or float(length_scale) <= 0.0
        ):
            raise ValueError("`length_scale` must be a finite positive number.")
        ls_val = float(length_scale)
    else:
        raise ValueError("Mode must be either 'automatic' or 'manual'.")
    print(f"Applied length scale is {ls_val:.2f}.")

    # Weight calculation with two-stage log-sum-exp stabilization in float64
    n_cells = X_arr.shape[0]
    n_arch = Z_arr.shape[0]
    if not np.isfinite(ls_val) or ls_val <= 0.0:
        # Degenerate zero-spread automatic mode: uniform 1/K row affinities -> 1/N after column normalization
        weights = np.full((n_cells, n_arch), 1.0 / float(n_cells), dtype=np.float32)
    else:
        euclidean_dist = cdist(X_arr, Z_arr)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            d_min = np.min(euclidean_dist, axis=1, keepdims=True)
            diff_scaled = (euclidean_dist - d_min) / ls_val
            sum_scaled = (euclidean_dist + d_min) / ls_val
            log_affinities = np.where(
                euclidean_dist <= d_min,
                0.0,
                -0.5 * diff_scaled * sum_scaled,
            )
            row_affinities = np.exp(log_affinities)
            row_sums = row_affinities.sum(axis=1, keepdims=True)
            log_row_weights = log_affinities - np.log(row_sums)

            col_max = np.max(log_row_weights, axis=0, keepdims=True)
            finite_col = np.isfinite(col_max)
            shifted_col = np.where(finite_col, log_row_weights - col_max, -np.inf)
            col_weights = np.exp(shifted_col)

            if not np.all(finite_col):
                delta_sq = (euclidean_dist - d_min) * (euclidean_dist + d_min)
                for k_idx in np.where(~finite_col[0])[0]:
                    min_delta = np.min(delta_sq[:, k_idx])
                    if np.isfinite(min_delta):
                        col_weights[:, k_idx] = (delta_sq[:, k_idx] <= min_delta).astype(np.float64)
                    else:
                        col_weights[:, k_idx] = 1.0

            col_sums = col_weights.sum(axis=0, keepdims=True)
            weights_f64 = np.where(
                col_sums > 0.0,
                col_weights / np.where(col_sums > 0.0, col_sums, 1.0),
                1.0 / float(n_cells),
            )
        weights = weights_f64.astype(np.float32)

    if save_to_anndata:
        _store_result(adata, "AA_cell_weights", config, _weights_to_frame(weights, adata.obs_names))
        return None

    return weights


def compute_archetype_expression(
    adata: anndata.AnnData,
    layer: str | None = None,
    result_filters: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Calculate a weighted average gene expression profile for each archetype.

    This function computes the weighted average of gene expression across cells for each archetype.
    The weights should be based on the distance of cells to the archetypes, as computed by `calculate_weights`.

    Parameters
    ----------
    adata : anndata.AnnData
        An AnnData object containing the gene expression data and weights. The weights should be stored in
        ``adata.uns["AA_cell_weights"]`` keyed by the corresponding ``ArchetypeConfig``.
    layer : str, default `None`
        The layer of the AnnData object to use for gene expression. If `None`, ``adata.X`` is used. For Pareto analysis of AA data,
        z-scaled data is recommended.
    result_filters : Mapping[str, Any] | None, default `None`
        Filters applied to ``ArchetypeConfig`` entries to select the optimization configuration whose weights should be used.

    Returns
    -------
    pd.DataFrame
        A DataFrame of shape (n_archetypes, n_genes) with weighted pseudobulk expression profiles.
    """
    filters = dict(result_filters or {})
    _, weights = get_aa_cell_weights(adata, return_config=True, **filters)
    weights_t = np.asarray(weights).T

    if layer is None:
        expr = adata.X
    elif layer not in adata.layers:
        raise ValueError("Invalid layer")
    else:
        expr = adata.layers[layer]

    if expr is None:
        raise ValueError("Expression matrix is None.")

    if sp.issparse(expr):
        expr_sp: Any = expr
        pseudobulk = np.asarray(weights_t @ expr_sp)
    else:
        expr_arr = np.asarray(expr)
        if expr_arr.dtype == np.float16:
            expr_arr = expr_arr.astype(np.float32)
        pseudobulk = np.asarray(weights_t @ expr_arr)

    pseudobulk_df = pd.DataFrame(pseudobulk, columns=adata.var_names)
    pseudobulk_df.columns.name = None

    return pseudobulk_df


def _prepare_process_enrichment_tables(
    est: pd.DataFrame,
    pval: pd.DataFrame,
    n: int,
    p_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, list[Any], list[Any]]:
    """Validate process enrichment inputs and return transposed float64 tables with resolved keys."""
    if not ((p_threshold > 0.0) and (p_threshold <= 1.0)):
        raise ValueError("`p_threshold` must be a valid p value")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise ValueError("`n` must be an integer >= 1.")
    if est.shape != pval.shape:
        raise ValueError("`est` and `pval` must have the same shape.")
    if not est.index.is_unique or not pval.index.is_unique:
        raise ValueError("`est` and `pval` must have unique archetype index labels.")
    if not est.columns.is_unique or not pval.columns.is_unique:
        raise ValueError("`est` and `pval` must have unique process column names.")

    if not est.index.equals(pval.index):
        if set(est.index.tolist()) != set(pval.index.tolist()):
            raise ValueError("`est` and `pval` must have matching archetype index labels.")
        pval = pval.loc[est.index]
    if not est.columns.equals(pval.columns):
        if set(est.columns.tolist()) != set(pval.columns.tolist()):
            raise ValueError("`est` and `pval` must have matching process column names.")
        pval = pval.loc[:, est.columns]

    archetype_columns = est.index.tolist()
    if any(col in {"Process", "specificity"} for col in archetype_columns):
        raise ValueError("Archetype index labels must not use reserved names 'Process' or 'specificity'.")

    proc_index = pd.Index(est.columns.tolist()) if isinstance(est.columns, pd.CategoricalIndex) else est.columns.copy()
    arch_index = pd.Index(archetype_columns)

    est_vals = est.to_numpy(dtype=np.float64)
    pval_vals = pval.to_numpy(dtype=np.float64)
    est_t = pd.DataFrame(est_vals.T, index=proc_index, columns=arch_index)
    pval_t = pd.DataFrame(pval_vals.T, index=proc_index, columns=arch_index)

    n_arch = len(archetype_columns)
    is_default_zero_based = archetype_columns == list(range(n_arch)) or archetype_columns == [
        str(i) for i in range(n_arch)
    ]
    result_keys: list[Any] = list(range(n_arch)) if is_default_zero_based else list(archetype_columns)
    return est_t, pval_t, pval_vals, archetype_columns, result_keys


def _build_archetype_process_df(
    est_t: pd.DataFrame,
    pval_t: pd.DataFrame,
    sig_mask: np.ndarray,
    archetype_column: Any,
    archetype_columns: list[Any],
) -> pd.DataFrame:
    """Construct the filtered process table with specificity, ``act_*``, and ``pval_*`` columns for one archetype."""
    top_processes = est_t.loc[sig_mask].copy()
    top_processes_pval = pval_t.loc[sig_mask]

    arch_z_score = top_processes[[archetype_column]].to_numpy(dtype=np.float64)
    other_cols = [c for c in archetype_columns if c != archetype_column]
    if other_cols:
        other_z_scores = top_processes[other_cols].to_numpy(dtype=np.float64)
        top_processes["specificity"] = (arch_z_score - other_z_scores).min(axis=1)
    else:
        top_processes["specificity"] = arch_z_score[:, 0]

    for col in archetype_columns:
        top_processes[f"act_{col}"] = top_processes[col]
        top_processes[f"pval_{col}"] = top_processes_pval[col]

    return top_processes


def extract_enriched_processes(
    est: pd.DataFrame,
    pval: pd.DataFrame,
    order: str = "desc",
    n: int = 20,
    p_threshold: float = 0.05,
) -> dict[Any, pd.DataFrame]:
    """
    Extract top enriched biological processes for each archetype based on significance and enrichment score.

    This function filters and ranks biological processes using enrichment estimates (`est`) and p-values (`pval`)
    from decoupler output. For each archetype, it selects the top `n` processes with p-values below `p_threshold`,
    optionally sorting by the highest or lowest enrichment scores. It also computes a "specificity" score indicating
    how uniquely enriched a process is for a given archetype compared to others.

    Parameters
    ----------
    est : `pd.DataFrame`
        A DataFrame of shape (n_archetypes, n_processes) containing the estimated enrichment scores
        for each process and archetype.
    pval : `pd.DataFrame`
        A DataFrame of shape (n_archetypes, n_processes) containing the p-values corresponding to
        the enrichment scores in `est`.
    order : str, default `"desc"`
        The sorting order for selecting the top processes. Options are:

        - "desc": Selects the top `n` processes with the highest enrichment scores.
        - "asc": Selects the top `n` processes with the lowest enrichment scores.
    n : int, default `20`
        The number of top processes to extract per archetype.
    p_threshold : float, default `0.05`
        The p-value threshold for filtering processes. Only processes with p-values below this
        threshold are considered.

    Returns
    -------
    dict[Any, pd.DataFrame]
        A dictionary mapping each archetype key (`0..K-1` for default `0..K-1` / `"0".."K-1"` indices,
        or the custom label in `est.index` otherwise) to a DataFrame of the top `n` enriched processes.
        Each DataFrame has the following columns:
        - "Process": Name of the biological process.
        - "{archetype indices}": Enrichment score for that process.
        - "act_{archetype indices}": Duplicate enrichment score columns for future compatibility.
        - "pval_{archetype indices}": P-values corresponding to each enrichment score.
        - "specificity": A score indicating how uniquely enriched the process is in the given archetype.
    """
    if order not in ["desc", "asc"]:
        raise ValueError("`order` must be either 'desc' or 'asc'.")

    est_t, pval_t, pval_vals, archetype_columns, result_keys = _prepare_process_enrichment_tables(
        est=est,
        pval=pval,
        n=n,
        p_threshold=p_threshold,
    )

    results: dict[Any, pd.DataFrame] = {}
    n_int = int(n)
    for arch_idx, archetype_column in enumerate(archetype_columns):
        sig_mask = pval_vals[arch_idx] < p_threshold
        top_processes = _build_archetype_process_df(
            est_t=est_t,
            pval_t=pval_t,
            sig_mask=sig_mask,
            archetype_column=archetype_column,
            archetype_columns=archetype_columns,
        )

        if order == "desc":
            top_processes = top_processes.nlargest(n=n_int, columns=archetype_column).reset_index(names="Process")
        else:
            top_processes = top_processes.nsmallest(n=n_int, columns=archetype_column).reset_index(names="Process")

        results[result_keys[arch_idx]] = top_processes

    return results


def extract_specific_processes(
    est: pd.DataFrame,
    pval: pd.DataFrame,
    n: int = 20,
    p_threshold: float = 0.05,
) -> dict[Any, pd.DataFrame]:
    """
    Extract the top biological processes that are uniquely enriched in each archetype.

    This function identifies the top `n` biological processes for each archetype based on their
    enrichment scores (`est`) and associated p-values (`pval`). Only processes with p-values below
    `p_threshold` in a given archetype are considered. A "specificity" score is computed for each
    process, reflecting how much more enriched it is in the target archetype compared to others.

    Parameters
    ----------
    est : `pd.DataFrame`
        A DataFrame of shape (n_archetypes, n_processes) containing the estimated enrichment scores
        for each process and archetype.
    pval : `pd.DataFrame`
        A DataFrame of shape (n_archetypes, n_processes) containing the p-values corresponding to
        the enrichment scores in `est`.
    n : int, default: `20`
        The number of top processes to extract per archetype.
    p_threshold : float, default: `0.05`
        The p-value threshold for filtering processes. Only processes with p-values below this
        threshold are considered.

    Returns
    -------
    dict[Any, pd.DataFrame]
        A dictionary mapping each archetype key (`0..K-1` for default `0..K-1` / `"0".."K-1"` indices,
        or the custom label in `est.index` otherwise) to a DataFrame containing the top `n` processes
        specific to that archetype. Each DataFrame includes:
        - "Process": Name of the biological process.
        - "{archetype indices}": Enrichment score in the given archetype.
        - "act_{archetype indices}": Duplicate enrichment score columns for future compatibility.
        - "pval_{archetype indices}": P-values corresponding to each enrichment score.
        - "specificity": Score indicating how uniquely enriched the process is compared to other archetypes.
    """
    est_t, pval_t, pval_vals, archetype_columns, result_keys = _prepare_process_enrichment_tables(
        est=est,
        pval=pval,
        n=n,
        p_threshold=p_threshold,
    )

    results: dict[Any, pd.DataFrame] = {}
    n_int = int(n)
    for arch_idx, archetype_column in enumerate(archetype_columns):
        sig_mask = pval_vals[arch_idx] < p_threshold
        top_processes = _build_archetype_process_df(
            est_t=est_t,
            pval_t=pval_t,
            sig_mask=sig_mask,
            archetype_column=archetype_column,
            archetype_columns=archetype_columns,
        )
        top_processes = top_processes.nlargest(n=n_int, columns="specificity").reset_index(names="Process")
        results[result_keys[arch_idx]] = top_processes.copy()

    return results


def compute_meta_enrichment(
    adata: anndata.AnnData,
    meta_col: str,
    datatype: str = "automatic",
    result_filters: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Compute the enrichment of metadata categories across archetypes.

    This function estimates how enriched each metadata category is within each archetype using
    a weighted average approach. Weights are based on each cell’s contribution to each archetype
    (``adata.uns["AA_cell_weights"]``). It supports both categorical and continuous metadata.

    Steps for categorical data:
        1. One-hot encode the metadata column from `adata.obs[meta_col]`.
        2. Normalize the metadata so that the sum for each category equals 1 (column-wise).
        3. Compute weighted enrichment using cell weights.
        4. Normalize the resulting enrichment scores across metadata categories for each archetype (row-wise).

    Steps for continuous data:
        1. Compute the weighted average of the metadata per archetype.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object with categorical metadata in `adata.obs[meta_col]` and archetype weights
        stored in ``adata.uns["AA_cell_weights"]``.
    meta_col : str
        The name of the categorical metadata column in `adata.obs` to use for enrichment analysis.
    datatype : str, default `automatic`
        Specifies how to interpret the metadata column:
        - "automatic": infers type based on column dtype.
        - "categorical": treats the column as categorical and one-hot encodes it.
        - "continuous": treats the column as numeric and computes weighted averages.
    result_filters : Mapping[str, Any] | None, default `None`
        Filters applied to ``ArchetypeConfig`` entries to select the optimization configuration whose weights should be used.

    Returns
    -------
    pd.DataFrame
        A DataFrame of shape (n_archetypes, n_categories) for categorical data or
        (n_archetypes, 1) for continuous data, containing normalized enrichment scores
        or weighted averages respectively.
    """
    if meta_col not in adata.obs:
        raise ValueError("Metadata column does not exist")
    metadata: pd.Series[Any] = pd.Series(adata.obs[meta_col])
    _, weights = get_aa_cell_weights(adata, return_config=True, **dict(result_filters or {}))
    weights = np.array(weights.T, dtype=float, copy=True)

    if datatype == "automatic":
        if pd.api.types.is_bool_dtype(metadata) or isinstance(metadata.dtype, pd.CategoricalDtype):
            mode = "categorical"
        elif pd.api.types.is_numeric_dtype(metadata):
            mode = "continuous"
        elif pd.api.types.is_string_dtype(metadata) or pd.api.types.is_object_dtype(metadata):
            mode = "categorical"
        else:
            raise ValueError("Not a valid data type detected")
    elif datatype == "continuous" or datatype == "categorical":
        mode = datatype
    else:
        raise ValueError("Not a valid data type")

    if mode == "categorical":
        # One-hot encoding of metadata
        df_encoded = pd.get_dummies(metadata).astype(float)
        # Normalization (guard unused categories with zero count)
        col_sums = df_encoded.values.sum(axis=0, keepdims=True)
        col_sums = np.where(col_sums > 0.0, col_sums, 1.0)
        df_encoded = df_encoded / col_sums

        # Compute weighted enrichment
        weighted_meta = np.einsum("ij,jk->ik", weights, df_encoded)

        # Normalization
        row_sums = np.sum(weighted_meta, axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0.0, row_sums, 1.0)
        weighted_meta = weighted_meta / row_sums
        weighted_meta_df = pd.DataFrame(weighted_meta, columns=df_encoded.columns)

    elif mode == "continuous":
        meta_vals = metadata.to_numpy(dtype=float).reshape(-1, 1)
        valid_mask = ~np.isnan(meta_vals[:, 0])
        if not bool(np.any(valid_mask)):
            weighted_meta = np.full((weights.shape[0], 1), np.nan, dtype=float)
        else:
            valid_weights = weights[:, valid_mask]
            valid_meta = meta_vals[valid_mask]
            row_sums = valid_weights.sum(axis=1, keepdims=True)
            row_sums = np.where(row_sums > 0.0, row_sums, 1.0)
            valid_weights = valid_weights / row_sums  # ensure weights sum to 1 for the archetypes
            weighted_meta = np.einsum("ij,jk->ik", valid_weights, valid_meta)

        weighted_meta_df = pd.DataFrame(weighted_meta, columns=[meta_col])

    return weighted_meta_df


def _validate_enrichment_alpha(alpha: float) -> float:
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, int | float | np.number)
        or not np.isfinite(alpha)
        or not (0.0 < float(alpha) <= 1.0)
    ):
        raise ValueError(f"`alpha` must be a finite float in (0, 1], got {alpha!r}.")
    return float(alpha)


def _bh_adjust_nan_safe(pvals: np.ndarray, *, alpha: float) -> np.ndarray:
    valid = ~np.isnan(pvals)
    pval_adj = np.full(pvals.shape, np.nan, dtype=float)
    if np.any(valid):
        _, pval_adj_valid, _, _ = multipletests(pvals[valid], alpha=alpha, method="fdr_bh")
        pval_adj[valid] = pval_adj_valid
    return pval_adj


def _apply_multiple_testing_correction(
    enrichment_df: pd.DataFrame,
    *,
    alpha: float,
    p_adjust_scope: Literal["global", "per_archetype", "none"],
) -> None:
    if enrichment_df.empty:
        enrichment_df["pval_adj"] = pd.Series(dtype=float)
        enrichment_df["signif"] = pd.Series(dtype=bool)
        return

    if p_adjust_scope == "global":
        pval_adj = _bh_adjust_nan_safe(enrichment_df["pval"].to_numpy(dtype=float), alpha=alpha)
        enrichment_df["pval_adj"] = pval_adj
        enrichment_df["signif"] = enrichment_df["pval_adj"] <= alpha
    elif p_adjust_scope == "per_archetype":
        pval_vals = enrichment_df["pval"].to_numpy(dtype=float)
        pval_adj_all = np.full(len(enrichment_df), np.nan, dtype=float)
        for _arch_idx, idx in enrichment_df.groupby("arch_idx").groups.items():
            idx_arr = np.asarray(list(idx), dtype=int)
            pval_adj_all[idx_arr] = _bh_adjust_nan_safe(pval_vals[idx_arr], alpha=alpha)
        enrichment_df["pval_adj"] = pval_adj_all
        enrichment_df["signif"] = enrichment_df["pval_adj"] <= alpha
    elif p_adjust_scope == "none":
        enrichment_df["pval_adj"] = enrichment_df["pval"].to_numpy(dtype=float)
        enrichment_df["signif"] = enrichment_df["pval"] <= alpha
    else:
        raise ValueError(f"Unsupported p_adjust_scope: {p_adjust_scope}")


def _welch_pvalues_from_t_and_df(
    t_stats: np.ndarray,
    dfs: np.ndarray,
    alternative: Literal["two-sided", "greater", "less"],
) -> np.ndarray:
    pvals = np.full(t_stats.shape, np.nan, dtype=np.float64)
    valid = ~np.isnan(t_stats)
    if not np.any(valid):
        return pvals
    t_v = t_stats[valid]
    df_v = dfs[valid]
    if alternative == "two-sided":
        pv = np.minimum(2.0 * stdtr(df_v, -np.abs(t_v)), 1.0)
    elif alternative == "greater":
        pv = stdtr(df_v, -t_v)
    else:
        pv = stdtr(df_v, t_v)
    pvals[valid] = np.clip(pv, 0.0, 1.0)
    return pvals


def _eval_single_gene_fallback(
    gene_vec: np.ndarray,
    bin_id: np.ndarray,
    n_bins: int,
    test: Literal["ttest", "wilcox"],
    alternative: Literal["two-sided", "greater", "less"],
    require_max_in_bin0: bool,
    max_in_bin0_stat: Literal["mean", "median"],
) -> tuple[float, float, float, float, float, float, float, float, bool]:
    mask0 = bin_id == 0
    x0, x1 = gene_vec[mask0], gene_vec[~mask0]
    x0_valid = x0[~np.isnan(x0)]
    x1_valid = x1[~np.isnan(x1)]
    mean0 = float(np.mean(x0_valid)) if x0_valid.size > 0 else np.nan
    mean1 = float(np.mean(x1_valid)) if x1_valid.size > 0 else np.nan
    median0 = float(np.median(x0_valid)) if x0_valid.size > 0 else np.nan
    median1 = float(np.median(x1_valid)) if x1_valid.size > 0 else np.nan
    mean_diff = mean0 - mean1
    median_diff = median0 - median1

    max_in_bin0 = True
    if require_max_in_bin0:
        binned_stats = np.empty(n_bins, dtype=float)
        for b in range(n_bins):
            xb = gene_vec[bin_id == b]
            xb_valid = xb[~np.isnan(xb)]
            if xb_valid.size > 0:
                binned_stats[b] = float(np.mean(xb_valid)) if max_in_bin0_stat == "mean" else float(np.median(xb_valid))
            else:
                binned_stats[b] = -np.inf
        if bool(np.all(np.isneginf(binned_stats))):
            max_in_bin0 = False
        else:
            max_val = float(np.max(binned_stats))
            is_max = binned_stats == max_val
            max_in_bin0 = bool(is_max[0] and np.sum(is_max) == 1)

    if test == "ttest":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            stat_res, pval_res = ttest_ind(a=x0, b=x1, equal_var=False, alternative=alternative, nan_policy="omit")
    elif test == "wilcox":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            stat_res, pval_res = mannwhitneyu(x=x0, y=x1, alternative=alternative, method="auto")
        # SciPy >= 1.18 yields 0.0 / 0.0 = NaN for two-sided constant-tie vectors (where U == mu and var_U == 0)
        if np.isnan(pval_res) and x0.size > 0 and x1.size > 0 and not (np.isnan(x0).any() or np.isnan(x1).any()):
            pval_res = 1.0
    else:
        raise ValueError(f"{test} not supported")
    return (
        float(stat_res),
        float(pval_res),
        mean_diff,
        median_diff,
        mean0,
        mean1,
        median0,
        median1,
        max_in_bin0,
    )


def compute_quantile_based_gene_enrichment(
    adata: anndata.AnnData,
    result_filters: Mapping[str, Any] | None = None,
    layer: str = "X",
    n_bins: int = 10,
    test: Literal["ttest", "wilcox"] = "wilcox",
    *,
    alpha: float = 0.10,
    p_adjust_scope: Literal["global", "per_archetype", "none"] = "per_archetype",
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    require_max_in_bin0: bool = True,
    max_in_bin0_stat: Literal["mean", "median"] = "mean",
    require_positive_effect: bool = True,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Quantile-based distance-bin enrichment for genes

    Reference: https://github.com/AlonLabWIS/ParTI/blob/f51c5af896bbd12c8da0e1104d3ff7557bea0c30/ContinuousEnrichment.m

    Literature: {cite:p}`Adler2019,Korem2015,Hart2015`

    Implements the ParTI-style default contrast (closest bin vs all remaining cells)
    with:
      - per-gene Mann–Whitney U (Wilcoxon rank-sum) or Welch t-test,
      - BH-FDR correction,
      - optional ParTI-like "maximal in closest bin" criterion computed from binned mean/median,
      - optional positive-effect constraint (median_diff > 0 by default).

    Parameters
    ----------
    layer : str, default "X"
        Expression source. Use "X" for ``adata.X`` or provide a key from ``adata.layers``.
    max_in_bin0_stat : {"mean", "median"}, default "mean"
        Statistic used to determine whether bin 0 is the unique maximum.
    verbose : bool, default False
        If True, print progress and a short result summary.

    Returns
    -------
    pd.DataFrame
        One row per ``(arch_idx, gene)`` pair with the following columns:
        ``arch_idx``, ``gene``, ``stat``, ``pval``, ``pval_adj``, ``mean_diff``,
        ``median_diff``, ``mean_bin0``, ``mean_rest``, ``median_bin0``,
        ``median_rest``, ``max_in_bin0``, ``pos_effect``, ``signif``, ``enriched``.
        ``enriched`` is the final call after combining significance with any enabled
        constraints (``require_max_in_bin0`` and/or ``require_positive_effect``).
    """
    # --- input validation / config resolution (your project-specific helpers) ---
    _validate_aa_config(adata=adata)
    _validate_aa_results(adata=adata)

    if n_bins < 2:
        raise ValueError("n_bins must be >= 2.")

    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"Unsupported alternative: {alternative}")

    if max_in_bin0_stat not in ("mean", "median"):
        raise ValueError(f"Unsupported max_in_bin0_stat: {max_in_bin0_stat}")

    if test not in ("ttest", "wilcox"):
        raise ValueError(f"{test} not supported")

    alpha = _validate_enrichment_alpha(alpha)

    if p_adjust_scope not in ("global", "per_archetype", "none"):
        raise ValueError(f"Unsupported p_adjust_scope: {p_adjust_scope}")

    config, payload = _resolve_aa_result(adata, result_filters=result_filters)

    obsm_key = config.obsm_key
    n_dimensions = list(config.n_dimensions)
    X = _extract_obsm_matrix(adata, obsm_key, n_dimensions)

    Z = payload.get("Z")
    if Z is None:
        raise ValueError("Matched AA payload does not contain 'Z'.")

    if layer == "X":
        expr = adata.X
    elif layer in adata.layers:
        expr = adata.layers[layer]
    else:
        raise ValueError(f"Invalid layer: {layer}")

    if expr is None:
        raise ValueError("Expression matrix is None.")

    # distances: (n_cells, n_archetypes)
    euclidean_dist = cdist(X, Z)

    n_cells = adata.n_obs
    gene_names = np.asarray(adata.var.index)
    n_genes = len(gene_names)
    n_archetypes = Z.shape[0]

    if verbose:
        print(
            "Running quantile-based gene enrichment with "
            f"n_cells={n_cells}, n_genes={n_genes}, n_archetypes={n_archetypes}, "
            f"n_bins={n_bins}, test='{test}', p_adjust_scope='{p_adjust_scope}', layer='{layer}'."
        )

    bin_ids = np.empty((n_archetypes, n_cells), dtype=np.int32)
    bin_counts = np.empty((n_archetypes, n_bins), dtype=np.int64)
    min_group_size = n_cells
    for archetype_index in range(n_archetypes):
        if verbose:
            print(f"Processing archetype {archetype_index + 1}/{n_archetypes}.")
        d_vec = euclidean_dist[:, archetype_index]
        r_vec = np.argsort(np.argsort(d_vec))
        bin_id = np.minimum((r_vec * n_bins) // n_cells, n_bins - 1).astype(np.int32)
        counts = np.bincount(bin_id, minlength=n_bins)[:n_bins]
        n0 = int(counts[0])
        n1 = n_cells - n0
        if n0 < 2 or n1 < 2:
            raise ValueError(
                f"Too few cells in foreground/background for archetype {archetype_index}: n0={n0}, n1={n1}."
            )
        bin_ids[archetype_index, :] = bin_id
        bin_counts[archetype_index, :] = counts
        min_group_size = min(min_group_size, n0, n1)

    alt_code = 0 if alternative == "two-sided" else (1 if alternative == "greater" else 2)
    use_wilcox = test == "wilcox"
    use_median_bin_stat = max_in_bin0_stat == "median"
    is_sparse_expr = sp.issparse(expr)
    expr_csc: Any = None
    expr_dense: np.ndarray | None = None
    if is_sparse_expr:
        expr_sp: Any = expr
        expr_csc = expr_sp.tocsc()
        if not expr_csc.has_canonical_format:
            expr_csc = expr_csc.copy()
            expr_csc.sum_duplicates()
            expr_csc.sort_indices()
    else:
        expr_dense = np.asarray(expr)

    can_use_fast_jit = (not use_wilcox) or (min_group_size > 8 and n_cells > 16)

    if can_use_fast_jit and n_genes > 0:
        if is_sparse_expr:
            assert expr_csc is not None
            csc_data = np.ascontiguousarray(expr_csc.data, dtype=np.float64)
            csc_indices = np.ascontiguousarray(expr_csc.indices, dtype=np.int32)
            csc_indptr = np.ascontiguousarray(expr_csc.indptr, dtype=np.int64)
            (
                stat_arr,
                pval_or_df,
                mean_diff_arr,
                median_diff_arr,
                mean0_arr,
                mean1_arr,
                median0_arr,
                median1_arr,
                max_bin0_arr,
                nan_genes,
            ) = _compute_gene_enrichment_csc_jit(
                data=csc_data,
                indices=csc_indices,
                indptr=csc_indptr,
                n_cells=n_cells,
                bin_ids=bin_ids,
                bin_counts=bin_counts,
                use_wilcox=use_wilcox,
                alt_code=alt_code,
                require_max_in_bin0=require_max_in_bin0,
                use_median_bin_stat=use_median_bin_stat,
            )
        else:
            assert expr_dense is not None
            expr_f = np.asfortranarray(expr_dense, dtype=np.float64)
            (
                stat_arr,
                pval_or_df,
                mean_diff_arr,
                median_diff_arr,
                mean0_arr,
                mean1_arr,
                median0_arr,
                median1_arr,
                max_bin0_arr,
                nan_genes,
            ) = _compute_gene_enrichment_dense_jit(
                expr_f=expr_f,
                bin_ids=bin_ids,
                bin_counts=bin_counts,
                use_wilcox=use_wilcox,
                alt_code=alt_code,
                require_max_in_bin0=require_max_in_bin0,
                use_median_bin_stat=use_median_bin_stat,
            )

        pval_arr = pval_or_df if use_wilcox else _welch_pvalues_from_t_and_df(stat_arr, pval_or_df, alternative)

        nan_gene_indices = np.where(nan_genes != 0)[0]
        for g_idx in nan_gene_indices:
            if is_sparse_expr:
                assert expr_csc is not None
                gene_vec = np.asarray(expr_csc[:, g_idx].todense()).ravel()
            else:
                assert expr_dense is not None
                gene_vec = np.asarray(expr_dense[:, g_idx]).ravel()
            for arch_idx in range(n_archetypes):
                out_pos = arch_idx * n_genes + int(g_idx)
                (
                    stat_arr[out_pos],
                    pval_arr[out_pos],
                    mean_diff_arr[out_pos],
                    median_diff_arr[out_pos],
                    mean0_arr[out_pos],
                    mean1_arr[out_pos],
                    median0_arr[out_pos],
                    median1_arr[out_pos],
                    max_bin0_arr[out_pos],
                ) = _eval_single_gene_fallback(
                    gene_vec=gene_vec,
                    bin_id=bin_ids[arch_idx],
                    n_bins=n_bins,
                    test=test,
                    alternative=alternative,
                    require_max_in_bin0=require_max_in_bin0,
                    max_in_bin0_stat=max_in_bin0_stat,
                )
    else:
        n_total = n_archetypes * n_genes
        stat_arr = np.empty(n_total, dtype=np.float64)
        pval_arr = np.empty(n_total, dtype=np.float64)
        mean_diff_arr = np.empty(n_total, dtype=np.float64)
        median_diff_arr = np.empty(n_total, dtype=np.float64)
        mean0_arr = np.empty(n_total, dtype=np.float64)
        mean1_arr = np.empty(n_total, dtype=np.float64)
        median0_arr = np.empty(n_total, dtype=np.float64)
        median1_arr = np.empty(n_total, dtype=np.float64)
        max_bin0_arr = np.ones(n_total, dtype=bool)
        for g_idx in range(n_genes):
            if is_sparse_expr:
                assert expr_csc is not None
                gene_vec = np.asarray(expr_csc[:, g_idx].todense()).ravel()
            else:
                assert expr_dense is not None
                gene_vec = np.asarray(expr_dense[:, g_idx]).ravel()
            for arch_idx in range(n_archetypes):
                out_pos = arch_idx * n_genes + g_idx
                (
                    stat_arr[out_pos],
                    pval_arr[out_pos],
                    mean_diff_arr[out_pos],
                    median_diff_arr[out_pos],
                    mean0_arr[out_pos],
                    mean1_arr[out_pos],
                    median0_arr[out_pos],
                    median1_arr[out_pos],
                    max_bin0_arr[out_pos],
                ) = _eval_single_gene_fallback(
                    gene_vec=gene_vec,
                    bin_id=bin_ids[arch_idx],
                    n_bins=n_bins,
                    test=test,
                    alternative=alternative,
                    require_max_in_bin0=require_max_in_bin0,
                    max_in_bin0_stat=max_in_bin0_stat,
                )

    pos_effect_arr = (median_diff_arr > 0.0) if require_positive_effect else np.ones(n_archetypes * n_genes, dtype=bool)
    enrichment_df = pd.DataFrame(
        {
            "arch_idx": np.repeat(np.arange(n_archetypes, dtype=int), n_genes),
            "gene": np.tile(gene_names, n_archetypes),
            "stat": stat_arr,
            "pval": pval_arr,
            "mean_diff": mean_diff_arr,
            "median_diff": median_diff_arr,
            "mean_bin0": mean0_arr,
            "mean_rest": mean1_arr,
            "median_bin0": median0_arr,
            "median_rest": median1_arr,
            "max_in_bin0": max_bin0_arr,
            "pos_effect": pos_effect_arr,
            "pval_adj": np.nan,
            "signif": False,
            "enriched": False,
        }
    )

    # --- multiple testing correction ---
    if verbose:
        print(f"Applying BH-FDR correction with scope '{p_adjust_scope}'.")

    _apply_multiple_testing_correction(enrichment_df, alpha=alpha, p_adjust_scope=p_adjust_scope)

    # final "enriched" call: significance + (optional) ParTI-like maximality + (optional) positive effect
    if require_max_in_bin0 and require_positive_effect:
        enrichment_df["enriched"] = enrichment_df["signif"] & enrichment_df["max_in_bin0"] & enrichment_df["pos_effect"]
    elif require_max_in_bin0:
        enrichment_df["enriched"] = enrichment_df["signif"] & enrichment_df["max_in_bin0"]
    elif require_positive_effect:
        enrichment_df["enriched"] = enrichment_df["signif"] & enrichment_df["pos_effect"]
    else:
        enrichment_df["enriched"] = enrichment_df["signif"]

    if verbose:
        n_tests = len(enrichment_df)
        n_signif = int(enrichment_df["signif"].sum())
        n_enriched = int(enrichment_df["enriched"].sum())
        print(f"Finished: tested {n_tests} archetype-gene pairs, significant={n_signif}, enriched={n_enriched}.")

    return enrichment_df


def compute_quantile_based_continuous_enrichment(
    adata: anndata.AnnData,
    colnames: str | list[str],
    n_bins: int = 10,
    test: Literal["ttest", "wilcox"] = "wilcox",
    result_filters: Mapping[str, Any] | None = None,
    *,
    alpha: float = 0.10,
    p_adjust_scope: Literal["global", "per_archetype", "none"] = "per_archetype",
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    require_max_in_bin0: bool = True,
    max_in_bin0_stat: Literal["mean", "median"] = "mean",
    require_positive_effect: bool = True,
    ignore_nans: bool = False,
    verbose: bool = False,
):
    """
    Quantile-based distance-bin enrichment for continuous obs columns.

    Cells are ranked by distance to each archetype, split into equal-size bins, and
    the closest bin (bin 0) is contrasted against all remaining cells. This mirrors
    compute_quantile_based_gene_enrichment but evaluates numeric ``adata.obs`` columns.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object with AA configuration and archetype results.
    colnames : str or list[str]
        One or more numeric columns in ``adata.obs`` to test.
    n_bins : int, default 10
        Number of equal-size distance bins.
    test : {"ttest", "wilcox"}, default "wilcox"
        Statistical test used for the foreground vs background contrast.
    result_filters : Mapping[str, Any] | None, default None
        Filters forwarded to ``_resolve_aa_result`` to select the AA configuration.
    alpha : float, default 0.10
        Significance threshold applied to ``pval_adj`` (BH-FDR adjusted p-values by default,
        or raw ``pval`` when ``p_adjust_scope="none"``).
    p_adjust_scope : {"global", "per_archetype", "none"}, default "per_archetype"
        Multiple-testing correction scope for Benjamini–Hochberg FDR adjustment
        (per archetype, across all tested archetype-column pairs, or unadjusted).
    alternative : {"two-sided", "greater", "less"}, default "two-sided"
        Alternative hypothesis for the selected test.
    require_max_in_bin0 : bool, default True
        Require the bin-wise statistic to be maximal in the closest bin.
    max_in_bin0_stat : {"mean", "median"}, default "mean"
        Statistic used to determine whether bin 0 is the unique maximum.
    require_positive_effect : bool, default True
        Require ``median_bin0 > median_rest``.
    ignore_nans : bool, default False
        If True, drop NaNs per column before binning; otherwise raise.
    verbose : bool, default False
        If True, print progress and a short result summary.

    Returns
    -------
    pd.DataFrame
        One row per archetype and column with:
        ``arch_idx``, ``colname``, ``stat``, ``pval``, ``pval_adj``, ``mean_diff``, ``median_diff``,
        ``mean_bin0``, ``mean_rest``, ``median_bin0``, ``median_rest``,
        ``max_in_bin0``, ``pos_effect``, ``signif``, ``enriched``.
    """
    # input validation
    if "AA_config" in adata.uns:
        _validate_aa_config(adata=adata)
    _validate_aa_results(adata=adata)

    if n_bins < 2:
        raise ValueError("n_bins must be >= 2.")

    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"Unsupported alternative: {alternative}")

    if max_in_bin0_stat not in ("mean", "median"):
        raise ValueError(f"Unsupported max_in_bin0_stat: {max_in_bin0_stat}")

    alpha = _validate_enrichment_alpha(alpha)

    if p_adjust_scope not in ("global", "per_archetype", "none"):
        raise ValueError(f"Unsupported p_adjust_scope: {p_adjust_scope}")

    if isinstance(colnames, str):
        col_list = [colnames]
    else:
        col_list = list(colnames)
        if not col_list:
            raise ValueError("colnames must contain at least one column name.")

    for col in col_list:
        if col not in adata.obs.columns:
            raise KeyError(f"Column not found in adata.obs: {col}")
        if pd.api.types.is_bool_dtype(adata.obs[col]):
            raise TypeError(f"Column must be numeric (bool not allowed): {col}")
        if not pd.api.types.is_numeric_dtype(adata.obs[col]):
            raise TypeError(f"Column must be numeric: {col}")

    config, payload = _resolve_aa_result(adata, result_filters=result_filters)

    obsm_key = config.obsm_key
    n_dimensions = list(config.n_dimensions)
    X = _extract_obsm_matrix(adata, obsm_key, n_dimensions)
    Z = payload.get("Z")
    if Z is None:
        raise ValueError("Matched AA payload does not contain 'Z'.")

    euclidean_dist = cdist(X, Z)

    enrichment_rows: list[dict[str, Any]] = []
    n_archetypes = Z.shape[0]

    if verbose:
        print(
            "Running quantile-based continuous enrichment with "
            f"n_archetypes={n_archetypes}, n_columns={len(col_list)}, n_bins={n_bins}, "
            f"test='{test}', alpha={alpha:.3f}, alternative='{alternative}'."
        )

    for archetype_index in range(n_archetypes):
        if verbose:
            print(f"Processing archetype {archetype_index + 1}/{n_archetypes}.")

        d_vec_full = euclidean_dist[:, archetype_index]

        for col in col_list:
            obs_vec_full = adata.obs[col].to_numpy()

            if np.isnan(obs_vec_full).any():
                if not ignore_nans:
                    raise ValueError(f"NaNs found in adata.obs['{col}'].")
                valid_mask = ~np.isnan(obs_vec_full)
                d_vec = d_vec_full[valid_mask]
                obs_vec = obs_vec_full[valid_mask]
                if verbose:
                    n_dropped = int((~valid_mask).sum())
                    print(f"  Column '{col}': dropped {n_dropped} NaN cells; using {d_vec.shape[0]} cells for testing.")
            else:
                d_vec = d_vec_full
                obs_vec = obs_vec_full

            n_cells = d_vec.shape[0]
            if n_cells < 2:
                raise ValueError(f"Too few valid cells for column {col} at archetype {archetype_index}.")

            # ranks 0..n_cells-1 (ties broken by sort order)
            r_vec = np.argsort(np.argsort(d_vec))

            # equal-size bins in {0,...,n_bins-1}
            bin_id = (r_vec * n_bins) // n_cells
            bin_id = np.minimum(bin_id, n_bins - 1)  # defensive

            mask0 = bin_id == 0
            mask_rest = ~mask0

            if mask0.sum() < 2 or mask_rest.sum() < 2:
                raise ValueError(
                    f"Too few cells in foreground/background for archetype {archetype_index} "
                    f"and column {col}: n0={mask0.sum()}, n1={mask_rest.sum()}."
                )

            x0 = obs_vec[mask0]
            x1 = obs_vec[mask_rest]

            # effect sizes
            mean0 = float(np.mean(x0))
            mean1 = float(np.mean(x1))
            median0 = float(np.median(x0))
            median1 = float(np.median(x1))

            mean_diff = mean0 - mean1
            median_diff = median0 - median1

            # ParTI-like "maximal in closest bin" criterion based on binned stats
            max_in_bin0 = True
            if require_max_in_bin0:
                binned_stats = np.empty(n_bins, dtype=float)
                for b in range(n_bins):
                    xb = obs_vec[bin_id == b]
                    if xb.size:
                        binned_stats[b] = float(np.mean(xb)) if max_in_bin0_stat == "mean" else float(np.median(xb))
                    else:
                        binned_stats[b] = -np.inf
                max_val = np.nanmax(binned_stats)
                is_max = binned_stats == max_val
                max_in_bin0 = bool(is_max[0] and np.sum(is_max) == 1)

            # optional positive-effect constraint
            pos_effect = True
            if require_positive_effect:
                pos_effect = bool(median_diff > 0)

            # significance test (closest bin vs rest)
            match test:
                case "ttest":
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        stat, pval = ttest_ind(
                            a=x0,
                            b=x1,
                            equal_var=False,
                            alternative=alternative,
                            nan_policy="omit",
                        )
                case "wilcox":
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        stat, pval = mannwhitneyu(
                            x=x0,
                            y=x1,
                            alternative=alternative,
                            method="auto",
                        )
                    if (
                        np.isnan(pval)
                        and x0.size > 0
                        and x1.size > 0
                        and not (np.isnan(x0).any() or np.isnan(x1).any())
                    ):
                        pval = 1.0
                case _:
                    raise ValueError(f"{test} not supported")

            enrichment_rows.append(
                {
                    "arch_idx": int(archetype_index),
                    "colname": col,
                    "stat": float(stat),
                    "pval": float(pval),
                    "pval_adj": np.nan,
                    "mean_diff": float(mean_diff),
                    "median_diff": float(median_diff),
                    "mean_bin0": mean0,
                    "mean_rest": mean1,
                    "median_bin0": median0,
                    "median_rest": median1,
                    "max_in_bin0": bool(max_in_bin0),
                    "pos_effect": bool(pos_effect),
                    "signif": False,
                    "enriched": False,
                }
            )

    enrichment_df = pd.DataFrame(enrichment_rows)
    _apply_multiple_testing_correction(enrichment_df, alpha=alpha, p_adjust_scope=p_adjust_scope)
    if require_max_in_bin0 and require_positive_effect:
        enrichment_df["enriched"] = enrichment_df["signif"] & enrichment_df["max_in_bin0"] & enrichment_df["pos_effect"]
    elif require_max_in_bin0:
        enrichment_df["enriched"] = enrichment_df["signif"] & enrichment_df["max_in_bin0"]
    elif require_positive_effect:
        enrichment_df["enriched"] = enrichment_df["signif"] & enrichment_df["pos_effect"]
    else:
        enrichment_df["enriched"] = enrichment_df["signif"]

    if verbose:
        n_tests = len(enrichment_df)
        n_signif = int(enrichment_df["signif"].sum())
        n_enriched = int(enrichment_df["enriched"].sum())
        print(f"Finished: tested {n_tests} archetype-column pairs, significant={n_signif}, enriched={n_enriched}.")

    return enrichment_df


def compute_quantile_based_categorical_enrichment(
    adata: anndata.AnnData,
    colnames: str | list[str],
    n_bins: int = 10,
    test: Literal["hypergeometric"] = "hypergeometric",
    result_filters: Mapping[str, Any] | None = None,
    *,
    alpha: float = 0.10,
    p_adjust_scope: Literal["global", "per_archetype", "none"] = "per_archetype",
    contrast: Literal["rest", "furthest"] = "rest",
    require_max_in_bin0: bool = True,
    min_category_count: int = 100,
    ignore_nans: bool = False,
    verbose: bool = False,
):
    """
    Quantile-based distance-bin enrichment for categorical obs columns.

    Cells are ranked by distance to each archetype, split into equal-size bins, and
    category over-representation near each archetype is tested using a hypergeometric
    test (one-sided). By default, the closest bin is contrasted against all remaining
    cells, with an option to use the furthest bin as background.

    The max-in-bin0 criterion is computed using an enrichment curve defined as the
    ratio of bin frequency to global frequency for each category.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object with AA configuration and archetype results.
    colnames : str or list[str]
        One or more categorical columns in ``adata.obs`` to test.
    n_bins : int, default 10
        Number of equal-size distance bins.
    test : {"hypergeometric"}, default "hypergeometric"
        Statistical test used for the foreground vs background contrast.
    result_filters : Mapping[str, Any] | None, default None
        Filters forwarded to ``_resolve_aa_result`` to select the AA configuration.
    alpha : float, default 0.10
        Significance threshold applied to ``pval_adj`` (BH-FDR adjusted p-values by default,
        or raw ``pval`` when ``p_adjust_scope="none"``).
    p_adjust_scope : {"global", "per_archetype", "none"}, default "per_archetype"
        Multiple-testing correction scope for Benjamini–Hochberg FDR adjustment
        (per archetype, across all tested archetype-category pairs, or unadjusted).
    contrast : {"rest", "furthest"}, default "rest"
        Background definition: all remaining cells or only the furthest bin.
    require_max_in_bin0 : bool, default True
        Require the enrichment curve to be maximal in the closest bin.
    min_category_count : int, default 100
        Minimum global count required for a category to be tested.
    ignore_nans : bool, default False
        If True, drop NaNs per column before binning; otherwise raise.
    verbose : bool, default False
        If True, print progress and a short result summary.

    Returns
    -------
    pd.DataFrame
        One row per archetype, column, and category with:
        ``arch_idx``, ``colname``, ``category``, ``stat``, ``pval``, ``pval_adj``, ``signif``,
        ``enriched``, ``max_in_bin0``, ``n_bin0``, ``n_rest``, ``k_bin0``, ``k_rest``.
    """
    # input validation
    if "AA_config" in adata.uns:
        _validate_aa_config(adata=adata)
    _validate_aa_results(adata=adata)

    if n_bins < 2:
        raise ValueError("n_bins must be >= 2.")

    if test != "hypergeometric":
        raise ValueError(f"{test} not supported")

    if contrast not in ("rest", "furthest"):
        raise ValueError(f"Unsupported contrast: {contrast}")

    if min_category_count < 1:
        raise ValueError("min_category_count must be >= 1.")

    alpha = _validate_enrichment_alpha(alpha)

    if p_adjust_scope not in ("global", "per_archetype", "none"):
        raise ValueError(f"Unsupported p_adjust_scope: {p_adjust_scope}")

    if isinstance(colnames, str):
        col_list = [colnames]
    else:
        col_list = list(colnames)
        if not col_list:
            raise ValueError("colnames must contain at least one column name.")

    for col in col_list:
        if col not in adata.obs.columns:
            raise KeyError(f"Column not found in adata.obs: {col}")
        series = adata.obs[col]
        if pd.api.types.is_bool_dtype(series):
            continue
        if (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):
            continue
        raise TypeError(f"Column must be categorical, string/object, or bool: {col}")

    config, payload = _resolve_aa_result(adata, result_filters=result_filters)

    obsm_key = config.obsm_key
    n_dimensions = list(config.n_dimensions)
    X = _extract_obsm_matrix(adata, obsm_key, n_dimensions)
    Z = payload.get("Z")
    if Z is None:
        raise ValueError("Matched AA payload does not contain 'Z'.")

    euclidean_dist = cdist(X, Z)

    enrichment_rows: list[dict[str, Any]] = []
    n_archetypes = Z.shape[0]

    if verbose:
        print(
            "Running quantile-based categorical enrichment with "
            f"n_archetypes={n_archetypes}, n_columns={len(col_list)}, n_bins={n_bins}, "
            f"contrast='{contrast}', min_category_count={min_category_count}."
        )

    for archetype_index in range(n_archetypes):
        if verbose:
            print(f"Processing archetype {archetype_index + 1}/{n_archetypes}.")

        d_vec_full = euclidean_dist[:, archetype_index]

        for col in col_list:
            obs_series = adata.obs[col]
            obs_vec_full = obs_series.to_numpy()

            na_mask = pd.isna(obs_vec_full)
            if na_mask.any():
                if not ignore_nans:
                    raise ValueError(f"NaNs found in adata.obs['{col}'].")
                valid_mask = ~na_mask
                d_vec = d_vec_full[valid_mask]
                obs_vec = obs_vec_full[valid_mask]
                if verbose:
                    n_dropped = int((~valid_mask).sum())
                    print(f"  Column '{col}': dropped {n_dropped} NaN cells; using {d_vec.shape[0]} cells for testing.")
            else:
                d_vec = d_vec_full
                obs_vec = obs_vec_full

            n_cells = d_vec.shape[0]
            if n_cells < 2:
                raise ValueError(f"Too few valid cells for column {col} at archetype {archetype_index}.")

            # ranks 0..n_cells-1 (ties broken by sort order)
            r_vec = np.argsort(np.argsort(d_vec))

            # equal-size bins in {0,...,n_bins-1}
            bin_id = (r_vec * n_bins) // n_cells
            bin_id = np.minimum(bin_id, n_bins - 1)  # defensive

            mask0 = bin_id == 0
            if contrast == "rest":
                mask_bg = ~mask0
            else:
                mask_bg = bin_id == (n_bins - 1)

            if mask0.sum() < 2 or mask_bg.sum() < 2:
                raise ValueError(
                    f"Too few cells in foreground/background for archetype {archetype_index} "
                    f"and column {col}: n0={mask0.sum()}, n1={mask_bg.sum()}."
                )

            if isinstance(obs_series.dtype, pd.CategoricalDtype):
                categories: Any = obs_series.cat.categories
            else:
                categories = pd.unique(obs_vec)

            global_counts = pd.Series(obs_vec).value_counts(dropna=False)
            eligible_categories = [cat for cat in categories if global_counts.get(cat, 0) >= min_category_count]
            if not eligible_categories:
                raise ValueError(f"No categories in {col} meet min_category_count={min_category_count}.")
            if verbose:
                print(f"  Column '{col}': testing {len(eligible_categories)} eligible categories.")

            for cat in eligible_categories:
                k_total = int(global_counts.get(cat, 0))
                global_freq = k_total / n_cells

                # enrichment curve based on bin-wise frequency / global frequency
                max_in_bin0 = True
                if require_max_in_bin0:
                    binned_enrichment = np.empty(n_bins, dtype=float)
                    for b in range(n_bins):
                        bmask = bin_id == b
                        n_b = int(bmask.sum())
                        if n_b == 0:
                            binned_enrichment[b] = -np.inf
                            continue
                        k_b = int((obs_vec[bmask] == cat).sum())
                        freq_b = k_b / n_b
                        binned_enrichment[b] = freq_b / global_freq if global_freq > 0 else -np.inf
                    max_val = np.nanmax(binned_enrichment)
                    is_max = binned_enrichment == max_val
                    max_in_bin0 = bool(is_max[0] and np.sum(is_max) == 1)

                k_bin0 = int((obs_vec[mask0] == cat).sum())
                n_bin0 = int(mask0.sum())

                if contrast == "rest":
                    k_bg = int((obs_vec[mask_bg] == cat).sum())
                    n_bg = int(mask_bg.sum())
                    M = n_cells
                    K = k_total
                else:
                    k_bg = int((obs_vec[mask_bg] == cat).sum())
                    n_bg = int(mask_bg.sum())
                    M = n_bin0 + n_bg
                    K = k_bin0 + k_bg

                # one-sided over-representation
                pval = float(hypergeom.sf(k_bin0 - 1, M, K, n_bin0))

                enrichment_rows.append(
                    {
                        "arch_idx": int(archetype_index),
                        "colname": col,
                        "category": cat,
                        "stat": float(k_bin0),
                        "pval": pval,
                        "pval_adj": np.nan,
                        "signif": False,
                        "enriched": False,
                        "max_in_bin0": bool(max_in_bin0),
                        "n_bin0": n_bin0,
                        "n_rest": n_bg,
                        "k_bin0": k_bin0,
                        "k_rest": k_bg,
                    }
                )

    enrichment_df = pd.DataFrame(enrichment_rows)
    _apply_multiple_testing_correction(enrichment_df, alpha=alpha, p_adjust_scope=p_adjust_scope)
    if require_max_in_bin0:
        enrichment_df["enriched"] = enrichment_df["signif"] & enrichment_df["max_in_bin0"]
    else:
        enrichment_df["enriched"] = enrichment_df["signif"]

    if verbose:
        n_tests = len(enrichment_df)
        n_signif = int(enrichment_df["signif"].sum())
        n_enriched = int(enrichment_df["enriched"].sum())
        print(
            f"Finished: tested {n_tests} archetype-column-category rows, significant={n_signif}, enriched={n_enriched}."
        )

    return enrichment_df
