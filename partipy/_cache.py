"""Rules for storing results in ``adata.uns`` and for using stored results again.

Each fit in ``adata.uns["AA_results"]`` records the data that it was computed from. All other stores contain results that
were computed from such a fit, so they are only valid together with the fit that is stored under the same configuration.
"""

from __future__ import annotations

import functools
import hashlib
import sys
import warnings
from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from types import FrameType
from typing import Any, ParamSpec, TypeVar

import anndata
import numpy as np
import pandas as pd
from scipy import sparse as sp

from .io import ensure_archetype_config_keys
from .schema import ArchetypeConfig

P = ParamSpec("P")
R = TypeVar("R")

# Also assumed for fits of versions up to 0.3.4, which do not contain the number of restarts
_DEFAULT_N_RESTARTS = 5

# Results that contain nothing to check whether they belong to the stored archetypes. They are removed with them.
_DEPENDENT_RESULTS = {
    "AA_cell_weights": "cell weights",
    "AA_t_ratio": "t-ratio",
    "AA_permutation": "permutation results",
}


# -----------------------------
# Messages
# -----------------------------
_shown_messages: ContextVar[set[str] | None] = ContextVar("_shown_messages", default=None)


def _show_messages_once(function: Callable[P, R]) -> Callable[P, R]:
    """
    Show each message only once per call of `function`, for example not for every number of archetypes.

    Python itself only does this until some code changes the filters for warnings, as happens during the fits.
    """

    @functools.wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        if _shown_messages.get() is not None:  # called by another function with this decorator
            return function(*args, **kwargs)
        token = _shown_messages.set(set())
        try:
            return function(*args, **kwargs)
        finally:
            _shown_messages.reset(token)

    return wrapper


def _warn(message: str) -> None:
    """Show a warning that refers to the line which called ParTIpy, and not to a line in ParTIpy."""
    shown = _shown_messages.get()
    if shown is not None:
        if message in shown:
            return
        shown.add(message)

    package = __name__.partition(".")[0]
    frame: FrameType | None = sys._getframe()
    stacklevel = 1
    while frame is not None and frame.f_globals.get("__name__", "").partition(".")[0] == package:
        frame = frame.f_back
        stacklevel += 1
    warnings.warn(message, UserWarning, stacklevel=stacklevel)


# -----------------------------
# Access to the stores
# -----------------------------
def _get_stored(adata: anndata.AnnData, uns_key: str, config: ArchetypeConfig) -> Any:
    """Return the result that is stored under `config`, or None."""
    ensure_archetype_config_keys(adata, uns_keys=(uns_key,))
    store = adata.uns.get(uns_key)
    return store.get(config) if isinstance(store, Mapping) else None


def _store_result(adata: anndata.AnnData, uns_key: str, config: ArchetypeConfig, result: Any) -> None:
    """
    Store a result under `config`.

    A view shares its stores with its parent. Changing a store in place would therefore change the parent, too, while
    assigning a new one makes the view an independent object.
    """
    ensure_archetype_config_keys(adata, uns_keys=(uns_key,))
    store = adata.uns.get(uns_key)
    adata.uns[uns_key] = {**store, config: result} if isinstance(store, Mapping) else {config: result}


def _remove_results(adata: anndata.AnnData, uns_keys: Iterable[str], config: ArchetypeConfig) -> list[str]:
    """Remove the results that are stored under `config`, and return the keys of the stores that contained one."""
    removed = []
    for uns_key in uns_keys:
        if _get_stored(adata, uns_key, config) is not None:
            remaining = {key: result for key, result in adata.uns[uns_key].items() if key != config}
            adata.uns[uns_key] = remaining  # `del` has no effect on views, so assign first
            if not remaining:
                del adata.uns[uns_key]
            removed.append(uns_key)
    return removed


# -----------------------------
# Does a stored fit belong to the current data?
# -----------------------------
def _extract_obsm_array(
    adata: anndata.AnnData,
    obsm_key: str,
    n_dimensions: Iterable[int] | None = None,
    *,
    preserve_float32: bool = True,
) -> np.ndarray:
    """Extract ``adata.obsm[obsm_key]`` (dense, sparse, or DataFrame) as a 2D float32/float64 array."""
    if obsm_key not in adata.obsm:
        raise ValueError(f"'{obsm_key}' not found in `adata.obsm`. Available keys: {list(adata.obsm.keys())}")
    raw: Any = adata.obsm[obsm_key]
    arr = np.asarray(raw.toarray()) if sp.issparse(raw) else np.asarray(raw)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix in `adata.obsm['{obsm_key}']`, got shape {arr.shape}.")
    target_dtype = np.float32 if (preserve_float32 and arr.dtype == np.float32) else np.float64
    out = np.asarray(arr, dtype=target_dtype)
    if n_dimensions is not None:
        dims = list(n_dimensions)
        if len(dims) == 0:
            raise ValueError(f"Configured `n_dimensions` for `adata.obsm['{obsm_key}']` must not be empty.")
        if min(dims) < 0 or max(dims) >= out.shape[1]:
            raise ValueError(
                f"Configured dimension indices ({min(dims)}..{max(dims)}) are out of bounds for available dimensions "
                f"({out.shape[1]}) in `adata.obsm['{obsm_key}']`."
            )
        out = out[:, dims]
    return out


def _hash_coordinates(X: np.ndarray) -> str:
    """Hash shape and coordinates in solver precision (preserving float64 variation under large global offsets)."""
    hasher = hashlib.sha256()
    hasher.update(f"{X.shape}:".encode())
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    hasher.update(X32.data)
    if X.size > 0 and X.dtype != np.float32:
        X64 = np.asarray(X, dtype=np.float64)
        if np.all(np.isfinite(X64)):
            mean64 = X64.mean(axis=0, keepdims=True)
            Xc64 = X64 - mean64
            scale64 = float(np.sqrt(np.mean(Xc64 * Xc64)))
            max_mean = float(np.max(np.abs(mean64))) if mean64.size > 0 else 0.0
            if scale64 > 0.0 and max_mean > 1e3 * scale64:
                hasher.update(np.ascontiguousarray(mean64, dtype=np.float64).data)
                hasher.update(np.ascontiguousarray(Xc64, dtype=np.float32).data)
    return hasher.hexdigest()


def _hash_embedding(adata: anndata.AnnData, config: ArchetypeConfig) -> str | None:
    """Hash the coordinates that `config` refers to, or return None if `adata` does not contain them any more."""
    if config.obsm_key not in adata.obsm:
        return None
    raw: Any = adata.obsm[config.obsm_key]
    X = np.asarray(raw.toarray()) if sp.issparse(raw) else np.asarray(raw)
    if X.ndim != 2 or not config.n_dimensions:
        return None
    if min(config.n_dimensions) < 0 or max(config.n_dimensions) >= X.shape[1]:
        return None
    target_dtype = np.float32 if X.dtype == np.float32 else np.float64
    return _hash_coordinates(np.asarray(X[:, list(config.n_dimensions)], dtype=target_dtype))


def _has_same_cells(adata: anndata.AnnData, fit: Mapping[str, Any]) -> bool:
    """Compare the names and the order of the cells. A fit without names counts as a fit of the same cells."""
    names = fit.get("cell_index")
    return names is None or _names_match(adata, names)


def _names_match(adata: anndata.AnnData, names: Any) -> bool:
    return np.array_equal(np.asarray(names, dtype=object), adata.obs_names.to_numpy(dtype=object))


def _describe_data_change(
    adata: anndata.AnnData, config: ArchetypeConfig, fit: Mapping[str, Any], data_hash: str | None
) -> str | None:
    """
    Describe how the data have changed since `fit` was computed, or return None if they are the same.

    The hash decides, because a fit depends on nothing else: cells may have new names. Fits of versions up to 0.3.4 have
    no hash, so only the names of the cells can be compared. Fits that were added by hand can lack both.
    """
    fit_hash = fit.get("data_hash")
    cell_index = fit.get("cell_index")
    if cell_index is not None and len(cell_index) != adata.n_obs:
        return f"for {len(cell_index)} cells, but `adata` now has {adata.n_obs}"
    if fit_hash is not None and fit_hash == data_hash:
        return None
    if not _has_same_cells(adata, fit):
        return "for other cells, or for the same cells in another order"
    if fit_hash is not None and data_hash is not None:
        return f"before the coordinates in `adata.obsm['{config.obsm_key}']` changed"
    return None


def _get_current_fit(
    adata: anndata.AnnData, config: ArchetypeConfig, data_hash: str | None
) -> Mapping[str, Any] | None:
    """Return the stored fit, unless it was computed from other data."""
    fit = _get_stored(adata, "AA_results", config)
    if fit is None or _describe_data_change(adata, config, fit, data_hash) is not None:
        return None
    return fit


def _warn_if_fit_is_outdated(
    adata: anndata.AnnData, config: ArchetypeConfig, fit: Mapping[str, Any], *, allow_other_cells: bool
) -> None:
    """
    Warn if a stored fit is going to be used with data that it was not computed from.

    With `allow_other_cells`, only new coordinates of the same cells count. This is for functions that use nothing but
    the archetypes: those of all cells can be used on purpose for some of them, but in the same coordinate system.
    """
    if allow_other_cells and not _has_same_cells(adata, fit):
        return
    change = _describe_data_change(adata, config, fit, _hash_embedding(adata, config))
    if change is not None:
        _warn(f"The stored archetypes were computed {change}. Run `compute_archetypes` again to update them.")


# -----------------------------
# Number of restarts
# -----------------------------
def _get_n_restarts(
    fit: Mapping[str, Any],
    adata: anndata.AnnData | None = None,
    config: ArchetypeConfig | None = None,
) -> int:
    if "n_restarts" in fit:
        return int(fit["n_restarts"])
    if adata is not None and config is not None:
        metrics = _get_stored(adata, "AA_selection_metrics", config)
        if (
            isinstance(metrics, pd.DataFrame)
            and not metrics.empty
            and "n_restarts" in metrics.columns
            and _belongs_to_fit(metrics, config, fit)
        ):
            return int(metrics["n_restarts"].iloc[0])
    return _DEFAULT_N_RESTARTS


def _resolve_n_restarts(
    n_restarts: int | None,
    fit: Mapping[str, Any] | None,
    adata: anndata.AnnData | None = None,
    config: ArchetypeConfig | None = None,
) -> int:
    """
    Return the number of restarts that the result must have, given the stored `fit` for the same data (or None).

    It is never lower than that of the stored fit, which would otherwise be replaced by a worse one. If `fit` has this
    number, it can be used as it is.
    """
    if fit is None:
        return _DEFAULT_N_RESTARTS if n_restarts is None else int(n_restarts)
    return max(int(n_restarts) if n_restarts is not None else 0, _get_n_restarts(fit, adata, config))


# -----------------------------
# Does a stored result belong to the stored fit?
# -----------------------------
def _belongs_to_fit(table: pd.DataFrame, config: ArchetypeConfig, fit: Mapping[str, Any]) -> bool:
    """Check whether a table with selection metrics or bootstrap results was computed from the archetypes in `fit`."""
    if "varexpl" in table.columns:
        if "n_restarts" in fit and "n_restarts" in table.columns:
            if int(table["n_restarts"].iloc[0]) != int(fit["n_restarts"]):
                return False
        return "varexpl" in fit and float(table["varexpl"].iloc[0]) == float(fit["varexpl"])
    columns = [f"{config.obsm_key}_{dim}" for dim in config.n_dimensions]
    if not {"reference", *columns}.issubset(table.columns):
        return False
    reference = table.loc[table["reference"].astype(bool), columns]
    return np.array_equal(reference.to_numpy(), fit["Z"])


def _warn_if_tables_are_outdated(
    adata: anndata.AnnData,
    tables: Mapping[ArchetypeConfig, Any],
    *,
    content: str,
    function: str,
    allow_other_cells: bool = False,
) -> None:
    """Warn if stored tables were not computed from the current data and the stored archetypes."""
    hashes: dict[tuple[str, tuple[int, ...]], str | None] = {}
    outdated = []
    for config, table in tables.items():
        fit = _get_stored(adata, "AA_results", config)
        if fit is None or not isinstance(table, pd.DataFrame) or table.empty:
            continue  # there is nothing to compare
        if not _belongs_to_fit(table, config, fit):
            outdated.append(config.n_archetypes)
            continue
        if allow_other_cells and not _has_same_cells(adata, fit):
            continue
        embedding = (config.obsm_key, config.n_dimensions)
        if embedding not in hashes:
            hashes[embedding] = _hash_embedding(adata, config)
        if _describe_data_change(adata, config, fit, hashes[embedding]) is not None:
            outdated.append(config.n_archetypes)
    if outdated:
        _warn(
            f"The {content} stored for {', '.join(map(str, sorted(outdated)))} archetypes were computed from other data "
            f"or other archetypes than `adata` contains now. Run `{function}` again to update them."
        )


def _weights_to_frame(weights: np.ndarray, obs_names: pd.Index) -> pd.DataFrame:
    """Add the names of the cells, because nothing else shows later which cell a row belongs to."""
    return pd.DataFrame(weights, index=obs_names, columns=[f"archetype_{i}" for i in range(weights.shape[1])])


def _weights_of_current_cells(
    adata: anndata.AnnData, config: ArchetypeConfig, weights: pd.DataFrame | np.ndarray
) -> np.ndarray:
    """
    Return a copy of stored cell weights as an array. Refuse weights of other cells, and warn if they are outdated.

    Versions up to 0.3.4 stored them without the names of the cells. The names in the stored fit are used for them instead,
    unless the fit has another number of cells. Then only the number of cells can be compared.
    """
    fit = _get_stored(adata, "AA_results", config)
    names = weights.index if isinstance(weights, pd.DataFrame) else (fit or {}).get("cell_index")
    if names is not None and len(names) == len(weights):
        same_cells = _names_match(adata, names)
    else:
        same_cells = len(weights) == adata.n_obs
    if not same_cells:
        raise ValueError(
            "The stored cell weights were computed for other cells, or for the same cells in another order. "
            "Run `compute_archetype_weights` again."
        )
    if fit is not None:
        _warn_if_fit_is_outdated(adata, config, fit, allow_other_cells=True)
    return np.asarray(weights).copy(order="C")  # bypass pandas < 3.0 DataFrame.__array__(copy=True) view bug
