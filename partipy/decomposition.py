import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import anndata
import numpy as np
import pandas as pd
import plotnine as pn
from numba import jit, prange
from scipy.sparse import issparse
from sklearn.decomposition import PCA
from tqdm import tqdm

from ._threading import _NUMBA_PARALLEL, _can_use_numba_parallel, _capped_threadpool_limits, _resolve_n_jobs

_SHUFFLE_PARALLEL_MIN_WORK = 200_000
_MULTITHREAD_BLAS_MIN_WORK = 40_000_000


@jit(nopython=True, inline="always", nogil=True)  # pragma: no cover
def _shuffle_one_column(X_src: np.ndarray, X_dst: np.ndarray, col: int, seed: np.uint64) -> None:
    """Copy column `col` and apply unbiased Lemire-2019 Fisher-Yates shuffle seeded by `(seed, col)`."""
    n_rows = X_src.shape[0]
    for r in range(n_rows):
        X_dst[r, col] = X_src[r, col]
    c1 = np.uint64(0x9E3779B97F4A7C15)
    c2 = np.uint64(0xBF58476D1CE4E5B9)
    c3 = np.uint64(0x94D049BB133111EB)
    two32 = np.uint64(0x100000000)
    mask32 = np.uint64(0xFFFFFFFF)

    init = seed + np.uint64(col) * c1
    init = (init ^ (init >> np.uint64(30))) * c2
    init = (init ^ (init >> np.uint64(27))) * c3
    state = init ^ (init >> np.uint64(31))

    for i in range(n_rows - 1, 0, -1):
        s = np.uint64(i + 1)
        state = state + c1
        z = state
        z = (z ^ (z >> np.uint64(30))) * c2
        z = (z ^ (z >> np.uint64(27))) * c3
        x = (z ^ (z >> np.uint64(31))) >> np.uint64(32)
        m = x * s
        low = m & mask32
        if low < s:
            t = (two32 - s) % s
            while low < t:
                state = state + c1
                z = state
                z = (z ^ (z >> np.uint64(30))) * c2
                z = (z ^ (z >> np.uint64(27))) * c3
                x = (z ^ (z >> np.uint64(31))) >> np.uint64(32)
                m = x * s
                low = m & mask32
        j = int(m >> np.uint64(32))
        tmp = X_dst[i, col]
        X_dst[i, col] = X_dst[j, col]
        X_dst[j, col] = tmp


@jit(nopython=True, cache=True, nogil=True)  # pragma: no cover
def _shuffle_columns_serial(X_src: np.ndarray, X_dst: np.ndarray, seed: np.uint64) -> None:
    for col in range(X_src.shape[1]):
        _shuffle_one_column(X_src, X_dst, col, seed)


@jit(nopython=True, parallel=_NUMBA_PARALLEL, cache=True, nogil=True)  # pragma: no cover
def _shuffle_columns_parallel(X_src: np.ndarray, X_dst: np.ndarray, seed: np.uint64) -> None:
    for col in prange(X_src.shape[1]):
        _shuffle_one_column(X_src, X_dst, col, seed)


def compute_shuffled_pca(
    adata: anndata.AnnData,
    layer_key: None | str = None,
    mask_var: None | str = None,
    n_components: int = 50,
    n_shuffle: int = 50,
    seed: int | None = 42,
    save_to_anndata: bool = True,
    n_jobs: int | None = None,
    **pca_kwargs,
) -> None | pd.DataFrame:
    """
    Compute PCA on the data and compare it to shuffled data to determine significant components.

    Parameters
    ----------
    adata : anndata.AnnData
        Annotated data object containing the data to analyze.
    layer_key : str, default `None`
        Key for the layer in adata to use for PCA. If None, uses adata.X.
    mask_var : str, default `None`
        String referring to an array in var, for example `"highly_variable"`.
    n_components : int, default `50`
        Number of PCA components to compute.
    n_shuffle : int, default `50`
        Number of times to shuffle the data for comparison.
    seed : int, default `42`
        Random seed for reproducibility.
    save_to_anndata : bool, default `True`
        If True, save the results to adata.uns["AA_pca"]. If False, return a DataFrame.
    n_jobs : int | None, default `None`
        Number of parallel workers used across shuffled PCA fits (`None` politely uses up to 4
        available CPU cores, `1` runs serially, and `-1` uses all available CPU cores).
    **pca_kwargs : keyword arguments
        Additional keyword arguments to pass to the PCA constructor.

    Returns
    -------
    None or pd.DataFrame
        If save_to_anndata is True, saves the results to adata.uns["AA_pca"]. Otherwise, returns a DataFrame with the results.
    """
    if mask_var:
        if mask_var not in adata.var.columns.to_list():
            raise ValueError(f"mask_var '{mask_var}' not found in adata.var columns.")
        mask_col = adata.var[mask_var]
        if not pd.api.types.is_bool_dtype(mask_col) or bool(np.asarray(pd.isna(mask_col), dtype=bool).any()):
            raise ValueError(f"mask_var '{mask_var}' must be a boolean array without missing values.")
    if n_components < 1:
        raise ValueError("n_components must be at least 1.")
    if n_shuffle < 2:
        raise ValueError("n_shuffle must be at least 2.")
    eff_jobs = _resolve_n_jobs(n_jobs, n_shuffle)
    if n_components > adata.shape[1]:
        raise ValueError(
            f"n_components ({n_components}) cannot be larger than the number of features ({adata.shape[1]})."
        )
    mask_arr = np.asarray(adata.var[mask_var], dtype=bool) if mask_var else np.ones(adata.shape[1], dtype=bool)
    X_raw: Any = adata[:, mask_arr].X if layer_key is None else adata[:, mask_arr].layers[layer_key]
    if X_raw is None:
        raise ValueError("Selected expression matrix in AnnData is None.")
    X: Any = X_raw.copy()
    n_samples, n_features = X.shape
    if n_samples < 2:
        raise ValueError(f"compute_shuffled_pca requires at least 2 samples (got n_samples={n_samples}).")
    if n_components > min(n_samples, n_features):
        raise ValueError(
            f"n_components ({n_components}) cannot exceed min(n_samples, n_features) = {min(n_samples, n_features)} "
            f"(got shape {X.shape})."
        )
    # if we center the data, we can anyway densify it!
    if issparse(X):
        X = X.toarray()
    if not (X.dtype.byteorder in ("=", "|") and X.dtype.char in ("f", "d")):
        X = X.astype(np.float64)
    feature_means = X.mean(axis=0)
    X -= feature_means

    rng = np.random.default_rng(seed)
    seeds = rng.choice(a=int(1e9), size=n_shuffle, replace=False)

    base_pca_kwargs = dict(pca_kwargs)
    has_explicit_random_state = "random_state" in base_pca_kwargs
    explicit_rs = base_pca_kwargs.pop("random_state", None)
    if not has_explicit_random_state:
        unshuffled_rs: Any = int(rng.integers(0, 2**31 - 1))
        iter_pca_rs: list[Any] = [int(s) for s in seeds]
    elif isinstance(explicit_rs, np.random.RandomState):
        unshuffled_rs = int(explicit_rs.randint(0, 2**31 - 1))
        iter_pca_rs = [int(explicit_rs.randint(0, 2**31 - 1)) for _ in range(n_shuffle)]
    else:
        unshuffled_rs = explicit_rs
        iter_pca_rs = [explicit_rs for _ in range(n_shuffle)]

    n_work = n_samples * n_features
    serial_blas_cap = 4 if n_work >= _MULTITHREAD_BLAS_MIN_WORK else 1

    unshuffled_pca_kwargs = dict(base_pca_kwargs)
    unshuffled_pca_kwargs["copy"] = True
    with _capped_threadpool_limits(serial_blas_cap):
        pca_unshuffled = PCA(n_components=n_components, random_state=unshuffled_rs, **unshuffled_pca_kwargs).fit(X)
    variance_unshuffled = pca_unshuffled.explained_variance_

    X_f = np.asfortranarray(X)
    del X

    shuffle_pca_kwargs = dict(base_pca_kwargs)
    shuffle_pca_kwargs.setdefault("copy", False)

    variance_shuffled = np.zeros((n_shuffle, n_components), dtype=np.float32)
    if eff_jobs == 1:
        X_perm = np.empty_like(X_f)
        pbar = tqdm(iterable=enumerate(seeds), total=n_shuffle)
        with _capped_threadpool_limits(4):
            use_par_shuffle = n_features > 1 and _can_use_numba_parallel(n_work, min_work=_SHUFFLE_PARALLEL_MIN_WORK)
            for shuffle_iter, seed_value in pbar:
                seed_u64 = np.uint64(int(seed_value))
                if use_par_shuffle:
                    _shuffle_columns_parallel(X_f, X_perm, seed_u64)
                else:
                    _shuffle_columns_serial(X_f, X_perm, seed_u64)
                with _capped_threadpool_limits(serial_blas_cap):
                    pca_shuffled = PCA(
                        n_components=n_components,
                        random_state=iter_pca_rs[shuffle_iter],
                        **shuffle_pca_kwargs,
                    ).fit(X_perm)
                variance_shuffled[shuffle_iter, :] = pca_shuffled.explained_variance_
    else:
        tls = threading.local()

        def _single_shuffle_pca(shuffle_iter: int) -> np.ndarray:
            with _capped_threadpool_limits(1):
                buf: np.ndarray | None = getattr(tls, "buf", None)
                if buf is None:
                    buf = np.empty_like(X_f)
                    tls.buf = buf
                _shuffle_columns_serial(X_f, buf, np.uint64(int(seeds[shuffle_iter])))
                pca_shuffled = PCA(
                    n_components=n_components,
                    random_state=iter_pca_rs[shuffle_iter],
                    **shuffle_pca_kwargs,
                ).fit(buf)
                return np.asarray(pca_shuffled.explained_variance_, dtype=np.float32)

        with _capped_threadpool_limits(1), ThreadPoolExecutor(max_workers=eff_jobs) as pool:
            rows = list(tqdm(pool.map(_single_shuffle_pca, range(n_shuffle)), total=n_shuffle))
        variance_shuffled[:, :] = np.vstack(rows)

    variance_shuffled_mean = variance_shuffled.mean(axis=0)
    variance_shuffled_std = variance_shuffled.std(axis=0)

    df = pd.DataFrame(
        {
            "component": np.arange(n_components),
            "variance_unshuffled": variance_unshuffled,
            "variance_shuffled_mean": variance_shuffled_mean,
            "variance_shuffled_std": variance_shuffled_std,
            "variance_shuffled_mean+std": variance_shuffled_mean + variance_shuffled_std,
            "variance_shuffled_mean-std": variance_shuffled_mean - variance_shuffled_std,
        }
    )
    df["included"] = df["variance_unshuffled"] > df["variance_shuffled_mean+std"]

    if save_to_anndata:
        adata.uns["AA_pca"] = df
        return None
    else:
        return df


def plot_shuffled_pca(adata: anndata.AnnData) -> pn.ggplot:
    """
    Plot the results of the shuffled PCA analysis stored in adata.uns["AA_pca"].

    Parameters
    ----------
    adata : anndata.AnnData
        Annotated data object containing the shuffled PCA results in adata.uns["AA_pca"].

    Returns
    -------
    p : plotnine.ggplot
        A ggplot object visualizing the variance explained by the PCA components.
    """
    if "AA_pca" not in adata.uns:
        raise ValueError("No shuffled PCA results found in adata.uns['AA_pca']. Please run compute_shuffled_pca first.")
    df = adata.uns["AA_pca"]
    included_df = df.loc[df["included"]]
    has_included = not included_df.empty
    p = pn.ggplot(df)
    if has_included:
        max_component = int(included_df["component"].max())
        p = p + pn.geom_vline(xintercept=max_component, linetype="dashed", color="grey", alpha=0.75, size=1.0)
        title_str = f"0-{max_component} PC Components above Noise"
    else:
        title_str = "0 PC Components above Noise"
    p = (
        p
        + pn.geom_line(pn.aes(x="component", y="variance_shuffled_mean", color='"Shuffled"'), linetype="solid")
        + pn.geom_errorbar(
            pn.aes(
                x="component", ymin="variance_shuffled_mean-std", ymax="variance_shuffled_mean+std", color='"Shuffled"'
            ),
            size=1.5,
        )
        + pn.geom_point(pn.aes(x="component", y="variance_unshuffled", color='"Unshuffled"'), size=1.5)
        + pn.geom_line(pn.aes(x="component", y="variance_unshuffled", color='"Unshuffled"'), size=0.5)
        + pn.scale_color_manual(values={"Unshuffled": "black", "Shuffled": "grey"}, name="Data Type")
        + pn.labs(x="PC Component", y="Variance Explained", title=title_str)
        + pn.theme(legend_position="right", figure_size=(6, 3))
    )
    return p
