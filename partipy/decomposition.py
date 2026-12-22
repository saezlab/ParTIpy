from typing import Any

import anndata
import numpy as np
import pandas as pd
import plotnine as pn
from joblib import Parallel, delayed
from scipy.sparse import issparse
from sklearn.decomposition import PCA
from tqdm import tqdm

from ._threading import _capped_threadpool_limits


def compute_shuffled_pca(
    adata: anndata.AnnData,
    layer_key: None | str = None,
    mask_var: None | str = None,
    n_components: int = 50,
    n_shuffle: int = 50,
    seed: int | None = 42,
    save_to_anndata: bool = True,
    n_jobs: int = 1,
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
    n_jobs : int, default `1`
        Number of parallel jobs used across shuffled PCA fits (`-1` uses all available cores).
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
        if not adata.var[mask_var].dtype == bool:
            raise ValueError(f"mask_var '{mask_var}' must be a boolean array.")
    if n_components < 1:
        raise ValueError("n_components must be at least 1.")
    if n_shuffle < 2:
        raise ValueError("n_shuffle must be at least 2.")
    if n_components > adata.shape[1]:
        raise ValueError(
            f"n_components ({n_components}) cannot be larger than the number of features ({adata.shape[1]})."
        )
    if mask_var:
        mask_vec = adata.var[mask_var].copy()
    else:
        mask_vec = adata.var.index.copy()
    if layer_key is None:
        X = adata[:, mask_vec].X.copy()
    else:
        X = adata[:, mask_vec].layers[layer_key].copy()
    n_samples, n_features = X.shape
    if n_components > min(n_samples, n_features):
        raise ValueError(
            f"n_components ({n_components}) cannot exceed min(n_samples, n_features) = {min(n_samples, n_features)} "
            f"(got shape {X.shape})."
        )
    # if we center the data, we can anyway densify it!
    if issparse(X):
        X = X.toarray()
    if not np.issubdtype(X.dtype, np.floating):
        X = X.astype(np.float64, copy=False)
    feature_means = X.mean(axis=0)
    X -= feature_means
    # total_variance = np.sum(X**2) / n_samples # same for X_perm, since permutation corresponds to mulitplication with orthogonal matrix
    X_f = np.asfortranarray(X)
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

    with _capped_threadpool_limits(4):
        pca_unshuffled = PCA(n_components=n_components, random_state=unshuffled_rs, **base_pca_kwargs).fit(X)
    variance_unshuffled = pca_unshuffled.explained_variance_

    variance_shuffled = np.zeros((n_shuffle, n_components), dtype=np.float32)
    if n_jobs == 1:
        X_perm = np.empty_like(X_f)
        pbar = tqdm(iterable=enumerate(seeds), total=n_shuffle)
        with _capped_threadpool_limits(4):
            for shuffle_iter, seed_value in pbar:
                rng_inner = np.random.default_rng(seed=int(seed_value))
                for col_idx in range(n_features):
                    X_perm[:, col_idx] = X_f[:, col_idx]
                    rng_inner.shuffle(X_perm[:, col_idx])
                pca_shuffled = PCA(
                    n_components=n_components, random_state=iter_pca_rs[shuffle_iter], **base_pca_kwargs
                ).fit(X_perm)
                variance_shuffled[shuffle_iter, :] = pca_shuffled.explained_variance_
    else:

        def _single_shuffle_pca(seed_value: int, pca_rs_val: Any) -> np.ndarray:
            with _capped_threadpool_limits(1):
                rng_inner = np.random.default_rng(seed=int(seed_value))
                X_perm_local = np.empty_like(X_f)
                for col_idx in range(n_features):
                    X_perm_local[:, col_idx] = X_f[:, col_idx]
                    rng_inner.shuffle(X_perm_local[:, col_idx])
                pca_shuffled = PCA(n_components=n_components, random_state=pca_rs_val, **base_pca_kwargs).fit(
                    X_perm_local
                )
                return np.asarray(pca_shuffled.explained_variance_, dtype=np.float32)

        pairs = list(zip((int(s) for s in seeds), iter_pca_rs, strict=True))
        rows = Parallel(n_jobs=n_jobs)(
            delayed(_single_shuffle_pca)(s_val, rs_val) for s_val, rs_val in tqdm(pairs, total=n_shuffle)
        )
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
