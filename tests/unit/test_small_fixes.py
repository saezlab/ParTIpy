"""Regression tests for the six small bug fixes following PR #67."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import partipy as pt
import pytest
from partipy.arch import AA
from partipy.paretoti import _project_on_affine_subspace
from scipy import sparse as sp

pytestmark = pytest.mark.github_actions


def _make_simplex_adata(n_cells: int = 120, n_dims: int = 3, seed: int = 0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    corners = np.array([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]], dtype=np.float32)
    if n_dims < 3:
        corners = corners[:, :n_dims]
    elif n_dims > 3:
        pad = rng.normal(scale=0.5, size=(3, n_dims - 3)).astype(np.float32)
        corners = np.hstack([corners, pad])
    weights = rng.dirichlet([0.6, 0.6, 0.6], size=n_cells).astype(np.float32)
    X = (weights @ corners + rng.normal(scale=0.15, size=(n_cells, n_dims))).astype(np.float32)
    adata = ad.AnnData(X=np.abs(rng.normal(size=(n_cells, 6))).astype(np.float32))
    adata.obsm["X_pca"] = X
    pt.set_obsm(adata, "X_pca", n_dims)
    return adata


# 1. t_ratio_significance matches stored restart count by default and supports n_restarts override
def test_t_ratio_significance_matches_restarts_and_uses_plus_one_estimator(monkeypatch: pytest.MonkeyPatch) -> None:
    adata = _make_simplex_adata(n_cells=90, n_dims=3, seed=4)
    pt.compute_archetypes(adata, n_archetypes=3, n_restarts=3, n_jobs=1, seed=11)

    fit_calls = 0
    orig_fit = AA.fit

    def counting_fit(self: AA, X: np.ndarray) -> AA:
        nonlocal fit_calls
        fit_calls += 1
        return orig_fit(self, X)

    monkeypatch.setattr(AA, "fit", counting_fit)
    res = pt.t_ratio_significance(adata, n_iter=4, n_jobs=1, seed=7, save_permutation_results=True)
    # 4 permutations * 3 restarts each = 12 fits (observed fit reused from AA_results)
    assert fit_calls == 12
    # Strong simplex signal: 0 permutations beat observed, so (+1) estimator yields 1 / (4 + 1) == 0.2
    assert res["rss_p_value"] == pytest.approx(1.0 / 5.0)
    assert 1.0 / 5.0 <= res["t_ratio_p_value"] <= 1.0

    # Explicit n_restarts override evaluates both observed and permuted data with that restart count
    # without overwriting stored AA_results or AA_t_ratio
    stored_fit_before = pt.get_aa_result(adata, n_archetypes=3)
    stored_t_before = next(iter(adata.uns["AA_t_ratio"].values()))
    fit_calls = 0
    res_override = pt.t_ratio_significance(adata, n_iter=4, n_restarts=2, n_jobs=1, seed=7)
    # 2 restarts on observed + 4 * 2 restarts on permutations = 10 fits
    assert fit_calls == 10
    assert pt.get_aa_result(adata, n_archetypes=3) is stored_fit_before
    assert next(iter(adata.uns["AA_t_ratio"].values())) == stored_t_before

    # Matches a fresh object originally fitted with n_restarts=2
    adata_2 = _make_simplex_adata(n_cells=90, n_dims=3, seed=4)
    monkeypatch.setattr(AA, "fit", orig_fit)
    pt.compute_archetypes(adata_2, n_archetypes=3, n_restarts=2, n_jobs=1, seed=11)
    res_direct_2 = pt.t_ratio_significance(adata_2, n_iter=4, n_jobs=1, seed=7)
    assert res_override == pytest.approx(res_direct_2, abs=1e-12)

    with pytest.raises(ValueError, match="n_restarts"):
        pt.t_ratio_significance(adata, n_iter=2, n_restarts=0)


# 2. compute_archetypes respects return_result and save_to_anndata consistently across fresh and cached calls
@pytest.mark.parametrize("archetypes_only", [False, True])
def test_compute_archetypes_return_contract(archetypes_only: bool) -> None:
    adata = _make_simplex_adata()

    # save_to_anndata=False alone returns results without mutating AA_results
    uns_out = pt.compute_archetypes(
        adata, n_archetypes=3, n_restarts=1, n_jobs=1, save_to_anndata=False, archetypes_only=archetypes_only
    )
    assert uns_out is not None
    assert "AA_results" not in adata.uns
    if archetypes_only:
        assert isinstance(uns_out, np.ndarray) and uns_out.shape == (3, 3)
    else:
        assert isinstance(uns_out, tuple) and len(uns_out) == 5

    # Default save_to_anndata=True, return_result=False returns None on BOTH first and second (cached) call
    first = pt.compute_archetypes(adata, n_archetypes=3, n_restarts=1, n_jobs=1, archetypes_only=archetypes_only)
    second = pt.compute_archetypes(
        adata, n_archetypes=3, n_restarts=1, n_jobs=1, verbose=True, archetypes_only=archetypes_only
    )
    assert first is None
    assert second is None

    # Explicit return_result=True returns the cached result
    third = pt.compute_archetypes(
        adata, n_archetypes=3, n_restarts=1, n_jobs=1, return_result=True, archetypes_only=archetypes_only
    )
    assert third is not None

    # Cached fit + save_to_anndata=False also returns the result
    fourth = pt.compute_archetypes(
        adata, n_archetypes=3, n_restarts=1, n_jobs=1, save_to_anndata=False, archetypes_only=archetypes_only
    )
    assert fourth is not None


# 3. Scalar NumPy integers work in set_obsm, compute_selection_metrics, and compute_bootstrap_variance
@pytest.mark.parametrize("np_int_type", [np.int32, np.int64])
def test_numpy_scalar_integers_accepted(np_int_type: type[np.integer]) -> None:
    adata = _make_simplex_adata(n_dims=4)
    pt.set_obsm(adata, "X_pca", np_int_type(3))
    assert adata.uns["AA_config"]["n_dimensions"] == [0, 1, 2]
    assert all(type(d) is int for d in adata.uns["AA_config"]["n_dimensions"])

    metrics = pt.compute_selection_metrics(
        adata, n_archetypes_list=np_int_type(3), n_restarts=1, n_jobs=1, return_result=True
    )
    assert metrics is not None and metrics["k"].tolist() == [3]

    boot = pt.compute_bootstrap_variance(
        adata, n_bootstrap=2, n_archetypes_list=np_int_type(3), n_jobs=1, return_result=True
    )
    assert boot is not None and list(boot.keys()) == ["3"]

    with pytest.raises(TypeError, match="not bool"):
        pt.set_obsm(adata, "X_pca", True)
    with pytest.raises(TypeError, match="integers"):
        pt.set_obsm(adata, "X_pca", [0, True])
    with pytest.raises(TypeError, match="not bool"):
        pt.compute_selection_metrics(adata, n_archetypes_list=True)
    with pytest.raises(TypeError, match="integers"):
        pt.compute_selection_metrics(adata, n_archetypes_list=[3, True])

    dep_df = pt.compute_selection_metrics(
        adata, n_archetypes_list=[np_int_type(3), np_int_type(3)], n_restarts=1, n_jobs=1, return_result=True
    )
    assert dep_df is not None and dep_df["k"].tolist() == [3]
    with pytest.raises(ValueError, match="at least one"):
        pt.compute_selection_metrics(adata, n_archetypes_list=[], n_restarts=1, n_jobs=1)
    with pytest.warns(DeprecationWarning):
        dep_df = pt.compute_selection_metrics(
            adata, min_k=np_int_type(2), max_k=np_int_type(3), n_restarts=1, n_jobs=1, return_result=True
        )
    assert dep_df is not None and dep_df["k"].tolist() == [2, 3]
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="Both"):
        pt.compute_selection_metrics(adata, min_k=2, n_restarts=1, n_jobs=1)
    for bad_min, bad_max in ((1, 3), (4, 3)):
        with pytest.warns(DeprecationWarning), pytest.raises(ValueError):
            pt.compute_selection_metrics(adata, min_k=bad_min, max_k=bad_max, n_restarts=1, n_jobs=1)


# 4. compute_shuffled_pca works with duplicate gene names with and without mask_var
@pytest.mark.parametrize("is_sparse", [False, True])
def test_compute_shuffled_pca_allows_duplicate_var_names(is_sparse: bool) -> None:
    rng = np.random.default_rng(0)
    X_dense = rng.normal(size=(60, 8)).astype(np.float32)
    X_mat = sp.csr_matrix(X_dense) if is_sparse else X_dense
    var = pd.DataFrame(
        {"highly_variable": [True, True, False, True, True, False, True, True]},
        index=["G0", "G0", "G1", "G2", "G2", "G3", "G4", "G5"],
    )
    adata_dup = ad.AnnData(X=X_mat, layers={"counts": X_mat.copy()}, var=var)
    adata_uniq = ad.AnnData(
        X=X_mat.copy(),
        layers={"counts": X_mat.copy()},
        var=pd.DataFrame(
            {"highly_variable": var["highly_variable"].to_numpy()},
            index=[f"U{i}" for i in range(8)],
        ),
    )

    for layer_key in (None, "counts"):
        for mask_var in (None, "highly_variable"):
            df_dup = pt.compute_shuffled_pca(
                adata_dup,
                layer_key=layer_key,
                mask_var=mask_var,
                n_components=3,
                n_shuffle=3,
                seed=5,
                save_to_anndata=False,
                n_jobs=1,
            )
            df_uniq = pt.compute_shuffled_pca(
                adata_uniq,
                layer_key=layer_key,
                mask_var=mask_var,
                n_components=3,
                n_shuffle=3,
                seed=5,
                save_to_anndata=False,
                n_jobs=1,
            )
            assert df_dup is not None and df_uniq is not None
            pd.testing.assert_frame_equal(df_dup, df_uniq)


# 5. compute_t_ratio works when adata.obsm coordinates have integer dtype
@pytest.mark.parametrize(("n_dims", "n_arch"), [(4, 3), (2, 3)])
def test_compute_t_ratio_accepts_integer_coordinates(n_dims: int, n_arch: int) -> None:
    adata_float = _make_simplex_adata(n_cells=100, n_dims=n_dims, seed=9)
    X_int = np.round(np.asarray(adata_float.obsm["X_pca"]) * 100.0).astype(np.int64)
    expr_copy = np.asarray(adata_float.X).copy()

    adata_int = ad.AnnData(X=expr_copy.copy())
    adata_int.obsm["X_pca"] = X_int
    pt.set_obsm(adata_int, "X_pca", n_dims)
    pt.compute_archetypes(adata_int, n_archetypes=n_arch, n_restarts=1, n_jobs=1, seed=3)

    adata_f64 = ad.AnnData(X=expr_copy.copy())
    adata_f64.obsm["X_pca"] = X_int.astype(np.float64)
    pt.set_obsm(adata_f64, "X_pca", n_dims)
    pt.compute_archetypes(adata_f64, n_archetypes=n_arch, n_restarts=1, n_jobs=1, seed=3)

    t_int = pt.compute_t_ratio(adata_int, return_result=True)
    t_f64 = pt.compute_t_ratio(adata_f64, return_result=True)
    assert t_int is not None and np.isfinite(t_int) and t_int > 0.0
    assert t_int == pytest.approx(t_f64, rel=1e-12)

    proj_int = _project_on_affine_subspace(X_int, X_int[:n_arch])
    proj_f64 = _project_on_affine_subspace(X_int.astype(np.float64), X_int[:n_arch].astype(np.float64))
    np.testing.assert_allclose(proj_int, proj_f64, rtol=1e-12, atol=1e-12)


# 6. AA rejects coreset_size < n_archetypes and out-of-range coreset_fraction, while flooring small valid fractions
def test_coreset_size_and_small_coreset_fraction_validation() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 4)).astype(np.float32)

    with pytest.raises(ValueError, match=r"coreset_size \(2\) must be >= n_archetypes \(5\)"):
        AA(n_archetypes=5, coreset_algorithm="standard", coreset_size=2)
    with pytest.raises(ValueError, match="coreset_size must be an integer"):
        AA(n_archetypes=5, coreset_algorithm="standard", coreset_size=True)
    with pytest.raises(ValueError, match="Coreset algorithm"):
        AA(n_archetypes=5, coreset_algorithm="invalid")

    adata = _make_simplex_adata(n_cells=150, n_dims=3)
    with pytest.raises(ValueError, match=r"coreset_size \(2\) must be >= n_archetypes \(5\)"):
        pt.compute_archetypes(adata, n_archetypes=5, coreset_algorithm="standard", coreset_size=2, n_jobs=1)

    for bad_frac in (0.0, -0.1, 1.0, 1.5, np.nan):
        with pytest.raises(ValueError, match="coreset_fraction"):
            AA(n_archetypes=4, coreset_algorithm="standard", coreset_fraction=bad_frac)

    valid_cs = AA(n_archetypes=5, coreset_algorithm="standard", coreset_size=10)
    assert valid_cs.coreset_size == 10 and type(valid_cs.coreset_size) is int
    model_small_frac = AA(n_archetypes=5, coreset_algorithm="standard", coreset_fraction=0.01, max_iter=25, seed=0)
    model_small_frac.fit(X)
    assert model_small_frac.Z.shape == (5, 4)
    assert np.isfinite(model_small_frac.varexpl)
