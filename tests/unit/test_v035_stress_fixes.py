"""Regression tests for the 17 bugs uncovered during the v0.3.5 cross-platform stress-testing audit."""

from __future__ import annotations

import warnings
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import partipy as pt
import pytest
from partipy._cache import _describe_data_change, _hash_coordinates
from partipy.crosstalk import get_archetype_crosstalk, get_specific_genes_per_archetype
from partipy.io import ensure_archetype_config_keys
from partipy.plotting import _compute_contour_df_2D, _compute_contour_df_3D
from partipy.schema import ArchetypeConfig
from partipy.selection import _compute_covariance_efficiency, compute_IC, compute_IC_approx
from partipy.simulate import _find_extreme_vertices_lp
from partipy.utils import align_archetypes
from partipy.weights import compute_bisquare_weights, compute_huber_weights
from scipy import sparse as sp
from scipy.spatial import ConvexHull

pytestmark = pytest.mark.github_actions


def _make_adata(n_cells: int = 80, n_dims: int = 3, seed: int = 0) -> ad.AnnData:
    X, _, _ = pt.simulate_archetypes(n_samples=n_cells, n_archetypes=3, n_dimensions=n_dims, noise_std=0.05, seed=seed)
    adata = ad.AnnData(X=np.abs(X).astype(np.float32))
    adata.obsm["X_pca"] = X.astype(np.float32)
    pt.set_obsm(adata, "X_pca", n_dims)
    return adata


def test_get_aa_cell_weights_always_returns_independent_copy() -> None:
    adata = _make_adata(n_cells=40, n_dims=3)
    pt.compute_archetypes(adata, n_archetypes=3, n_restarts=1, n_jobs=1)
    pt.compute_archetype_weights(adata)
    w = pt.get_aa_cell_weights(adata)
    expected = w.copy()
    w[:] = -999.0
    np.testing.assert_array_equal(pt.get_aa_cell_weights(adata), expected)


def test_float64_large_offset_coordinates_preserved_across_pipeline() -> None:
    X_clean, _, Z_true = pt.simulate_archetypes(n_samples=150, n_archetypes=3, n_dimensions=3, noise_std=0.01, seed=42)
    offset = 1e8
    X_f64 = X_clean.astype(np.float64) + offset
    direct = pt.AA(3, seed=42).fit(X_f64)

    adata = ad.AnnData(X=np.ones((150, 4), dtype=np.float32))
    adata.obsm["spatial"] = X_f64
    pt.set_obsm(adata, "spatial", 3)
    pt.compute_archetypes(adata, n_archetypes=3, n_restarts=3, seed=42, n_jobs=1)
    res = pt.get_aa_result(adata, n_archetypes=3)

    ca_err = float(np.max(np.abs(Z_true - align_archetypes(Z_true, res["Z"] - offset))))
    direct_err = float(np.max(np.abs(Z_true - align_archetypes(Z_true, direct.Z - offset))))
    assert ca_err < 0.25
    assert direct_err < 0.25

    metrics = pt.compute_selection_metrics(
        adata, n_archetypes_list=[3], n_restarts=3, seed=42, n_jobs=1, return_result=True
    )
    assert metrics is not None and float(metrics["varexpl"].iloc[0]) > 0.95

    boot = pt.compute_bootstrap_variance(
        adata, n_bootstrap=3, n_archetypes_list=[3], seed=42, n_jobs=1, return_result=True
    )
    assert boot is not None
    df_b = boot["3"]
    cols = ["spatial_0", "spatial_1", "spatial_2"]
    ref_spread = float(np.std(df_b.loc[df_b["reference"], cols].to_numpy() - offset))
    rep_spread = float(np.std(df_b.loc[~df_b["reference"], cols].to_numpy() - offset))
    assert ref_spread > 0.3 and rep_spread > 0.3

    # Mutating variation around 1e8 triggers refit rather than colliding after float32 truncation
    X_other, _, _ = pt.simulate_archetypes(n_samples=150, n_archetypes=3, n_dimensions=3, noise_std=0.01, seed=99)
    adata.obsm["spatial"] = X_other.astype(np.float64) + offset
    with pytest.warns(UserWarning, match="Fitting them again"):
        pt.compute_archetypes(adata, n_archetypes=3, n_restarts=1, seed=42, n_jobs=1)


def test_bootstrap_contours_handle_rank_deficient_covariances_and_exclude_reference() -> None:
    adata = _make_adata(n_cells=70, n_dims=3, seed=1)
    pt.compute_bootstrap_variance(adata, n_bootstrap=1, n_archetypes_list=[3], seed=0, n_jobs=1)
    bdf = pt.get_aa_bootstrap(adata, n_archetypes=3)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c2 = _compute_contour_df_2D(bdf, "X_pca_0", "X_pca_1", confidence_level=0.95)
        c3 = _compute_contour_df_3D(bdf, "X_pca_0", "X_pca_1", "X_pca_2", confidence_level=0.95)
        fig = pt.plot_bootstrap_2D(adata, n_archetypes=3).draw()
        plt.close(fig)
        _ = pt.plot_archetypes_3D(adata, n_archetypes=3, show_contours=True)

    assert not c2[["X_pca_0", "X_pca_1"]].isna().any().any()
    assert not c3[["X_pca_0", "X_pca_1", "X_pca_2"]].isna().any().any()
    # With n_bootstrap=1, excluding the reference row yields zero covariance -> contour collapses cleanly to replicate mean
    rep_0 = bdf.loc[(~bdf["reference"]) & (bdf["archetype"] == 0), ["X_pca_0", "X_pca_1"]].to_numpy()[0]
    c2_0 = c2.loc[c2["archetype"] == 0, ["X_pca_0", "X_pca_1"]].to_numpy()
    np.testing.assert_allclose(c2_0, np.broadcast_to(rep_0, c2_0.shape), atol=1e-6)


def test_active_set_transform_is_strictly_slice_invariant_when_overcomplete() -> None:
    rng = np.random.default_rng(1234)
    for k, d in ((6, 3), (36, 4)):
        X_fit = rng.normal(size=(max(120, k * 3), d)).astype(np.float32)
        X_q = rng.normal(size=(4100, d)).astype(np.float32)
        m = pt.AA(k, optim="active_set", max_iter=30, seed=42).fit(X_fit)
        a_single = np.vstack([m.transform(X_q[i : i + 1]) for i in range(12)])
        a_batch12 = m.transform(X_q[:12])
        a_batch4097 = m.transform(X_q[:4097])
        np.testing.assert_array_equal(a_single, a_batch12)
        np.testing.assert_array_equal(a_single, a_batch4097[:12])
        np.testing.assert_array_equal(m.transform(X_q[4096:4097])[0], a_batch4097[4096])


def test_hash_coordinates_distinguishes_reshaped_buffers_and_cell_counts() -> None:
    buf = np.arange(240, dtype=np.float32)
    h_60_4 = _hash_coordinates(buf.reshape(60, 4))
    h_120_2 = _hash_coordinates(buf.reshape(120, 2))
    assert h_60_4 != h_120_2

    ad60 = ad.AnnData(X=np.ones((60, 2), dtype=np.float32))
    ad60.obsm["X_pca"] = buf.reshape(60, 4)
    pt.set_obsm(ad60, "X_pca", 4)
    pt.compute_archetypes(ad60, n_archetypes=3, n_restarts=1, n_jobs=1)
    cfg = next(iter(ad60.uns["AA_results"].keys()))
    fit = ad60.uns["AA_results"][cfg]

    ad120 = ad.AnnData(X=np.ones((120, 2), dtype=np.float32))
    ad120.obsm["X_pca"] = buf.reshape(120, 2)
    change = _describe_data_change(ad120, cfg, fit, fit["data_hash"])
    assert change is not None and "60 cells" in change and "120" in change


def test_delete_aa_result_removes_dependent_caches() -> None:
    adata = _make_adata(n_cells=60, n_dims=3)
    pt.compute_archetypes(adata, n_archetypes=3, n_restarts=1, n_jobs=1)
    pt.compute_archetype_weights(adata)
    pt.compute_t_ratio(adata)
    pt.t_ratio_significance(adata, n_iter=2, n_jobs=1, save_permutation_results=True)

    pt.delete_aa_result(adata, n_archetypes=3)
    assert "AA_cell_weights" not in adata.uns
    assert "AA_t_ratio" not in adata.uns
    assert "AA_permutation" not in adata.uns
    with pytest.raises(ValueError, match="compute_archetype_weights"):
        pt.get_aa_cell_weights(adata)


def test_bootstrap_and_selection_metrics_return_and_cache_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    adata = _make_adata(n_cells=60, n_dims=3)

    sel_unsaved = pt.compute_selection_metrics(
        adata, n_archetypes_list=[3], n_restarts=1, n_jobs=1, save_to_anndata=False
    )
    assert sel_unsaved is not None and len(sel_unsaved) == 1
    assert "AA_selection_metrics" not in adata.uns

    boot_unsaved = pt.compute_bootstrap_variance(
        adata, n_bootstrap=2, n_archetypes_list=[3], n_jobs=1, save_to_anndata=False
    )
    assert boot_unsaved is not None and "3" in boot_unsaved
    assert "AA_bootstrap" not in adata.uns

    # Higher cached n_bootstrap is preserved and reused without recomputation when smaller n_bootstrap or save_to_anndata=False is requested
    pt.compute_bootstrap_variance(adata, n_bootstrap=5, n_archetypes_list=[3], n_jobs=1)
    assert int(pt.get_aa_bootstrap(adata, n_archetypes=3)["iter"].max()) == 5

    def forbid_fit(self: pt.AA, X: np.ndarray) -> pt.AA:
        raise AssertionError("Unexpected AA.fit when sufficient cached bootstrap iterations already exist.")

    monkeypatch.setattr(pt.AA, "fit", forbid_fit)
    reused_unsaved = pt.compute_bootstrap_variance(
        adata, n_bootstrap=3, n_archetypes_list=[3], n_jobs=1, save_to_anndata=False
    )
    assert reused_unsaved is not None and int(reused_unsaved["3"]["iter"].max()) == 5
    pt.compute_bootstrap_variance(adata, n_bootstrap=2, n_archetypes_list=[3], n_jobs=1)
    assert int(pt.get_aa_bootstrap(adata, n_archetypes=3)["iter"].max()) == 5


def test_compute_ic_is_stable_on_collinear_features() -> None:
    rng = np.random.default_rng(11)
    X2 = rng.standard_normal((120, 2))
    m2 = pt.AA(3, seed=0).fit(X2)
    X2_tilde = m2.A @ m2.Z
    for _ in range(30):
        a, b = rng.standard_normal(2)
        X3 = np.hstack([X2, a * X2[:, [0]] + b * X2[:, [1]]])
        X3_tilde = np.hstack([X2_tilde, a * X2_tilde[:, [0]] + b * X2_tilde[:, [1]]]) + (
            rng.standard_normal((120, 3)) * 1e-7
        )
        eff = _compute_covariance_efficiency(X3, X3_tilde)
        assert 0.5 < eff <= 2.1
        assert np.isfinite(compute_IC(X3, X3_tilde, 3))
        assert np.isfinite(compute_IC_approx(X3, X3_tilde, 3))


def test_robust_weights_and_unscaled_aa_do_not_overflow_large_float32() -> None:
    rng = np.random.default_rng(0)
    R = rng.standard_normal((40, 3))
    R[0] *= 15.0
    R_f32 = (R * 1e20).astype(np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wb32, lb32 = compute_bisquare_weights(R_f32, return_loss=True)
        wh32, lh32 = compute_huber_weights(R_f32, return_loss=True)
        wb64, _ = compute_bisquare_weights(R * 1e20, return_loss=True)
        wh64, _ = compute_huber_weights(R * 1e20, return_loss=True)

    assert wb32.dtype == np.float32 and wh32.dtype == np.float32
    assert np.isfinite(lb32) and np.isfinite(lh32)
    np.testing.assert_allclose(wb32, wb64, atol=1e-4)
    np.testing.assert_allclose(wh32, wh64, atol=1e-4)

    X_clean, _, _ = pt.simulate_archetypes(n_samples=80, n_archetypes=3, n_dimensions=3, noise_std=0.05, seed=2)
    X_big_f32 = (X_clean * 1e20).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m_big = pt.AA(3, weight="bisquare", scaling=False, max_iter=25, seed=0).fit(X_big_f32)
        m_big_unw = pt.AA(3, scaling=False, max_iter=25, seed=0).fit(X_big_f32)
    assert np.isfinite(m_big.Z).all() and np.isfinite(m_big.RSS) and np.isfinite(m_big.RSS_trace).all()
    assert np.isfinite(m_big_unw.Z).all() and np.isfinite(m_big_unw.RSS) and np.isfinite(m_big_unw.RSS_trace).all()


def test_duplicate_dimensions_rejected_and_sparse_obsm_supported() -> None:
    X, _, _ = pt.simulate_archetypes(n_samples=60, n_archetypes=3, n_dimensions=3, noise_std=0.05, seed=0)
    adata = ad.AnnData(X=np.abs(X).astype(np.float32))
    adata.obsm["X_sp"] = sp.csr_matrix(X.astype(np.float32))

    with pytest.raises(ValueError, match="duplicate"):
        pt.set_obsm(adata, "X_sp", [0, 1, 0])
    with pytest.raises(ValueError, match="duplicate"):
        ArchetypeConfig(n_archetypes=3, n_dimensions=(0, 1, 0))

    pt.set_obsm(adata, "X_sp", 3)
    pt.compute_selection_metrics(adata, n_archetypes_list=[3], n_restarts=1, n_jobs=1)
    pt.compute_bootstrap_variance(adata, n_bootstrap=2, n_archetypes_list=[3], n_jobs=1)
    tr = pt.compute_t_ratio(adata, return_result=True)
    assert tr is not None and np.isfinite(tr)
    fig2d = pt.plot_archetypes_2D(adata, show_contours=True).draw()
    plt.close(fig2d)
    _ = pt.plot_archetypes_3D(adata, show_contours=True)


def test_simulate_archetypes_1d_and_high_dim_lp_exactness() -> None:
    X1, A1, Z1 = pt.simulate_archetypes(n_samples=40, n_archetypes=2, n_dimensions=1, noise_std=0.01, seed=0)
    assert X1.shape == (40, 1) and A1.shape == (40, 2) and Z1.shape == (2, 1)
    assert float(Z1[0, 0]) < float(Z1[1, 0])

    with pytest.raises(ValueError, match="n_dimensions == 1"):
        pt.simulate_archetypes(n_samples=40, n_archetypes=3, n_dimensions=1, noise_std=0.0, seed=0)

    rng = np.random.default_rng(7)
    for d in (2, 5, 7):
        cands = rng.standard_normal((30, d))
        hull_verts = candidates_sorted = cands[np.sort(ConvexHull(cands).vertices)]
        lp_verts = _find_extreme_vertices_lp(cands)
        np.testing.assert_allclose(lp_verts, candidates_sorted)
        assert len(hull_verts) == len(lp_verts)


def test_plotting_enrichment_pca_crosstalk_and_io_edge_fixes(tmp_path: Path) -> None:
    adata = _make_adata(n_cells=60, n_dims=3, seed=3)
    pt.compute_selection_metrics(adata, n_archetypes_list=[4, 2, 3], n_restarts=1, n_jobs=1)
    summ = pt.summarize_aa_metrics(adata)
    assert summ["k"].tolist() == [2, 3, 4]

    p_ve = pt.plot_var_explained(adata, ymin=0.0, ymax=1.0)
    fig_ve = p_ve.draw()
    assert fig_ve.axes[0].get_ylim()[0] <= 0.05
    plt.close(fig_ve)
    with pytest.raises(ValueError, match="ymax"):
        pt.plot_var_explained(adata, ymin=0.5, ymax=0.0)

    # Non-monotonic varexpl chord connects (k_min, varexpl(k_min)) to (k_max, varexpl(k_max))
    for cfg, df in adata.uns["AA_selection_metrics"].items():
        df["varexpl"] = {2: 0.50, 3: 0.85, 4: 0.80}[cfg.n_archetypes]
    with pytest.warns(UserWarning):
        p_chord = pt.plot_var_explained(adata)
    diag_df = getattr(p_chord.layers[2], "data", getattr(p_chord.layers[2], "_data", None))
    assert diag_df is not None
    assert float(diag_df.loc[diag_df["k"] == 4, "varexpl"].iloc[0]) == pytest.approx(0.80)

    # Single-k plots emit no PlotnineWarning
    ad_1k = _make_adata(n_cells=50, n_dims=3, seed=5)
    pt.compute_selection_metrics(ad_1k, n_archetypes_list=[3], n_restarts=1, n_jobs=1)
    pt.compute_bootstrap_variance(ad_1k, n_bootstrap=2, n_archetypes_list=[3], n_jobs=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plt.close(pt.plot_var_explained(ad_1k).draw())
        plt.close(pt.plot_IC(ad_1k).draw())
        plt.close(pt.plot_bootstrap_variance(ad_1k).draw())

    # Custom 'act_*' archetype names preserved in barplot_enrichment_comparison
    est_act = pd.DataFrame(
        [[2.5, -1.0, 0.2], [-1.0, 2.2, 0.1], [0.0, 0.1, 2.8]],
        index=["act_fibro", "quiescent_fibro", "myo_fibro"],
        columns=["ECM", "Inflammation", "Contractility"],
    )
    pval_act = pd.DataFrame(
        [[0.001, 0.5, 0.4], [0.6, 0.002, 0.5], [0.5, 0.4, 0.001]],
        index=["act_fibro", "quiescent_fibro", "myo_fibro"],
        columns=["ECM", "Inflammation", "Contractility"],
    )
    spec_act = pt.extract_specific_processes(est_act, pval_act, n=3, p_threshold=0.05)
    p_comp = pt.barplot_enrichment_comparison(spec_act["act_fibro"])
    assert set(p_comp.data["Archetype"].unique()) == {"act_fibro", "quiescent_fibro", "myo_fibro"}

    # NaN gene enrichment, continuous meta enrichment, and nullable boolean shuffled PCA
    expr = np.zeros((60, 2), dtype=np.float32)
    expr[:, 0] = np.linspace(10.0, 0.0, 60)
    expr[0, 0] = np.nan
    expr[:, 1] = np.nan
    ad_nan = ad.AnnData(X=expr)
    ad_nan.obsm["X_pca"] = np.asarray(adata.obsm["X_pca"]).copy()
    ad_nan.var["hvg"] = pd.Series([True, False], index=ad_nan.var_names, dtype="boolean")
    score_vals = np.linspace(0.0, 1.0, 60)
    score_vals[0] = np.nan
    ad_nan.obs["score"] = score_vals
    pt.set_obsm(ad_nan, "X_pca", 3)
    pt.compute_archetypes(ad_nan, n_archetypes=3, n_restarts=1, n_jobs=1)
    pt.compute_archetype_weights(ad_nan)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ge = pt.compute_quantile_based_gene_enrichment(ad_nan, test="ttest")
    g0_rows = ge[ge["gene"] == ad_nan.var_names[0]]
    assert not g0_rows["mean_diff"].isna().any()
    me = pt.compute_meta_enrichment(ad_nan, meta_col="score", datatype="continuous")
    assert not me.isna().any().any()

    ad_pca = ad.AnnData(X=np.random.default_rng(0).normal(size=(30, 6)).astype(np.float32))
    ad_pca.var["hvg"] = pd.Series([True, True, False, True, False, True], index=ad_pca.var_names, dtype="boolean")
    pca_df = pt.compute_shuffled_pca(ad_pca, mask_var="hvg", n_components=2, n_shuffle=2, save_to_anndata=False)
    assert pca_df is not None and len(pca_df) == 2
    with pytest.raises(ValueError, match="at least 2 samples"):
        pt.compute_shuffled_pca(ad.AnnData(X=np.ones((1, 4), dtype=np.float32)), n_components=1, n_shuffle=2)

    # Validation, plot_2D DataFrame/mismatch, crosstalk duplicate genes, io view & non-dict JSON
    for bad_tol in (-0.1, 0.0, 1.0, 2.0, np.nan, True):
        with pytest.raises(ValueError, match="rel_tol"):
            pt.AA(3, rel_tol=bad_tol)  # type: ignore[arg-type]
    for bad_delta in (-1e-9, 1.0, np.nan, True):
        with pytest.raises(ValueError, match="delta"):
            pt.AA(3, delta=bad_delta)  # type: ignore[arg-type]
    for bad_alpha in (0.0, -0.5, 1.5, np.nan, True):
        with pytest.raises(ValueError, match="alpha"):
            pt.compute_quantile_based_gene_enrichment(ad_1k, alpha=bad_alpha)  # type: ignore[arg-type]

    plt.close(pt.plot_2D(pd.DataFrame(np.zeros((10, 2))), pd.DataFrame([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])).draw())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 3 columns"):
        pt.plot_2D(np.zeros((10, 3)), np.zeros((3, 2)), show_two_panels=True)

    expr_dup = pd.DataFrame([[2.0, 3.0, -1.0], [-1.0, -1.0, 2.0], [0.0, 0.0, 0.0]], columns=["LIG1", "LIG1", "REC1"])
    spec_dup = get_specific_genes_per_archetype(expr_dup, min_score=0.05)
    ct_dup = get_archetype_crosstalk(spec_dup, pd.DataFrame({"ligand": ["LIG1"], "receptor": ["REC1"]}))
    assert len(ct_dup[0][1]) == 1
    with pytest.raises(ValueError, match="at least 2 archetypes"):
        get_specific_genes_per_archetype(pd.DataFrame([[1.0, 2.0]], columns=["G1", "G2"]))

    bad_io = ad.AnnData(X=np.ones((4, 2), dtype=np.float32))
    bad_io.uns["AA_results"] = {"ArchetypeConfig::123": {}}
    with pytest.raises(ValueError, match="Unable to decode"):
        ensure_archetype_config_keys(bad_io)

    view = ad_1k[:25]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pt.write_h5ad(view, str(tmp_path / "view.h5ad"))
    assert view.is_view
