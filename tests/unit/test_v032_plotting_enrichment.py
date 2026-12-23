from typing import Any

import anndata
import decoupler as dc
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotnine as pn
import pytest
from partipy.enrichment import (
    compute_archetype_expression,
    compute_archetype_weights,
    compute_meta_enrichment,
    extract_enriched_processes,
    extract_specific_processes,
)
from partipy.plotting import (
    barplot_enrichment_comparison,
    barplot_functional_enrichment,
    barplot_meta_enrichment,
    heatmap_meta_enrichment,
    plot_top_genes,
    radarplot_meta_enrichment,
)
from partipy.schema import ArchetypeConfig
from scipy import sparse as sp
from scipy.spatial.distance import cdist


def _make_aa_adata(X_obsm: np.ndarray | pd.DataFrame, Z: np.ndarray, X_expr: Any = None) -> anndata.AnnData:
    n_obs = X_obsm.shape[0]
    n_dims = X_obsm.shape[1]
    expr = np.zeros((n_obs, 4), dtype=np.float32) if X_expr is None else X_expr
    adata = anndata.AnnData(X=expr)
    adata.obsm["X_pca"] = X_obsm
    dims = tuple(range(n_dims))
    adata.uns["AA_config"] = {"obsm_key": "X_pca", "n_dimensions": list(dims)}
    cfg = ArchetypeConfig(
        obsm_key="X_pca",
        n_dimensions=dims,
        n_archetypes=Z.shape[0],
        optim_kwargs={},
    )
    adata.uns["AA_results"] = {cfg: {"Z": Z}}
    return adata


@pytest.mark.github_actions
def test_compute_archetype_weights_length_scale_validation() -> None:
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    Z = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    adata = _make_aa_adata(X, Z)

    with pytest.raises(ValueError, match="must be provided"):
        compute_archetype_weights(adata, mode="manual", length_scale=None, save_to_anndata=False)

    for bad_ls in (0, 0.0, -0.0, -1e-9, -3.5, np.nan, np.inf, -np.inf, True, False):
        with pytest.raises(ValueError, match="finite positive"):
            compute_archetype_weights(
                adata,
                mode="manual",
                length_scale=bad_ls,  # type: ignore[arg-type]
                save_to_anndata=False,
            )

    with pytest.raises(ValueError, match="Mode must be either"):
        compute_archetype_weights(adata, mode="unknown", save_to_anndata=False)

    adata_nan = _make_aa_adata(np.array([[0.0, np.nan], [1.0, 0.0]]), Z)
    with pytest.raises(ValueError, match="finite"):
        compute_archetype_weights(adata_nan, save_to_anndata=False)


@pytest.mark.github_actions
def test_compute_archetype_weights_automatic_zero_spread_degenerate() -> None:
    # Case 1: All cells and archetypes collapsed onto one point -> median distance 0
    X_const = np.full((25, 3), 4.2, dtype=np.float64)
    Z_const = np.full((4, 3), 4.2, dtype=np.float64)
    adata_const = _make_aa_adata(X_const, Z_const)
    w_const = compute_archetype_weights(adata_const, mode="automatic", save_to_anndata=False)
    assert w_const is not None
    assert w_const.dtype == np.float32
    assert w_const.shape == (25, 4)
    assert np.all(np.isfinite(w_const))
    np.testing.assert_allclose(w_const, np.full((25, 4), 1.0 / 25.0, dtype=np.float32), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(w_const.sum(axis=0), np.ones(4, dtype=np.float32), atol=1e-6)

    # Case 2: Majority of archetypes coincide with centroid so median(cdist(centroid, Z)) == 0
    X_sym = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]], dtype=np.float64)
    Z_partial = np.array([[0.0, 0.0], [0.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    adata_partial = _make_aa_adata(X_sym, Z_partial)
    w_partial = compute_archetype_weights(adata_partial, mode="automatic", save_to_anndata=False)
    assert w_partial is not None
    assert np.all(np.isfinite(w_partial))
    np.testing.assert_allclose(w_partial, np.full((4, 3), 0.25, dtype=np.float32), atol=1e-6)


@pytest.mark.github_actions
def test_compute_archetype_weights_log_sum_exp_distant_cells_and_extreme_scales() -> None:
    rng = np.random.default_rng(42)
    Z = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 3.5]], dtype=np.float64)
    X_bulk = rng.normal(loc=2.0, scale=1.0, size=(60, 2))

    # Asymmetric reference parity check when no underflow occurs
    adata_bulk = _make_aa_adata(X_bulk, Z)
    w_got = compute_archetype_weights(adata_bulk, mode="manual", length_scale=1.5, save_to_anndata=False)
    d_ref = cdist(X_bulk, Z)
    w_ref = np.exp(-(d_ref**2) / (2.0 * 1.5**2))
    w_ref /= w_ref.sum(axis=1, keepdims=True)
    w_ref /= w_ref.sum(axis=0, keepdims=True)
    assert w_got is not None
    np.testing.assert_allclose(w_got, w_ref.astype(np.float32), rtol=1e-6, atol=1e-7)

    # Distant outlier cells (> 38.6 * length_scale: 60x, 500x, 1e6x) must never underflow row sums to 0/0 = NaN
    for dist_mult in (60.0, 500.0, 1e6):
        outlier = np.array([[4.0 + dist_mult, 0.0]], dtype=np.float64)  # unambiguously closest to Z[1] = [4, 0]
        X_with_outlier = np.vstack([X_bulk, outlier])
        adata_out = _make_aa_adata(X_with_outlier, Z)
        w_out = compute_archetype_weights(adata_out, mode="manual", length_scale=1.0, save_to_anndata=False)
        assert w_out is not None
        assert w_out.dtype == np.float32
        assert np.all(np.isfinite(w_out))
        assert np.all((w_out >= 0.0) & (w_out <= 1.0))
        np.testing.assert_allclose(w_out.sum(axis=0), np.ones(3, dtype=np.float32), atol=1e-5)
        # Outlier cell contributes solely to archetype 1 (closest archetype) and 0 to archetypes 0 and 2
        assert float(w_out[-1, 0]) == 0.0
        assert float(w_out[-1, 2]) == 0.0
        assert float(w_out[-1, 1]) > 0.0

    # Isolated archetype & K > N across tiny (1e-3, 1e-30, 1e-250) and huge (1e250) manual length scales
    X_small = np.array([[0.0], [0.9], [10.0]], dtype=np.float64)
    Z_isolated = np.array([[0.0], [2.0], [10.0], [12.0]], dtype=np.float64)
    adata_iso = _make_aa_adata(
        pd.DataFrame(X_small, columns=["pc0"], index=[str(i) for i in range(len(X_small))]),
        Z_isolated,
    )
    for ls_tiny in (1e-3, 1e-30, 1e-250):
        w_tiny = compute_archetype_weights(adata_iso, mode="manual", length_scale=ls_tiny, save_to_anndata=False)
        assert w_tiny is not None
        assert np.all(np.isfinite(w_tiny))
        np.testing.assert_allclose(w_tiny.sum(axis=0), np.ones(4, dtype=np.float32), atol=1e-6)
        # Isolated archetype Z[1]=2.0 is closest in normalized log-affinity to cell 1 (x=0.9), and Z[3]=12.0 to cell 2 (x=10.0)
        assert int(np.argmax(w_tiny[:, 1])) == 1
        assert int(np.argmax(w_tiny[:, 3])) == 2

    w_huge = compute_archetype_weights(adata_iso, mode="manual", length_scale=1e250, save_to_anndata=False)
    assert w_huge is not None
    np.testing.assert_allclose(w_huge, np.full((3, 4), 1.0 / 3.0, dtype=np.float32), atol=1e-6)


@pytest.mark.github_actions
def test_compute_archetype_expression_sparse_formats_and_views() -> None:
    rng = np.random.default_rng(7)
    n_cells, n_genes, n_arch = 24, 11, 3
    X_pca = rng.normal(size=(n_cells, 2))
    Z = np.array([[-1.0, -1.0], [1.0, -1.0], [0.0, 1.2]], dtype=np.float64)
    expr_dense = rng.choice([0.0, 0.0, 1.5, 3.0, -0.5], size=(n_cells, n_genes)).astype(np.float32)

    base_adata = _make_aa_adata(X_pca, Z, X_expr=expr_dense.copy())
    base_adata.var_names = [f"Gene_{i}" for i in range(n_genes)]
    compute_archetype_weights(base_adata)

    ref_full = compute_archetype_expression(base_adata)
    assert ref_full.shape == (n_arch, n_genes)
    ref_view = compute_archetype_expression(base_adata[:, [8, 2, 0, 5]])
    assert isinstance(ref_full.to_numpy(), np.ndarray) and not isinstance(ref_full.to_numpy(), np.matrix)
    pd.testing.assert_frame_equal(ref_view, ref_full.loc[:, ["Gene_8", "Gene_2", "Gene_0", "Gene_5"]])

    sparse_builders = [
        sp.csr_matrix,
        sp.csc_matrix,
        sp.csr_array,
        sp.csc_array,
    ]
    int_counts = rng.integers(0, 10, size=(n_cells, n_genes), dtype=np.int32)
    ref_int_ad = base_adata.copy()
    ref_int_ad.layers["counts"] = int_counts
    ref_counts = compute_archetype_expression(ref_int_ad, layer="counts")

    for builder in sparse_builders:
        ad_sp = base_adata.copy()
        ad_sp.X = builder(expr_dense)
        ad_sp.layers["alt"] = builder(expr_dense * 2.0)
        ad_sp.layers["counts"] = builder(int_counts)

        got_full = compute_archetype_expression(ad_sp)
        got_layer = compute_archetype_expression(ad_sp, layer="alt")
        got_counts = compute_archetype_expression(ad_sp, layer="counts")
        pd.testing.assert_frame_equal(got_full, ref_full, rtol=1e-5, atol=1e-6)
        pd.testing.assert_frame_equal(got_layer, ref_full * 2.0, rtol=1e-5, atol=1e-6)
        pd.testing.assert_frame_equal(got_counts, ref_counts, rtol=1e-5, atol=1e-6)

        ad_view = ad_sp[:, [8, 2, 0, 5]]
        got_view = compute_archetype_expression(ad_view)
        got_view_layer = compute_archetype_expression(ad_view, layer="alt")
        pd.testing.assert_frame_equal(got_view, ref_view, rtol=1e-5, atol=1e-6)
        pd.testing.assert_frame_equal(got_view_layer, ref_view * 2.0, rtol=1e-5, atol=1e-6)

    # Subsetting cells without recomputing weights raises a clear ValueError
    with pytest.raises(ValueError, match="cells"):
        compute_archetype_expression(base_adata[:10, :])


@pytest.mark.github_actions
def test_process_enrichment_non_default_indices_decoupler_k1_and_empty() -> None:
    # 1. End-to-end decoupler.mt.ulm with custom string labels ("Hep_1", "Hep_2", "Hep_3") and 1-based ints ([1, 2, 3])
    net = pd.DataFrame(
        {
            "source": ["PathA"] * 4 + ["PathB"] * 4 + ["PathC"] * 4,
            "target": [f"g{i}" for i in range(4)] + [f"g{i}" for i in range(4, 8)] + [f"g{i}" for i in range(8, 12)],
            "weight": [1.0] * 12,
        }
    )
    expr_vals = np.array(
        [
            [4.0, 3.8, 4.2, 3.9, 0.1, 0.0, -0.1, 0.2, -0.2, 0.1, 0.0, -0.1],
            [-0.1, 0.2, 0.0, 0.1, 3.7, 4.1, 3.9, 4.0, 0.0, -0.2, 0.1, 0.0],
            [0.0, -0.1, 0.1, 0.0, -0.2, 0.1, 0.0, -0.1, 4.5, 4.2, 4.0, 4.3],
        ],
        dtype=np.float64,
    )

    custom_indices: list[pd.Index[Any]] = [
        pd.Index(["Hep_1", "Hep_2", "Hep_3"]),
        pd.CategoricalIndex(["Hep_1", "Hep_2", "Hep_3"], categories=["Hep_1", "Hep_2", "Hep_3", "Unused"]),
        pd.Index([1, 2, 3]),
    ]
    for idx in custom_indices:
        arch_expr = pd.DataFrame(expr_vals, index=idx, columns=[f"g{i}" for i in range(12)])
        if isinstance(idx[0], str):
            est, pval = dc.mt.ulm(arch_expr, net, tmin=1)
        else:
            # Direct integer-indexed est/pval (as decoupler converts obs_names to strings, test direct [1, 2, 3] too)
            est_s, pval_s = dc.mt.ulm(arch_expr, net, tmin=1)
            est = est_s.copy()
            pval = pval_s.copy()
            est.index = idx
            pval.index = idx

        enriched = extract_enriched_processes(est, pval, n=3, p_threshold=0.5)
        specific = extract_specific_processes(est, pval, n=3, p_threshold=0.5)

        expected_keys = idx.tolist()
        assert list(enriched.keys()) == expected_keys
        assert list(specific.keys()) == expected_keys

        # Verify results[key] maps to that exact archetype (e.g. key=1 is first row PathA, NOT second row!)
        first_key = expected_keys[0]
        assert enriched[first_key].iloc[0]["Process"] == "PathA"
        assert specific[first_key].iloc[0]["Process"] == "PathA"

        func_plots = barplot_functional_enrichment(enriched, show=False)
        assert len(func_plots) == 3
        for p in func_plots:
            fig = p.draw()
            plt.close(fig)

        comp_plot = barplot_enrichment_comparison(specific[first_key])
        assert isinstance(comp_plot.data, pd.DataFrame)
        assert list(comp_plot.data["Archetype"].cat.categories) == [str(k) for k in expected_keys]
        fig_c = comp_plot.draw()
        plt.close(fig_c)

    # 2. Positional integer-key fallback in barplot_functional_enrichment when dict keys are 0..K-1 on custom columns
    est_named = pd.DataFrame(
        [[2.5, 0.2], [0.1, 3.1]],
        index=pd.Index(["ZoneA", "ZoneB"]),
        columns=["Proc1", "Proc2"],
    )
    pval_named = pd.DataFrame([[0.01, 0.02], [0.03, 0.01]], index=est_named.index, columns=est_named.columns)
    enr_named = extract_enriched_processes(est_named, pval_named, n=2)
    pos_keyed = {0: enr_named["ZoneA"], 1: enr_named["ZoneB"]}
    plots_pos = barplot_functional_enrichment(pos_keyed, show=False)
    for p in plots_pos:
        fig = p.draw()
        plt.close(fig)

    raw_no_act = pd.DataFrame({"Process": ["Proc1", "Proc2"], "ZoneA": [2.5, 0.2], "ZoneB": [0.1, 3.1]})
    plots_raw = barplot_functional_enrichment({0: raw_no_act, 1: raw_no_act}, show=False)
    for p in plots_raw:
        fig = p.draw()
        plt.close(fig)

    with pytest.raises(KeyError, match="Could not locate enrichment score column"):
        barplot_functional_enrichment({5: enr_named["ZoneA"]}, show=False)

    # 3. Single archetype (K == 1) and zero significant processes (len(significant_processes) == 0)
    est_k1 = pd.DataFrame([[3.2, -1.5, 0.8]], index=pd.Index(["SoloArch"]), columns=["P1", "P2", "P3"])
    pval_k1 = pd.DataFrame([[0.001, 0.01, 0.02]], index=est_k1.index, columns=est_k1.columns)
    enr_k1 = extract_enriched_processes(est_k1, pval_k1, order="desc", n=2)
    spec_k1 = extract_specific_processes(est_k1, pval_k1, n=2)
    assert list(enr_k1["SoloArch"]["Process"]) == ["P1", "P3"]
    assert list(spec_k1["SoloArch"]["Process"]) == ["P1", "P3"]
    fig_k1_a = barplot_functional_enrichment(enr_k1, show=False)[0].draw()
    plt.close(fig_k1_a)
    fig_k1_b = barplot_enrichment_comparison(spec_k1["SoloArch"]).draw()
    plt.close(fig_k1_b)

    pval_none = pd.DataFrame([[0.8, 0.9], [0.7, 0.6]], index=pd.Index(["A", "B"]), columns=["P1", "P2"])
    est_two = pd.DataFrame([[1.2, -0.4], [0.5, 2.1]], index=pval_none.index, columns=pval_none.columns)
    enr_empty = extract_enriched_processes(est_two, pval_none, p_threshold=0.05)
    spec_empty = extract_specific_processes(est_two, pval_none, p_threshold=0.05)
    for tbl in (enr_empty["A"], spec_empty["A"]):
        assert tbl.shape == (0, 8)
        assert list(tbl.columns) == ["Process", "A", "B", "specificity", "act_A", "pval_A", "act_B", "pval_B"]
        assert tbl["A"].dtype == np.float64 and tbl["specificity"].dtype == np.float64
    for p in barplot_functional_enrichment(enr_empty, show=False):
        fig_e = p.draw()
        plt.close(fig_e)
    fig_ec = barplot_enrichment_comparison(spec_empty["A"]).draw()
    plt.close(fig_ec)

    # Validation checks
    with pytest.raises(ValueError, match="n"):
        extract_enriched_processes(est_two, pval_none, n=0)
    with pytest.raises(ValueError, match="matching"):
        extract_specific_processes(est_two, pval_none.rename(index={"B": "C"}))


@pytest.mark.github_actions
def test_plot_top_genes_docstring_validation_and_custom_indices() -> None:
    assert plot_top_genes.__doc__ is not None
    assert "TODO" not in plot_top_genes.__doc__
    assert "Parameters" in plot_top_genes.__doc__
    assert "Returns" in plot_top_genes.__doc__

    # Test non-0..K-1 archetype indices (1..K, non-alphabetical strings, CategoricalIndex) & gene name collisions
    indices_to_test: list[tuple[pd.Index[Any], Any]] = [
        (pd.RangeIndex(3), 1),
        (pd.Index([1, 2, 3], name="arch_id"), 2),
        (pd.Index(["Zone2", "Zone10", "Zone1"], name="archetype"), "Zone10"),
        (pd.CategoricalIndex(["A0", "A1", "A2"], categories=["A0", "A1", "A2", "Unused"]), "A2"),
    ]
    expr_mtx = np.array(
        [
            [0.5, 2.0, -0.3, 4.1, 1.2],
            [3.5, 0.1, 5.2, -0.4, 2.8],
            [1.1, 4.8, 0.2, 2.3, -1.0],
        ],
        dtype=np.float64,
    )
    cols = ["G_alpha", "archetype", "feature", "expression", "G_omega"]

    for idx, target_arch in indices_to_test:
        df = pd.DataFrame(expr_mtx, index=idx, columns=cols)
        p = plot_top_genes(df, arch_idx=target_arch, top_n=3)
        assert isinstance(p, pn.ggplot)
        assert isinstance(p.data, pd.DataFrame)
        assert not p.data["archetype"].isna().any()
        assert list(p.data["archetype"].cat.categories) == idx.tolist()
        assert len(p.data["feature"].cat.categories) == 3
        fig = p.draw()
        plt.close(fig)

    # top_n exceeding number of genes returns all genes cleanly
    df_named = pd.DataFrame(expr_mtx, index=pd.Index(["A0", "A1", "A2"]), columns=cols)
    p_all = plot_top_genes(df_named, arch_idx="A0", top_n=50)
    assert isinstance(p_all.data, pd.DataFrame)
    assert len(p_all.data["feature"].cat.categories) == 5
    fig_all = p_all.draw()
    plt.close(fig_all)

    # Validation errors
    with pytest.raises(ValueError, match="arch_idx"):
        plot_top_genes(df_named, arch_idx="MissingArch")
    with pytest.raises(ValueError, match="arch_idx"):
        plot_top_genes(pd.DataFrame(expr_mtx, index=[1, 2, 3], columns=cols), arch_idx=0)
    with pytest.raises(ValueError, match="arch_idx"):
        plot_top_genes(pd.DataFrame(expr_mtx, index=[0, 1, 2], columns=cols), arch_idx=True)
    for bad_top_n in (0, -2, False, True):
        with pytest.raises(ValueError, match="top_n"):
            plot_top_genes(df_named, arch_idx="A0", top_n=bad_top_n)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one"):
        plot_top_genes(df_named.iloc[:0], arch_idx="A0")


@pytest.mark.github_actions
def test_meta_enrichment_plots_custom_indices_and_edge_cases() -> None:
    # 1. Custom non-alphabetical string index with named index & named columns
    meta_str = pd.DataFrame(
        [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.1, 0.7]],
        index=pd.Index(["Periportal", "Midzonal", "Pericentral"], name="zone_arch"),
        columns=pd.Index(["TypeA", "TypeB", "TypeC"], name="cell_type"),
    )
    p_bar_str = barplot_meta_enrichment(meta_str, meta="Cell Type")
    assert isinstance(p_bar_str.data, pd.DataFrame)
    assert list(p_bar_str.data["archetype"].cat.categories) == ["Periportal", "Midzonal", "Pericentral"]
    fig1 = p_bar_str.draw()
    plt.close(fig1)

    p_heat_str = heatmap_meta_enrichment(meta_str, meta="Cell Type")
    assert isinstance(p_heat_str.data, pd.DataFrame)
    assert list(p_heat_str.data["archetype"].cat.categories) == ["Periportal", "Midzonal", "Pericentral"]
    fig2 = p_heat_str.draw()
    plt.close(fig2)

    fig_rad_str = radarplot_meta_enrichment(meta_str)
    assert isinstance(fig_rad_str, matplotlib.figure.Figure)
    spoke_labels_str = [t.get_text() for t in fig_rad_str.axes[0].get_xticklabels()]
    assert spoke_labels_str == ["Periportal", "Midzonal", "Pericentral"]
    plt.close(fig_rad_str)

    # 2. 1-based / sparse integer archetype index & integer/boolean metadata categories
    meta_int = pd.DataFrame(
        [[0.6, 0.4], [0.25, 0.75], [0.9, 0.1]],
        index=pd.Index([1, 2, 5], name="arch_num"),
        columns=pd.Index([0, 1], name="cluster_id"),
    )
    fig3 = barplot_meta_enrichment(meta_int).draw()
    plt.close(fig3)
    fig4 = heatmap_meta_enrichment(meta_int).draw()
    plt.close(fig4)
    fig_rad_int = radarplot_meta_enrichment(meta_int)
    spoke_labels_int = [t.get_text() for t in fig_rad_int.axes[0].get_xticklabels()]
    assert spoke_labels_int == ["A1", "A2", "A5"]
    plt.close(fig_rad_int)

    # Default 0..K-1 preserves ["A0", "A1", "A2"] radar spoke labels
    meta_default = meta_int.reset_index(drop=True)
    fig_rad_def = radarplot_meta_enrichment(meta_default)
    assert [t.get_text() for t in fig_rad_def.axes[0].get_xticklabels()] == ["A0", "A1", "A2"]
    plt.close(fig_rad_def)

    # 3. Continuous metadata enrichment (including negative z-scores and all-zero degenerate column)
    X_sim = np.array([[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.2, 0.3]], dtype=np.float64)
    Z_sim = np.array([[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    ad = _make_aa_adata(X_sim, Z_sim)
    compute_archetype_weights(ad)
    ad.obs["z_cov"] = [-1.5, 0.0, 2.5, -1.0]
    ad.obs["zero_cov"] = [0.0, 0.0, 0.0, 0.0]
    ad.obs["bool_cov"] = [True, False, True, False]

    for col in ("z_cov", "zero_cov", "bool_cov"):
        me = compute_meta_enrichment(ad, col)
        me.index = pd.Index(["Arch_I", "Arch_II", "Arch_III"], name="archetype")
        plt.close(barplot_meta_enrichment(me).draw())
        plt.close(heatmap_meta_enrichment(me).draw())
        plt.close(radarplot_meta_enrichment(me))
