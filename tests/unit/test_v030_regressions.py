import anndata
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import partipy as pt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from partipy.arch import AA
from partipy.decomposition import plot_shuffled_pca
from partipy.enrichment import (
    compute_archetype_weights,
    compute_meta_enrichment,
    extract_enriched_processes,
    extract_specific_processes,
)
from partipy.initialize import _init_A
from partipy.optim import (
    _compute_A_active_set,
    _compute_A_frank_wolfe,
    _compute_A_projected_gradients,
    _compute_alpha,
    _compute_B_active_set,
    _compute_B_frank_wolfe,
    _compute_B_projected_gradients,
    _compute_RSS_ABX,
    _compute_RSS_ABXalpha,
    _compute_RSS_AZ,
)
from partipy.plotting import (
    barplot_enrichment_comparison,
    barplot_functional_enrichment,
    plot_archetypes_2D,
    plot_bootstrap_2D,
)
from partipy.schema import INIT_ALGS, OPTIM_ALGS, WEIGHT_ALGS, ArchetypeConfig, query_configs_by_signature
from partipy.selection import compute_IC, compute_IC_approx
from partipy.simulate import simulate_archetypes
from partipy.utils import align_archetypes, compute_relative_rowwise_l2_distance
from partipy.weights import compute_bisquare_weights, compute_huber_weights


@pytest.mark.github_actions
@pytest.mark.parametrize("optim_str", OPTIM_ALGS)
def test_aa_transform_unseen_sample_counts_and_validation(optim_str: str) -> None:
    X_train, _, Z_true = simulate_archetypes(
        n_samples=120,
        n_archetypes=3,
        n_dimensions=4,
        noise_std=0.01,
        seed=11,
    )
    unfitted = AA(n_archetypes=3, optim=optim_str)
    with pytest.raises(ValueError, match="not been fitted"):
        unfitted.transform(X_train[:10])

    model = (
        AA(n_archetypes=3, optim=optim_str)
        if optim_str == "regularized_nnls"
        else AA(n_archetypes=3, optim=optim_str, derivative_max_iter=120)
    )
    # Shift and scale training data to also verify float32 translation/scale stability in transform()
    X_train_shifted = X_train * 1e4 + 1e5
    model.fit(X_train_shifted)

    with pytest.raises(ValueError, match="features"):
        model.transform(X_train_shifted[:5, :2])

    rng = np.random.default_rng(99)
    true_weights = rng.dirichlet(np.ones(3), size=34)
    X_query_full = (true_weights @ model.Z.astype(np.float64)).astype(np.float64)
    # Non-contiguous float64 slice with sample count != n_samples
    X_query = X_query_full[::2]
    assert not X_query.flags["C_CONTIGUOUS"]
    assert X_query.shape[0] != X_train.shape[0]

    A_query = model.transform(X_query)
    assert A_query.shape == (X_query.shape[0], 3)
    assert np.all(A_query >= -1e-6)
    np.testing.assert_allclose(A_query.sum(axis=1), 1.0, atol=1e-3)
    np.testing.assert_allclose(A_query @ model.Z.astype(np.float64), X_query, rtol=3e-3, atol=2e-2)


@pytest.mark.github_actions
def test_compute_alpha_refreshes_gradient_across_inner_iterations() -> None:
    X, A, _ = simulate_archetypes(n_samples=150, n_archetypes=3, n_dimensions=3, noise_std=0.2, seed=7)
    X32 = np.ascontiguousarray(X - X.mean(axis=0, keepdims=True), dtype=np.float32)
    A32 = np.ascontiguousarray(A, dtype=np.float32)
    B32 = np.zeros((3, 150), dtype=np.float32)
    B32[0, 0] = B32[1, 1] = B32[2, 2] = 1.0
    B32 = _compute_B_projected_gradients(X=X32, WX=X32, A=A32, B=B32)

    alpha0 = np.array([0.82, 0.82, 0.82], dtype=np.float32)
    alpha_1 = _compute_alpha(
        X=X32, WX=X32, B=B32, A=A32, alpha=alpha0.copy(), delta=0.25, derivative_max_iter=1, rel_tol_conv=0.0
    )
    alpha_15 = _compute_alpha(
        X=X32, WX=X32, B=B32, A=A32, alpha=alpha0.copy(), delta=0.25, derivative_max_iter=15, rel_tol_conv=0.0
    )
    rss_0 = float(_compute_RSS_ABXalpha(X32, A32, B32, X32, alpha0))
    rss_1 = float(_compute_RSS_ABXalpha(X32, A32, B32, X32, alpha_1))
    rss_15 = float(_compute_RSS_ABXalpha(X32, A32, B32, X32, alpha_15))
    assert rss_15 <= rss_1 <= rss_0


@pytest.mark.github_actions
def test_inner_solvers_monotone_and_preserve_exact_boundary_zeros() -> None:
    X, _, _ = simulate_archetypes(n_samples=300, n_archetypes=3, n_dimensions=3, noise_std=0.05, seed=21)
    X32 = np.ascontiguousarray(X - X.mean(axis=0, keepdims=True), dtype=np.float32)
    A_init = _init_A(n_samples=300, n_archetypes=3, seed=21)
    B_init = np.zeros((3, 300), dtype=np.float32)
    B_init[0, 0] = B_init[1, 1] = B_init[2, 2] = 1.0
    Z_init = np.ascontiguousarray(B_init @ X32, dtype=np.float32)

    for compute_A_fn in (_compute_A_projected_gradients, _compute_A_frank_wolfe, _compute_A_active_set):
        rss_before = float(_compute_RSS_AZ(X32, A_init, Z_init))
        A_opt = compute_A_fn(X=X32, Z=Z_init, A=A_init.copy())
        rss_after = float(_compute_RSS_AZ(X32, A_opt, Z_init))
        assert rss_after <= rss_before + 1e-5
        # Running again from converged A_opt must not degrade RSS
        A_opt2 = compute_A_fn(X=X32, Z=Z_init, A=A_opt.copy())
        rss_after2 = float(_compute_RSS_AZ(X32, A_opt2, Z_init))
        assert rss_after2 <= rss_after + 1e-5

    for compute_B_fn in (_compute_B_projected_gradients, _compute_B_frank_wolfe):
        rss_before = float(_compute_RSS_ABX(X32, A_opt, B_init, X32))
        B_opt = compute_B_fn(X=X32, WX=X32, A=A_opt, B=B_init.copy())
        rss_after = float(_compute_RSS_ABX(X32, A_opt, B_opt, X32))
        assert rss_after <= rss_before + 1e-5
        B_opt2 = compute_B_fn(X=X32, WX=X32, A=A_opt, B=B_opt.copy())
        rss_after2 = float(_compute_RSS_ABX(X32, A_opt, B_opt2, X32))
        assert rss_after2 <= rss_after + 1e-5

    # PCHA B projection should preserve exact zeros rather than adding 1e-9 everywhere
    B_pcha = _compute_B_projected_gradients(X=X32, WX=X32, A=A_opt, B=B_init.copy())
    assert int(np.sum(B_pcha == 0.0)) > 0
    np.testing.assert_allclose(B_pcha.sum(axis=1), 1.0, atol=1e-5)


@pytest.mark.github_actions
@settings(max_examples=8, deadline=None)
@given(
    shift=st.floats(min_value=-5e3, max_value=5e3, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=1e-2, max_value=1e3, allow_nan=False, allow_infinity=False),
    angle=st.floats(min_value=-np.pi, max_value=np.pi, allow_nan=False, allow_infinity=False),
)
def test_varexpl_and_fit_invariant_under_translation_scale_and_rotation(
    shift: float,
    scale: float,
    angle: float,
) -> None:
    X_base, _, _ = simulate_archetypes(n_samples=120, n_archetypes=3, n_dimensions=2, noise_std=0.05, seed=5)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)
    X_trans = (X_base @ rot) * scale + shift

    m_base = AA(n_archetypes=3, seed=5).fit(X_base)
    m_trans = AA(n_archetypes=3, seed=5).fit(X_trans)

    assert 0.0 <= m_trans.varexpl <= 1.0
    assert m_trans.varexpl == pytest.approx(m_base.varexpl, abs=2e-3)
    Z_expected = (m_base.Z @ rot) * scale + shift
    Z_aligned = align_archetypes(Z_expected, m_trans.Z)
    rel_err = compute_relative_rowwise_l2_distance(Z_expected - shift, Z_aligned - shift)
    assert np.all(rel_err < 0.05)


@pytest.mark.github_actions
@pytest.mark.parametrize("weight_str", [w for w in WEIGHT_ALGS if w is not None])
@pytest.mark.parametrize("init_str", INIT_ALGS)
def test_robust_aa_handles_extreme_outliers_with_early_stopping_and_all_initializers(
    weight_str: str,
    init_str: str,
) -> None:
    X_inliers, _, Z_true = simulate_archetypes(
        n_samples=400,
        n_archetypes=3,
        n_dimensions=3,
        noise_std=0.01,
        seed=123,
    )
    rng = np.random.default_rng(0)
    outliers = rng.normal(loc=50.0, scale=0.5, size=(4, 3))
    X = np.vstack([X_inliers, outliers])

    # Default early_stopping=True works directly in robust mode
    model = AA(n_archetypes=3, init=init_str, weight=weight_str, seed=42)
    model.fit(X)

    Z_hat = align_archetypes(Z_true, model.Z)
    rel_dist = compute_relative_rowwise_l2_distance(Z_true, Z_hat)
    assert np.all(rel_dist < 0.15)
    # Archetype convex combinations B must not place mass on the 50x outliers and Z == B @ X
    assert float(model.B[:, 400:].sum()) == 0.0
    np.testing.assert_allclose(model.B.sum(axis=1), 1.0, atol=1e-4)
    np.testing.assert_allclose(model.Z, model.B @ X, atol=1e-3)
    # Outliers should be heavily downweighted relative to median inlier weight
    assert float(np.max(model.W[400:])) < 0.05 * float(np.median(model.W[:400]))


@pytest.mark.github_actions
def test_weight_functions_isotropy_zero_residuals_and_epsilon() -> None:
    R_zero = np.zeros((16, 3), dtype=np.float32)
    w_bi_zero = compute_bisquare_weights(R_zero)
    w_hu_zero = compute_huber_weights(R_zero)
    assert not np.any(np.isnan(w_bi_zero))
    assert not np.any(np.isnan(w_hu_zero))
    np.testing.assert_allclose(w_bi_zero, 1.0)
    np.testing.assert_allclose(w_hu_zero, 1.0)

    rng = np.random.default_rng(17)
    R = rng.normal(scale=0.1, size=(60, 2))
    R[-2:] = np.array([[5.0, 0.0], [0.0, -6.0]])
    theta = 0.73
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    np.testing.assert_allclose(compute_bisquare_weights(R), compute_bisquare_weights(R @ rot), atol=1e-6)
    np.testing.assert_allclose(compute_huber_weights(R), compute_huber_weights(R @ rot), atol=1e-6)

    # Custom epsilon floor is respected by both Huber and Bisquare
    R_tiny = np.vstack([np.zeros((50, 2)), np.full((2, 2), 1e-3)])
    w_hu_default = compute_huber_weights(R_tiny, epsilon=1e-6)
    w_hu_large_eps = compute_huber_weights(R_tiny, epsilon=1.0)
    assert float(w_hu_default[-1]) < 0.1
    assert float(w_hu_large_eps[-1]) == pytest.approx(1.0)


@pytest.mark.github_actions
def test_aa_fit_preserves_coreset_size_handles_zero_max_iter_and_zero_rss() -> None:
    X1, _, _ = simulate_archetypes(n_samples=200, n_archetypes=3, n_dimensions=3, noise_std=0.05, seed=1)
    X2, _, _ = simulate_archetypes(n_samples=400, n_archetypes=3, n_dimensions=3, noise_std=0.05, seed=2)

    coreset_aa = AA(n_archetypes=3, coreset_algorithm="uniform", coreset_fraction=0.2, seed=1)
    assert coreset_aa.coreset_size is None
    coreset_aa.fit(X1)
    assert coreset_aa.coreset_size is None
    coreset_aa.fit(X2)
    assert coreset_aa.coreset_size is None
    assert coreset_aa.A.shape == (400, 3)

    zero_iter_aa = AA(n_archetypes=3, max_iter=0, verbose=True, seed=1)
    zero_iter_aa.fit(X1)
    assert len(zero_iter_aa.RSS_trace) == 0
    assert zero_iter_aa.fitting_info["n_iter"] is None

    # Exact noiseless 3-point simplex -> exact zero RSS must not empty RSS_trace
    X_exact = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    exact_aa = AA(n_archetypes=3, init="uniform", max_iter=25, seed=0).fit(X_exact)
    assert len(exact_aa.RSS_trace) >= 1
    assert exact_aa.RSS == pytest.approx(0.0, abs=1e-6)


@pytest.mark.github_actions
def test_compute_ic_matches_suleman_eq12_and_agrees_asymptotically_with_approx() -> None:
    X, _, _ = simulate_archetypes(n_samples=1500, n_archetypes=4, n_dimensions=3, noise_std=0.08, seed=12)
    model = AA(n_archetypes=4, seed=12).fit(X)
    X_tilde = model.A @ model.Z

    ic_exact = compute_IC(X, X_tilde, n_archetypes=4)
    ic_approx = compute_IC_approx(X, X_tilde, n_archetypes=4)
    # Suleman Eq. 12 and Eq. 13 differ only by 2 * (k - 1) / (N * effic), which is O(1/N)
    assert abs(ic_exact - ic_approx) < 0.02

    # 1D and rank-deficient inputs should also succeed cleanly
    assert np.isfinite(compute_IC(X[:, :1], X_tilde[:, :1], n_archetypes=2))
    X_rank_def = np.column_stack([X, X[:, 0]])
    X_tilde_rank_def = np.column_stack([X_tilde, X_tilde[:, 0]])
    assert np.isfinite(compute_IC(X_rank_def, X_tilde_rank_def, n_archetypes=4))


@pytest.mark.github_actions
def test_set_obsm_bounds_and_compute_archetypes_with_coreset_size() -> None:
    X, _, _ = simulate_archetypes(n_samples=120, n_archetypes=3, n_dimensions=5, noise_std=0.05, seed=3)
    adata = anndata.AnnData(X=X, obsm={"X_pca": X.copy()})

    with pytest.raises(ValueError):
        pt.set_obsm(adata, "X_pca", [5])  # 0-based index 5 is out of bounds for 5 columns
    with pytest.raises(ValueError):
        pt.set_obsm(adata, "X_pca", [-1])
    with pytest.raises(ValueError):
        pt.set_obsm(adata, "X_pca", [])
    with pytest.raises(ValueError):
        pt.set_obsm(adata, "X_pca", 0)

    pt.set_obsm(adata, "X_pca", [0, 2, 4])
    Z = pt.compute_archetypes(
        adata,
        n_archetypes=3,
        n_restarts=2,
        coreset_algorithm="uniform",
        coreset_size=30,
        n_jobs=1,
        return_result=True,
        archetypes_only=True,
    )
    assert Z is not None and Z.shape == (3, 3)


@pytest.mark.github_actions
def test_compute_meta_enrichment_dtypes_and_preserves_cached_weights() -> None:
    X, _, _ = simulate_archetypes(n_samples=40, n_archetypes=3, n_dimensions=3, noise_std=0.05, seed=9)
    adata = anndata.AnnData(X=X, obsm={"X_pca": X.copy()})
    pt.set_obsm(adata, "X_pca", 3)
    pt.compute_archetypes(adata, n_archetypes=3, n_restarts=1, n_jobs=1)
    compute_archetype_weights(adata)

    adata.obs["cat_col"] = pd.Categorical(["T", "B"] * 20, categories=["T", "B", "Unused"])
    adata.obs["bool_col"] = [i % 2 == 0 for i in range(40)]
    adata.obs["obj_col"] = pd.Series(["g1", "g2"] * 20, index=adata.obs_names, dtype=object)
    adata.obs["cont_col"] = np.linspace(0.0, 10.0, 40)

    # Corrupt weight normalization deliberately to verify continuous mode does not mutate cache in-place
    cfg = next(iter(adata.uns["AA_cell_weights"]))
    adata.uns["AA_cell_weights"][cfg] = adata.uns["AA_cell_weights"][cfg] * 3.0
    before = adata.uns["AA_cell_weights"][cfg].copy()

    res_cat = compute_meta_enrichment(adata, "cat_col", datatype="automatic")
    res_bool = compute_meta_enrichment(adata, "bool_col", datatype="automatic")
    res_obj = compute_meta_enrichment(adata, "obj_col", datatype="automatic")
    res_cont = compute_meta_enrichment(adata, "cont_col", datatype="automatic")

    assert res_cat.shape == (3, 3) and not res_cat.isna().any().any()
    assert res_bool.shape == (3, 2)
    assert res_obj.shape == (3, 2)
    assert res_cont.shape == (3, 1)
    np.testing.assert_allclose(adata.uns["AA_cell_weights"][cfg], before)


@pytest.mark.github_actions
def test_schema_default_coreset_none_and_plotting_draw_regressions() -> None:
    # Doctest example from schema.py
    ref = ArchetypeConfig(n_archetypes=5, n_dimensions=(50,), init="plus_plus", optim="projected_gradients")
    cfgs = [
        ref,
        ref.model_copy(update={"n_archetypes": 10}),
        ref.model_copy(update={"optim": "frank_wolfe"}),
    ]
    matched = query_configs_by_signature(cfgs, ref)
    assert matched == [cfgs[0], cfgs[1]]

    with pytest.raises(ValueError, match="exactly one"):
        ArchetypeConfig(n_archetypes=3, n_dimensions=(0, 1), coreset_algorithm="standard")

    # plot_shuffled_pca with zero included PCs
    adata = anndata.AnnData(X=np.ones((20, 4)))
    adata.uns["AA_pca"] = pd.DataFrame(
        {
            "component": [0, 1, 2],
            "variance_unshuffled": [0.9, 0.8, 0.7],
            "variance_shuffled_mean": [1.0, 0.9, 0.8],
            "variance_shuffled_std": [0.1, 0.1, 0.1],
            "variance_shuffled_mean+std": [1.1, 1.0, 0.9],
            "variance_shuffled_mean-std": [0.9, 0.8, 0.7],
            "included": [False, False, False],
        }
    )
    fig = plot_shuffled_pca(adata).draw()
    plt.close(fig)

    # Real extract_enriched_processes / extract_specific_processes tables (both int and str archetype indices)
    arch_indices: list[pd.Index] = [pd.RangeIndex(3), pd.Index(["0", "1", "2"])]
    for arch_index in arch_indices:
        est = pd.DataFrame(
            [[2.5, -0.5, 0.2], [-0.4, 1.9, 0.3], [0.1, 0.2, 3.1]],
            index=arch_index,
            columns=["ProcA", "ProcB", "ProcC"],
        )
        pval = pd.DataFrame(np.full((3, 3), 0.01), index=arch_index, columns=["ProcA", "ProcB", "ProcC"])
        enriched = extract_enriched_processes(est, pval, n=3)
        specific = extract_specific_processes(est, pval, n=3)

        orig_process_dtype = enriched[0]["Process"].dtype
        orig_cols = list(enriched[0].columns)
        func_plots = barplot_functional_enrichment(enriched, show=False)
        assert enriched[0]["Process"].dtype == orig_process_dtype
        assert list(enriched[0].columns) == orig_cols
        for p in func_plots:
            fig = p.draw()
            plt.close(fig)

        comp_plot = barplot_enrichment_comparison(specific[0])
        # Only the 3 archetype columns should be melted (not act_* or pval_*)
        assert set(comp_plot.data["Archetype"].unique()) == {"0", "1", "2"}
        fig = comp_plot.draw()
        plt.close(fig)

    # 8 archetypes in 2D uses DEFAULT_ARCHETYPE_COLORS (<= 8) and draws cleanly
    X8, _, _ = simulate_archetypes(n_samples=160, n_archetypes=8, n_dimensions=3, noise_std=0.05, seed=8)
    adata8 = anndata.AnnData(X=X8, obsm={"X_pca": X8.copy()})
    pt.set_obsm(adata8, "X_pca", 3)
    pt.compute_archetypes(adata8, n_archetypes=8, n_restarts=1, n_jobs=1)
    pt.compute_bootstrap_variance(adata8, n_bootstrap=3, n_archetypes_list=[8], n_jobs=1)
    fig_a = plot_archetypes_2D(adata8, result_filters={"n_archetypes": 8}).draw()
    plt.close(fig_a)
    fig_a2 = plot_archetypes_2D(adata8, n_archetypes=8).draw()
    plt.close(fig_a2)
    fig_b = plot_bootstrap_2D(adata8, result_filters={"n_archetypes": 8}).draw()
    plt.close(fig_b)
    fig_b2 = plot_bootstrap_2D(adata8, n_archetypes=8).draw()
    plt.close(fig_b2)


@pytest.mark.github_actions
def test_incremental_furthest_sum_matches_reference_cdist_indices() -> None:
    from partipy.initialize import _init_furthest_sum, _project_onto_segment_2
    from scipy.spatial.distance import cdist

    X, _, _ = simulate_archetypes(n_samples=250, n_archetypes=6, n_dimensions=7, noise_std=0.05, seed=31)
    X32 = np.ascontiguousarray(X, dtype=np.float32)

    for seed in (0, 42, 123):
        for k in (2, 5, 8):
            rng = np.random.default_rng(seed=seed)
            first_idx = int(rng.choice(X32.shape[0], size=1)[0])
            all_indices = np.arange(X32.shape[0], dtype=int)
            ref_selected = [first_idx]
            for step in range(1, k + 11):
                if step > (k - 1):
                    ref_selected = ref_selected[1:]
                dists = cdist(X32[ref_selected, :], X32, metric="euclidean")
                mean_d = dists.mean(axis=0)
                zero_d = dists.min(axis=0)
                allowed = all_indices[zero_d > 0]
                ref_selected.append(int(allowed[np.argmax(mean_d[zero_d > 0])]))

            B_fast, fast_selected = _init_furthest_sum(X32, n_archetypes=k, seed=seed, return_indices=True)
            assert fast_selected == ref_selected
            assert B_fast.shape == (k, X32.shape[0])

    # Verify closed-form k=2 segment projection is exact (achieves <= RSS of 300-step PCHA)
    A_seg, sq_res = _project_onto_segment_2(X32, X32[0], X32[1])
    Z2 = np.ascontiguousarray(X32[:2], dtype=np.float32)
    A_pcha = _compute_A_projected_gradients(
        X=X32, Z=Z2, A=_init_A(X32.shape[0], 2, seed=0), derivative_max_iter=300, rel_tol_conv=1e-7
    )
    assert float(_compute_RSS_AZ(X32, A_seg, Z2)) <= float(_compute_RSS_AZ(X32, A_pcha, Z2)) + 1e-5
    np.testing.assert_allclose(A_seg, A_pcha, atol=6e-3)
    np.testing.assert_allclose(sq_res, np.sum((X32 - A_seg @ Z2) ** 2, axis=1), rtol=1e-5, atol=1e-5)


@pytest.mark.github_actions
def test_shuffled_pca_parallel_parity_and_capped_threadpool_limits() -> None:
    from partipy._threading import _capped_threadpool_limits
    from threadpoolctl import threadpool_info, threadpool_limits

    X, _, _ = simulate_archetypes(n_samples=240, n_archetypes=3, n_dimensions=12, noise_std=0.02, seed=19)
    adata = anndata.AnnData(X=X.copy())
    df_serial = pt.compute_shuffled_pca(adata, n_components=8, n_shuffle=6, seed=77, n_jobs=1, save_to_anndata=False)
    df_parallel = pt.compute_shuffled_pca(adata, n_components=8, n_shuffle=6, seed=77, n_jobs=2, save_to_anndata=False)
    assert df_serial is not None and df_parallel is not None
    pd.testing.assert_frame_equal(df_serial, df_parallel, rtol=1e-5, atol=1e-5)

    # Stricter outer threadpool limit (1) must never be raised by an inner cap (4)
    with threadpool_limits(limits=1):
        with _capped_threadpool_limits(4):
            for info in threadpool_info():
                assert int(info["num_threads"]) <= 1


@pytest.mark.github_actions
@pytest.mark.parametrize("test_kind", ["wilcox", "ttest"])
@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
@pytest.mark.parametrize("bin_stat", ["mean", "median"])
def test_fast_jit_gene_enrichment_exact_scipy_parity_sparse_and_dense(
    test_kind: str,
    alternative: str,
    bin_stat: str,
) -> None:
    from partipy.enrichment import (
        _eval_single_gene_fallback,
        compute_quantile_based_gene_enrichment,
    )
    from scipy import sparse as sp
    from scipy.spatial.distance import cdist

    rng = np.random.default_rng(2026)
    n_cells, n_genes, n_pcs, k = 180, 24, 3, 3
    X_pca, _, _ = simulate_archetypes(n_samples=n_cells, n_archetypes=k, n_dimensions=n_pcs, noise_std=0.05, seed=10)
    # Build matrix with dense ties, negative values, explicit zeros, all-zero gene, and constant gene
    expr_dense = rng.choice([-1.5, 0.0, 0.0, 0.0, 1.0, 2.5, 4.0], size=(n_cells, n_genes)).astype(np.float64)
    expr_dense[:, 0] = 0.0  # all-zero gene
    expr_dense[:, 1] = 2.0  # constant non-zero gene
    expr_dense[0, 2] = 0.0
    if test_kind == "ttest":
        expr_dense[3, 4] = np.nan  # NaN fallback column
    # Build CSR and explicitly retain a stored 0.0 at (0, 2) without changing matrix values
    coo = sp.coo_matrix(expr_dense)
    expr_csr = sp.csr_matrix(
        (
            np.append(coo.data, 0.0),
            (np.append(coo.row, 0), np.append(coo.col, 2)),
        ),
        shape=expr_dense.shape,
    )
    expr_csr.sum_duplicates()
    # Explicitly keep a stored zero in column 2 by setting first nonzero of col 2 (and matching dense) to 0.0
    col2_rows = np.where(expr_dense[:, 2] != 0.0)[0]
    if col2_rows.size > 0:
        r_exp0 = int(col2_rows[0])
        expr_dense[r_exp0, 2] = 0.0
        expr_csr = sp.csr_matrix(expr_dense)
        # Re-add explicit stored zero directly in CSR data array
        r_other_nz = int(col2_rows[1]) if col2_rows.size > 1 else 0
        expr_dense[r_other_nz, 2] = 0.0
        for p in range(expr_csr.indptr[r_other_nz], expr_csr.indptr[r_other_nz + 1]):
            if expr_csr.indices[p] == 2:
                expr_csr.data[p] = 0.0
    assert int(np.sum(expr_csr.data == 0.0)) >= 1

    adata_dense = anndata.AnnData(X=expr_dense.copy(), obsm={"X_pca": X_pca.copy()})
    adata_dense.var_names = [f"g_{i}" for i in range(n_genes)]
    pt.set_obsm(adata_dense, "X_pca", n_pcs)
    pt.compute_archetypes(adata_dense, n_archetypes=k, n_restarts=1, n_jobs=1, seed=10)

    adata_sparse = adata_dense.copy()
    adata_sparse.X = expr_csr

    df_dense = compute_quantile_based_gene_enrichment(
        adata_dense,
        test=test_kind,  # type: ignore[arg-type]
        alternative=alternative,  # type: ignore[arg-type]
        max_in_bin0_stat=bin_stat,  # type: ignore[arg-type]
    )
    df_sparse = compute_quantile_based_gene_enrichment(
        adata_sparse,
        test=test_kind,  # type: ignore[arg-type]
        alternative=alternative,  # type: ignore[arg-type]
        max_in_bin0_stat=bin_stat,  # type: ignore[arg-type]
    )
    pd.testing.assert_frame_equal(df_dense, df_sparse, rtol=1e-11, atol=1e-12)
    # Zero-variance / constant genes must never poison valid genes' BH-FDR pval_adj to NaN
    non_const_df = df_dense[~df_dense["gene"].isin(["g_0", "g_1"])]
    assert np.all(np.isfinite(non_const_df["pval_adj"].to_numpy()))

    # Verify exact row-by-row parity against direct SciPy reference calls
    Z = pt.get_aa_result(adata_dense, n_archetypes=k)["Z"]
    dists = cdist(X_pca, Z)
    for arch_idx in range(k):
        r_vec = np.argsort(np.argsort(dists[:, arch_idx]))
        bin_id = np.minimum((r_vec * 10) // n_cells, 9)
        sub_df = df_dense[df_dense["arch_idx"] == arch_idx].reset_index(drop=True)
        for g_idx in range(n_genes):
            ref = _eval_single_gene_fallback(
                gene_vec=expr_dense[:, g_idx],
                bin_id=bin_id,
                n_bins=10,
                test=test_kind,  # type: ignore[arg-type]
                alternative=alternative,  # type: ignore[arg-type]
                require_max_in_bin0=True,
                max_in_bin0_stat=bin_stat,  # type: ignore[arg-type]
            )
            row = sub_df.iloc[g_idx]
            assert row["stat"] == pytest.approx(ref[0], rel=1e-11, abs=1e-11, nan_ok=True)
            assert row["pval"] == pytest.approx(ref[1], rel=1e-10, abs=1e-11, nan_ok=True)
            assert row["mean_diff"] == pytest.approx(ref[2], rel=1e-11, abs=1e-12, nan_ok=True)
            assert row["median_diff"] == pytest.approx(ref[3], rel=1e-11, abs=1e-12, nan_ok=True)
            assert bool(row["max_in_bin0"]) is bool(ref[8])


@pytest.mark.github_actions
def test_obs_enrichment_fdr_and_t_ratio_pruning_and_guardrail() -> None:
    from partipy.enrichment import (
        compute_quantile_based_categorical_enrichment,
        compute_quantile_based_continuous_enrichment,
    )
    from partipy.paretoti import _prune_interior_points_exact
    from scipy.spatial import ConvexHull

    X_4d, _, _ = simulate_archetypes(n_samples=2500, n_archetypes=5, n_dimensions=4, noise_std=0.05, seed=44)
    pruned_4d = _prune_interior_points_exact(X_4d)
    assert pruned_4d.shape[0] < X_4d.shape[0]
    assert ConvexHull(pruned_4d).volume == pytest.approx(ConvexHull(X_4d).volume, rel=1e-12)

    adata = anndata.AnnData(X=np.zeros((250, 4)), obsm={"X_pca": X_4d[:250].copy()})
    rng = np.random.default_rng(44)
    adata.obs["s1"] = X_4d[:250, 0]
    adata.obs["s2"] = rng.normal(size=250)
    adata.obs["cat"] = pd.Categorical(np.where(X_4d[:250, 0] > 0.0, "hi", "lo"))
    pt.set_obsm(adata, "X_pca", 4)
    pt.compute_archetypes(adata, n_archetypes=4, n_restarts=1, n_jobs=1, seed=44)

    for scope in ("per_archetype", "global", "none"):
        cont_df = compute_quantile_based_continuous_enrichment(
            adata,
            colnames=["s1", "s2"],
            p_adjust_scope=scope,  # type: ignore[arg-type]
        )
        cat_df = compute_quantile_based_categorical_enrichment(
            adata,
            colnames="cat",
            min_category_count=10,
            p_adjust_scope=scope,  # type: ignore[arg-type]
        )
        assert "pval_adj" in cont_df.columns
        assert "pval_adj" in cat_df.columns
        if scope == "none":
            np.testing.assert_allclose(cont_df["pval_adj"], cont_df["pval"])
            np.testing.assert_allclose(cat_df["pval_adj"], cat_df["pval"])

    # High-dimensional t-ratio guardrail
    X_10d, _, _ = simulate_archetypes(n_samples=160, n_archetypes=10, n_dimensions=10, noise_std=0.05, seed=10)
    adata_hi = anndata.AnnData(X=np.zeros((160, 2)), obsm={"X_pca": X_10d})
    pt.set_obsm(adata_hi, "X_pca", 10)
    pt.compute_archetypes(adata_hi, n_archetypes=10, n_restarts=1, n_jobs=1, seed=10)
    with pytest.raises(ValueError, match="max_hull_dim"):
        pt.compute_t_ratio(adata_hi, return_result=True)
    # Can override with max_hull_dim=10 or None on a smaller 4D case
    tr_ok = pt.compute_t_ratio(adata, max_hull_dim=4, return_result=True)
    assert tr_ok is not None and tr_ok > 0.0


@pytest.mark.github_actions
@pytest.mark.parametrize("weight_mode", ["bisquare", "huber"])
def test_robust_aa_2d_vignette_preserves_triangle_corners(weight_mode: str) -> None:
    """Ensure full-dimensional 2D triangle (K=3, D=2) with zero-residual interior does not shrink inward."""
    X, _, Z_true = simulate_archetypes(n_samples=1_000, n_archetypes=3, n_dimensions=2, noise_std=0.10, seed=123)
    rng = np.random.default_rng(seed=42)
    outliers = rng.normal(loc=np.array([-1.0, 1.5]), scale=(0.1, 0.1), size=(5, 2))
    X_wo = np.vstack([X, outliers])

    model = AA(n_archetypes=3, weight=weight_mode, early_stopping=False).fit(X_wo)
    Z_hat = align_archetypes(Z_true, model.Z)
    rel_err = compute_relative_rowwise_l2_distance(Z_true, Z_hat)
    assert float(np.mean(rel_err)) < 0.12
    assert float(np.max(rel_err)) < 0.16
    assert float(np.median(model.W[:1000])) > 0.90
    if weight_mode == "bisquare":
        np.testing.assert_allclose(model.W[1000:], 0.0, atol=1e-7)
    else:
        assert float(np.max(model.W[1000:])) < 0.15


@pytest.mark.github_actions
def test_active_set_kkt_optimality_and_anndata_pipeline() -> None:
    """Verify active_set solver global simplex QP optimality, Caratheodory support, coreset/delta/robust modes."""
    X, _, Z_true = simulate_archetypes(n_samples=400, n_archetypes=4, n_dimensions=5, noise_std=0.05, seed=17)
    X32 = np.ascontiguousarray(X - X.mean(axis=0, keepdims=True), dtype=np.float32)
    Z32 = np.ascontiguousarray(Z_true - X.mean(axis=0, keepdims=True), dtype=np.float32)

    # _compute_A_active_set reaches global simplex QP minimum (<= 400-iter PCHA/FW RSS) both cold- and warm-started
    A_as_cold = _compute_A_active_set(X=X32, Z=Z32, A=None)
    A_init = _init_A(n_samples=400, n_archetypes=4, seed=17)
    A_as_warm = _compute_A_active_set(X=X32, Z=Z32, A=A_init)
    A_pcha = _compute_A_projected_gradients(X=X32, Z=Z32, A=A_init, derivative_max_iter=400, rel_tol_conv=1e-7)
    rss_as_cold = float(_compute_RSS_AZ(X32, A_as_cold, Z32))
    rss_as_warm = float(_compute_RSS_AZ(X32, A_as_warm, Z32))
    rss_pcha = float(_compute_RSS_AZ(X32, A_pcha, Z32))
    assert rss_as_cold <= rss_pcha + 1e-4
    assert rss_as_warm <= rss_pcha + 1e-4
    np.testing.assert_allclose(A_as_warm.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(A_as_warm >= 0.0)

    # _compute_B_active_set monotonically decreases weighted + relaxed objective
    rng = np.random.default_rng(17)
    w_sqrt = rng.uniform(0.3, 1.0, size=(400, 1)).astype(np.float32)
    WX32 = np.ascontiguousarray(w_sqrt * X32, dtype=np.float32)
    WA32 = np.ascontiguousarray(w_sqrt * A_as_warm, dtype=np.float32)
    B0 = np.zeros((4, 400), dtype=np.float32)
    B0[0, 0] = B0[1, 1] = B0[2, 2] = B0[3, 3] = 1.0
    alpha_vec = np.array([1.10, 0.95, 1.15, 1.05], dtype=np.float32)
    rss_b0 = float(_compute_RSS_ABXalpha(X32, WA32, B0, WX32, alpha_vec))
    B1 = _compute_B_active_set(X=X32, WX=WX32, A=WA32, B=B0, alpha=alpha_vec)
    rss_b1 = float(_compute_RSS_ABXalpha(X32, WA32, B1, WX32, alpha_vec))
    assert rss_b1 <= rss_b0 + 1e-5
    np.testing.assert_allclose(B1.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(B1 >= 0.0)

    # AnnData end-to-end integration via alias 'AS' and canonical 'active_set' matches PCHA solution and <= RSS
    adata = anndata.AnnData(X=X.copy(), obsm={"X_pca": X.copy()})
    pt.set_obsm(adata, "X_pca", 5)
    pt.compute_archetypes(adata, n_archetypes=4, optim="AS", n_restarts=2, n_jobs=1, seed=17)
    pt.compute_archetypes(adata, n_archetypes=4, optim="PCHA", n_restarts=2, n_jobs=1, seed=17)
    res_as = pt.get_aa_result(adata, n_archetypes=4, optim="active_set")
    res_pcha = pt.get_aa_result(adata, n_archetypes=4, optim="projected_gradients")
    Z_as_vs_pcha = align_archetypes(res_pcha["Z"], res_as["Z"])
    assert float(np.max(compute_relative_rowwise_l2_distance(res_pcha["Z"], Z_as_vs_pcha))) < 0.03
    assert float(res_as["RSS"][-1]) <= float(res_pcha["RSS"][-1]) * 1.005
