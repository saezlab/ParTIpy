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
    if weight_str == "bisquare":
        assert np.all(rel_dist < 0.15)
    else:
        # Huber retains bounded nonzero linear influence from the 4 unidirectional 50x outliers (Eq. 91)
        assert np.all(rel_dist < 0.22)
        assert float(np.mean(rel_dist)) < 0.14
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


@pytest.mark.github_actions
def test_pr42_codex_review_regressions() -> None:
    """Regression coverage for PR #42 review findings: default config hash, Huber full loss, RSS units, switched obsm, precision, relaxed NNLS, and constant coreset."""
    # Low-1: Default ArchetypeConfig without explicit optim_kwargs is hashable
    cfg_default = ArchetypeConfig(n_dimensions=(0, 1), n_archetypes=3)
    assert isinstance(hash(cfg_default), int)

    # Low-3a: Constant zero-variance matrices do not divide by zero in coreset construction
    X_const = np.ones((40, 3), dtype=np.float64)
    for coreset_alg in ("standard", "lightweight_kmeans", "uniform"):
        m_const_cs = AA(n_archetypes=3, coreset_algorithm=coreset_alg, coreset_size=12, max_iter=5).fit(X_const)
        assert np.isfinite(m_const_cs.RSS)
        assert m_const_cs.varexpl == 1.0

    # M1: Large offset + unit Gaussian variation preserves float64 variance before float32 solver cast
    rng = np.random.default_rng(42)
    X_offset = 1e9 + rng.standard_normal((100, 3))
    for opt in ("PCHA", "FW"):
        m_off = AA(n_archetypes=3, optim=opt, max_iter=20).fit(X_offset)
        raw_rss = float(np.sum((X_offset - m_off.A.astype(np.float64) @ m_off.Z.astype(np.float64)) ** 2))
        assert m_off.RSS == pytest.approx(raw_rss, rel=1e-9, abs=1e-9)
        assert 0.0 < m_off.varexpl < 1.0

    # M3: Relaxed regularized_nnls scales only X.T by alpha_k (does not cancel alpha)
    from partipy.optim import _compute_B_regularized_nnls

    X_rel = np.array([[-1.0], [1.0]], dtype=np.float32)
    A_rel = np.eye(2, dtype=np.float32)
    alpha_rel = np.full(2, 1.2, dtype=np.float32)
    B_star = np.array([[11.0, 1.0], [1.0, 11.0]], dtype=np.float32) / 12.0
    B_nnls = _compute_B_regularized_nnls(X=X_rel, WX=X_rel, A=A_rel, B=B_star, alpha=alpha_rel)
    np.testing.assert_allclose(B_nnls, B_star, atol=1e-4)
    assert float(np.sum(np.square(X_rel - A_rel @ (alpha_rel[:, None] * B_nnls) @ X_rel))) < 1e-7

    # M7: Unknown optim_kwargs raise upfront; valid line_search_max_iter works with delta=0 and delta>0
    with pytest.raises(TypeError, match="Unexpected optimizer keyword"):
        AA(n_archetypes=2, unknown_option=1)
    for d_val in (0.0, 0.2):
        m_ls = AA(n_archetypes=2, optim="PCHA", max_iter=2, line_search_max_iter=5, delta=d_val).fit(
            rng.standard_normal((30, 2))
        )
        assert np.isfinite(m_ls.RSS)

    # H2 (PR #42 solvers): Shifted Z = [10000, 10001] exact dyadic warm starts stay accurate
    Z_shift = np.array([[10000.0], [10001.0]], dtype=np.float32)
    a_grid = (np.arange(1, 16, dtype=np.float32)[:, None]) / 16.0
    A_exact = np.c_[1.0 - a_grid, a_grid]
    X_dyadic = A_exact @ Z_shift
    for fn in (_compute_A_projected_gradients, _compute_A_frank_wolfe):
        A_upd = fn(X_dyadic, Z_shift, A_exact.copy())
        err = np.max(np.abs(A_upd.astype(np.float64) @ Z_shift.astype(np.float64) - X_dyadic.astype(np.float64)))
        assert float(err) < 1e-4

    # H4: Huber keeps all N observations in weighted loss while restricting dictionary to candidates, and RSS_trace[-1] matches post-update loss
    X_base = np.random.default_rng(42).normal(size=(100, 2)).astype(np.float32)
    Z_pos = AA(2, weight="huber", max_iter=30, centering=False, scaling=False, early_stopping=False, optim="PCHA").fit(
        np.vstack([X_base, np.array([[0.0, 100.0]], dtype=np.float32)])
    )
    Z_neg = AA(2, weight="huber", max_iter=30, centering=False, scaling=False, early_stopping=False, optim="PCHA").fit(
        np.vstack([X_base, np.array([[0.0, -100.0]], dtype=np.float32)])
    )
    assert not np.allclose(Z_pos.Z, Z_neg.Z)
    X_pos = np.vstack([X_base, np.array([[0.0, 100.0]], dtype=np.float32)])
    final_loss = compute_huber_weights(X_pos - Z_pos.A @ Z_pos.Z.astype(np.float32), return_loss=True)[1]
    assert float(Z_pos.RSS_trace[-1]) == pytest.approx(float(final_loss), rel=1e-5)

    # H5 & H8: Selection metrics and permutation p-values use raw full-data RSS_full, and compute_t_ratio uses resolved config's obsm_key
    X_perm_base = np.random.default_rng(42).standard_normal((80, 2))
    p_vals = []
    for s_factor in (0.125, 8.0):
        X_s = X_perm_base * s_factor
        ad_s = anndata.AnnData(X=X_s)
        ad_s.obsm["first"] = X_s.copy()
        ad_s.obsm["second"] = X_s * 0.1
        pt.set_obsm(ad_s, "first", 2)
        sel_df = pt.compute_selection_metrics(
            ad_s, n_archetypes_list=[3], n_restarts=1, n_jobs=1, max_iter=20, weight="huber", return_result=True
        )
        assert sel_df is not None
        res_s = pt.get_aa_result(ad_s)
        raw_full_rss = float(np.sum((X_s - res_s["A"] @ res_s["Z"]) ** 2))
        assert float(sel_df["RSS"].iloc[0]) == pytest.approx(raw_full_rss, rel=1e-5)
        perm_res = pt.t_ratio_significance(ad_s, n_iter=10, n_jobs=1, seed=7)
        p_vals.append(perm_res["rss_p_value"])
        t_before = pt.compute_t_ratio(ad_s, result_filters={"obsm_key": "first"}, return_result=True)
        pt.set_obsm(ad_s, "second", 2)
        t_after = pt.compute_t_ratio(ad_s, result_filters={"obsm_key": "first"}, return_result=True)
        assert t_before == pytest.approx(t_after, rel=1e-12)
    assert p_vals[0] == pytest.approx(p_vals[1], abs=1e-12)


@pytest.mark.github_actions
def test_pr43_codex_review_regressions() -> None:
    """Regression coverage for PR #43 review findings: Away-Step FW simplex invariant, legacy positional compute_selection_metrics, and AA++ duplicate-index prevention."""
    from partipy.initialize import _init_plus_plus

    # H1: Uncentered bisquare Away-Step Frank-Wolfe preserves exact simplex row sums on embedded triangle
    X_fw = np.zeros((100, 5), dtype=np.float32)
    X_fw[:, :2] = np.random.default_rng(42).dirichlet(np.ones(3), 100)[:, :2].astype(np.float32)
    m_fw = AA(3, weight="bisquare", optim="frank_wolfe", centering=False, max_iter=45).fit(X_fw)
    assert np.all(m_fw.A >= 0.0)
    np.testing.assert_allclose(m_fw.A.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(m_fw.B >= 0.0)
    np.testing.assert_allclose(m_fw.B.sum(axis=1), 1.0, atol=1e-6)

    # M4: Legacy v0.2.0 18-argument positional call to compute_selection_metrics works (save_to_anndata=False, return_result=True)
    X_pos = np.random.default_rng(0).normal(size=(30, 2))
    ad_pos = anndata.AnnData(X=X_pos)
    ad_pos.obsm["X_pca"] = X_pos.copy()
    pt.set_obsm(ad_pos, "X_pca", 2)
    df_pos = pt.compute_selection_metrics(
        ad_pos, None, None, [3], 1, None, None, None, 20, True, 1e-4, None, 0.1, None, 0.0, 42, False, True, n_jobs=1
    )
    assert isinstance(df_pos, pd.DataFrame) and len(df_pos) == 1
    assert "AA_selection_metrics" not in ad_pos.uns

    # Low-3c: AA++ never selects duplicate indices on tiny-scale distinct points (1e-6 << epsilon=1e-9)
    X_tiny = (np.random.default_rng(7).normal(size=(15, 3)) * 1e-6).astype(np.float32)
    for seed_val in range(10):
        _, idx_pp = _init_plus_plus(X_tiny, n_archetypes=5, seed=seed_val, return_indices=True)
        assert len(set(idx_pp)) == 5


@pytest.mark.github_actions
def test_pr44_codex_review_regressions() -> None:
    """Regression coverage for PR #44 review findings: non-canonical CSC/CSR duplicate coordinates, 1e9-shifted Welch t-test & +Inf background isolation, and thin-simplex hull pruning."""
    import scipy.sparse as sp
    from partipy.enrichment import compute_quantile_based_gene_enrichment
    from partipy.paretoti import _prune_interior_points_exact
    from scipy.stats import ttest_ind

    def _make_1d_aa_adata(expr_mtx: np.ndarray | sp.spmatrix) -> anndata.AnnData:
        ad_tmp = anndata.AnnData(expr_mtx)
        x_pca_1d = np.arange(ad_tmp.n_obs, dtype=float)[:, None]
        ad_tmp.obsm["X_pca"] = x_pca_1d
        ad_tmp.uns["AA_config"] = {"obsm_key": "X_pca", "n_dimensions": [0]}
        cfg_tmp = ArchetypeConfig(n_dimensions=(0,), n_archetypes=2, optim_kwargs={})
        ad_tmp.uns["AA_results"] = {cfg_tmp: {"Z": x_pca_1d[[0, -1]]}}
        return ad_tmp

    # C1: Non-canonical CSC and CSR matrices with 2 and 21 duplicate entries on a 20x1 matrix match summed dense without mutating input
    for dup_nnz in (2, 21):
        X_dup_csc = sp.csc_matrix(
            (np.ones(dup_nnz, dtype=np.float64), np.zeros(dup_nnz, dtype=np.int32), np.array([0, dup_nnz])),
            shape=(20, 1),
        )
        X_dup_csr = sp.csr_matrix(
            (
                np.ones(dup_nnz, dtype=np.float64),
                (np.zeros(dup_nnz, dtype=np.int32), np.zeros(dup_nnz, dtype=np.int32)),
            ),
            shape=(20, 1),
        )
        assert not X_dup_csc.has_canonical_format
        orig_csc_nnz = X_dup_csc.nnz
        res_dense = compute_quantile_based_gene_enrichment(_make_1d_aa_adata(X_dup_csc.toarray()), n_bins=2)
        res_csc = compute_quantile_based_gene_enrichment(_make_1d_aa_adata(X_dup_csc), n_bins=2)
        res_csr = compute_quantile_based_gene_enrichment(_make_1d_aa_adata(X_dup_csr), n_bins=2)
        assert X_dup_csc.nnz == orig_csc_nnz and not X_dup_csc.has_canonical_format
        pd.testing.assert_frame_equal(res_csc, res_dense, rtol=1e-12, atol=1e-12)
        pd.testing.assert_frame_equal(res_csr, res_dense, rtol=1e-12, atol=1e-12)

    # H7a: 1e9-shifted Welch t-test matches scipy.stats.ttest_ind in both dense and CSC sparse paths
    x_idx = np.arange(20, dtype=np.float64)
    y_shift = 1e9 + (x_idx % 3) + 0.5 * (x_idx < 10)
    ref_t, ref_p = ttest_ind(y_shift[:10], y_shift[10:], equal_var=False)
    for mtx in (y_shift[:, None], sp.csc_matrix(y_shift[:, None])):
        row = compute_quantile_based_gene_enrichment(_make_1d_aa_adata(mtx), n_bins=2, test="ttest").iloc[0]
        assert float(row["stat"]) == pytest.approx(float(ref_t), rel=1e-6)
        assert float(row["pval"]) == pytest.approx(float(ref_p), rel=1e-6)
        assert not bool(row["enriched"])

    # H7b: +Inf in foreground bin 0 does not poison finite background mean_rest (expected 14.5)
    y_inf = np.arange(20, dtype=np.float64)
    y_inf[0] = np.inf
    for mtx_inf in (np.asfortranarray(y_inf[:, None]), sp.csc_matrix(y_inf[:, None])):
        row_inf = compute_quantile_based_gene_enrichment(_make_1d_aa_adata(mtx_inf), n_bins=2, test="ttest").iloc[0]
        assert float(row_inf["mean_rest"]) == pytest.approx(14.5, rel=1e-12)

    # M6: Near-collinear thin triangle retains opposite-side extreme vertex under conditioned solve guard
    rng64 = np.random.default_rng(64)
    P_thin = (
        np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1e-10], [rng64.uniform(0.1, 0.9), -1e-17]], dtype=np.float64)
        @ np.linalg.qr(rng64.normal(size=(2, 2)))[0]
        * 100.0
    )
    X_thin = np.vstack([P_thin, np.tile(P_thin[:3].mean(axis=0), (508, 1))])
    R_thin = _prune_interior_points_exact(X_thin)
    assert bool((R_thin == P_thin[3]).all(axis=1).any())


@pytest.mark.github_actions
def test_pr46_codex_review_regressions() -> None:
    """Regression coverage for PR #46 review findings: shifted & tiny-scale active_set A/B KKT optimality, relaxed option routing, and Numba thread capping."""
    import numba
    from partipy._threading import _NUMBA_PARALLEL, _capped_threadpool_limits

    # H2 & H3: Shifted Z = [10000, 10001] exact dyadic warm starts & tiny 1e-4 cold/warm A and B solves
    for d_off in (0.0, 10000.0, 16384.0):
        Z_s = np.array([[d_off], [d_off + 1.0]], dtype=np.float32)
        a_g = (np.arange(1, 16, dtype=np.float32)[:, None]) / 16.0
        A_ex = np.c_[1.0 - a_g, a_g]
        X_dy = A_ex @ Z_s
        A_as = _compute_A_active_set(X_dy, Z_s, A_ex.copy())
        np.testing.assert_allclose(A_as, A_ex, atol=1e-6)
        assert float(np.max(np.abs(A_as.astype(np.float64) @ Z_s.astype(np.float64) - X_dy.astype(np.float64)))) == 0.0

    for scale_val in (1.0, 1e-4, 1e-7):
        X_sc = np.array([[0.0], [scale_val]], dtype=np.float32)
        A_ones = np.ones((2, 1), dtype=np.float32)
        B_init_sc = np.array([[1.0, 0.0]], dtype=np.float32)
        B_sc = _compute_B_active_set(X_sc, X_sc, A_ones, B_init_sc)
        np.testing.assert_allclose(B_sc, np.array([[0.5, 0.5]], dtype=np.float32), atol=1e-6)
        A_sc = _compute_A_active_set(X_sc[1:] * np.float32(0.4), X_sc)
        np.testing.assert_allclose(A_sc, np.array([[0.6, 0.4]], dtype=np.float32), atol=1e-6)

    # M7 & H4 on active_set: line_search_max_iter works with delta=0 and delta=0.2, and Huber works with active_set
    X_as_r = np.vstack([np.random.default_rng(42).normal(size=(80, 2)), [0.0, 100.0]]).astype(np.float32)
    m_as_hub = AA(2, weight="huber", optim="AS", max_iter=20).fit(X_as_r)
    assert np.isfinite(m_as_hub.RSS) and float(m_as_hub.W[-1]) < 0.05
    for d_val in (0.0, 0.2):
        m_as_d = AA(2, optim="AS", max_iter=2, line_search_max_iter=5, delta=d_val).fit(X_as_r[:20])
        assert np.isfinite(m_as_d.RSS)

    # M5-Numba: _capped_threadpool_limits caps numba.get_num_threads() and restores on exit
    if _NUMBA_PARALLEL:
        orig_threads = int(numba.get_num_threads())
        try:
            if orig_threads >= 2:
                with _capped_threadpool_limits(1):
                    assert int(numba.get_num_threads()) == 1
                assert int(numba.get_num_threads()) == orig_threads
            else:
                with _capped_threadpool_limits(1):
                    assert int(numba.get_num_threads()) == 1
        finally:
            numba.set_num_threads(orig_threads)


@pytest.mark.github_actions
def test_pcha_scaling_false_and_tiny_default_scaling_regressions() -> None:
    """Regression tests for Round-2 H-1 (PCHA with scaling=False across extreme scales) and L-3 (RMS < 1e-12)."""
    X0, _, _ = pt.simulate_archetypes(n_samples=400, n_archetypes=4, n_dimensions=5, noise_std=0.03, seed=5)
    ref_r2 = pt.AA(n_archetypes=4, optim="projected_gradients", scaling=False, seed=0).fit(X0).varexpl
    assert ref_r2 > 0.95

    for scale in (1e-6, 1e-3, 1e-2, 100.0, 300.0, 1000.0, 1e4):
        m_unscaled = pt.AA(n_archetypes=4, optim="projected_gradients", scaling=False, seed=0).fit(X0 * scale)
        assert m_unscaled.varexpl > ref_r2 - 0.03, f"scaling=False failed at scale={scale}: R2={m_unscaled.varexpl}"

    m_relaxed = pt.AA(n_archetypes=4, optim="projected_gradients", delta=0.1, scaling=False, seed=0).fit(X0 * 1000.0)
    assert m_relaxed.varexpl > ref_r2 - 0.03

    for tiny_scale in (1e-14, 1e-13, 1e-10):
        for opt_alg in ("projected_gradients", "regularized_nnls", "active_set"):
            m_tiny = pt.AA(n_archetypes=4, optim=opt_alg, seed=0).fit(X0 * tiny_scale)
            assert m_tiny.varexpl > ref_r2 - 0.03


@pytest.mark.github_actions
def test_compute_archetypes_ranks_robust_restarts_by_robust_loss() -> None:
    """Regression test for Round-2 L-2: robust multi-restart selection uses final M-estimator loss, not raw varexpl."""
    rng = np.random.default_rng(12)
    X_clean, _, _ = pt.simulate_archetypes(n_samples=240, n_archetypes=4, n_dimensions=3, noise_std=0.03, seed=12)
    outliers = rng.normal(size=(24, 3))
    outliers = outliers / np.linalg.norm(outliers, axis=1, keepdims=True) * rng.uniform(8.0, 35.0, size=(24, 1))
    X = np.vstack([X_clean, outliers]).astype(np.float32)

    adata = anndata.AnnData(X=np.zeros((X.shape[0], 3), dtype=np.float32))
    adata.obsm["X_pca"] = X
    pt.set_obsm(adata, "X_pca", 3)

    pt.compute_archetypes(adata, n_archetypes=4, weight="bisquare", init="uniform", n_restarts=5, seed=12, n_jobs=1)
    chosen = pt.get_aa_result(adata, n_archetypes=4)

    seeds = [int(s) for s in np.random.default_rng(12).choice(a=int(1e9), size=5, replace=False)]
    losses = [
        float(pt.AA(n_archetypes=4, weight="bisquare", init="uniform", seed=s).fit(X).RSS_trace[-1]) for s in seeds
    ]
    assert float(chosen["RSS"][-1]) == pytest.approx(min(losses), rel=1e-6)


@pytest.mark.github_actions
def test_v031_audit_regressions_distant_cell_int_pca_nnls_scale_and_tiny_varexpl() -> None:
    """Regression coverage for post-v0.3.0 audit items N-1, N-2, N-3, and N-4."""
    import scipy.sparse as sp

    # N-1: One very distant cell (60x, 95x, 160x typical cell radius) must not stall PCHA A step
    rng = np.random.default_rng(7)
    X_bulk, _, _ = pt.simulate_archetypes(n_samples=999, n_archetypes=5, n_dimensions=10, noise_std=0.15, seed=7)
    bulk_centered = X_bulk - X_bulk.mean(axis=0, keepdims=True)
    bulk_tss = float(np.sum(bulk_centered * bulk_centered))
    typical_radius = float(np.median(np.linalg.norm(bulk_centered, axis=1)))
    for mult in (60.0, 95.0, 160.0):
        far_dir = rng.normal(size=(1, 10))
        far_dir /= np.linalg.norm(far_dir)
        X_far = np.vstack([X_bulk, far_dir * (mult * typical_radius)]).astype(np.float32)
        adata_far = anndata.AnnData(X=np.zeros((1000, 2), dtype=np.float32))
        adata_far.obsm["X_pca"] = X_far
        pt.set_obsm(adata_far, "X_pca", 10)
        A_far, _, Z_far, _, _ = pt.compute_archetypes(
            adata_far, n_archetypes=5, n_restarts=5, seed=7, n_jobs=1, return_result=True, archetypes_only=False
        )
        bulk_res = X_bulk - (A_far[:999].astype(np.float64) @ Z_far.astype(np.float64))
        unexplained_bulk_share = float(np.sum(bulk_res * bulk_res)) / bulk_tss
        assert unexplained_bulk_share < 0.30, f"Distant cell {mult}x broke PCHA (K=5): {unexplained_bulk_share}"
        A_far6, _, Z_far6, _, _ = pt.compute_archetypes(
            adata_far, n_archetypes=6, n_restarts=5, seed=7, n_jobs=1, return_result=True, archetypes_only=False
        )
        bulk_res6 = X_bulk - (A_far6[:999].astype(np.float64) @ Z_far6.astype(np.float64))
        unexplained_bulk_share6 = float(np.sum(bulk_res6 * bulk_res6)) / bulk_tss
        assert unexplained_bulk_share6 < 0.18, f"Distant cell {mult}x broke PCHA (K=6): {unexplained_bulk_share6}"

    # N-2: compute_shuffled_pca handles integer count matrices (dense and sparse) without UFuncTypeError
    X_counts = rng.poisson(lam=3.0, size=(80, 12)).astype(np.int32)
    for mtx in (X_counts, sp.csr_matrix(X_counts)):
        ad_cnt = anndata.AnnData(X=mtx)
        df_pca = pt.compute_shuffled_pca(ad_cnt, n_components=4, n_shuffle=3, seed=0, save_to_anndata=False, n_jobs=1)
        assert df_pca is not None and len(df_pca) == 4 and not df_pca["variance_unshuffled"].isna().any()

    # N-3 & M4: regularized_nnls stays simplex-feasible across extreme scales, 1e6 uncentered offsets, and 1e4x distant outlier cells
    X_nnls, _, _ = pt.simulate_archetypes(n_samples=60, n_archetypes=3, n_dimensions=4, noise_std=0.03, seed=11)
    ref_nnls = pt.AA(n_archetypes=3, optim="regularized_nnls", scaling=False, max_iter=30, seed=0).fit(X_nnls)
    for scale in (1e-6, 1e5, 1e7):
        m_nnls = pt.AA(n_archetypes=3, optim="regularized_nnls", scaling=False, max_iter=30, seed=0).fit(X_nnls * scale)
        assert m_nnls.varexpl == pytest.approx(ref_nnls.varexpl, abs=1e-3)
        np.testing.assert_allclose(m_nnls.A.sum(axis=1), 1.0, atol=1e-6)
        np.testing.assert_allclose(m_nnls.B.sum(axis=1), 1.0, atol=1e-6)

    X_nnls_off = X_nnls + 1e6
    m_nnls_off = pt.AA(
        n_archetypes=3, optim="regularized_nnls", centering=False, scaling=True, max_iter=30, seed=0
    ).fit(X_nnls_off)
    assert m_nnls_off.varexpl > 0.95
    np.testing.assert_allclose(m_nnls_off.A.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(m_nnls_off.B.sum(axis=1), 1.0, atol=1e-6)

    X_nnls_out = np.vstack([X_nnls * 0.02, np.full((1, 4), 200.0, dtype=np.float64)])
    m_nnls_rob = pt.AA(
        n_archetypes=3, optim="regularized_nnls", weight="huber", scaling=False, max_iter=25, seed=0
    ).fit(X_nnls_out)
    np.testing.assert_allclose(m_nnls_rob.A.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(m_nnls_rob.B.sum(axis=1), 1.0, atol=1e-6)

    # N-4 & M5: Tiny float64 data at 1e-14 fits AND transforms accurately across solvers (including frank_wolfe)
    X_tiny = X_nnls.astype(np.float64) * 1e-14
    m_tiny_unfit = pt.AA(n_archetypes=3, init="uniform", max_iter=0, seed=1).fit(X_tiny)
    m_tiny_fit = pt.AA(n_archetypes=3, optim="projected_gradients", seed=1).fit(X_tiny)
    assert m_tiny_unfit.varexpl < 0.85
    assert m_tiny_fit.varexpl > 0.95
    for opt_tiny in ("projected_gradients", "frank_wolfe", "active_set", "regularized_nnls"):
        m_t = pt.AA(n_archetypes=3, optim=opt_tiny, seed=1).fit(X_tiny)
        A_t_q = m_t.transform(X_tiny)
        tss_t = float(np.sum((X_tiny - X_tiny.mean(axis=0, keepdims=True)) ** 2))
        rss_t = float(np.sum((X_tiny - A_t_q.astype(np.float64) @ m_t.Z.astype(np.float64)) ** 2))
        assert (1.0 - rss_t / tss_t) > 0.95
        # Extreme query distance (> 1e39 * archetype spread) must not overflow float32 or lose vertex assignment in AA.transform
        z_cent = m_t.Z.mean(axis=0, keepdims=True)
        for k_idx in range(3):
            q_far = z_cent + (m_t.Z[k_idx : k_idx + 1] - z_cent) * 1e42
            A_far = m_t.transform(q_far)
            assert np.all(np.isfinite(A_far)) and float(A_far.min()) >= 0.0
            np.testing.assert_allclose(A_far.sum(axis=1), 1.0, atol=1e-6)
            assert float(A_far[0, k_idx]) > 0.99


@pytest.mark.github_actions
def test_v031_zero_alloc_sufficient_stats_parity() -> None:
    """Verify L2-blocked float64 sufficient statistics, row-major x_var, sparse BX, and O(K^2 D) RSS match dense float64 references."""
    from partipy.optim import (
        _center_XZ_stats_for_simplex_A,
        _centered_mean_sq_f64,
        _compute_B_sufficient_stats_f64,
        _eval_rss_from_b_stats,
        _matmul_BX_f32,
    )

    rng = np.random.default_rng(2026)
    for n_rows in (17, 4096, 9001):
        X_base = rng.standard_normal((n_rows, 11)).astype(np.float32)
        # Include large 1e6 coordinate offset to verify zero catastrophic cancellation in L2-blocked centering
        offset = np.linspace(1e6, -1e6, 11, dtype=np.float64)
        X64_off = X_base.astype(np.float64) + offset[None, :]
        Z64_off = rng.standard_normal((5, 11)) + offset[None, :]

        xzt, zzt, nx_sq = _center_XZ_stats_for_simplex_A(X64_off, Z64_off)
        zm = Z64_off.mean(axis=0, keepdims=True)
        xc_ref = X64_off - zm
        zc_ref = Z64_off - zm
        np.testing.assert_allclose(xzt, xc_ref @ zc_ref.T, rtol=1e-9, atol=1e-8)
        np.testing.assert_allclose(zzt, zc_ref @ zc_ref.T, rtol=1e-9, atol=1e-8)
        assert float(nx_sq) == pytest.approx(float(np.sum(xc_ref * xc_ref)), rel=1e-11)

        A = rng.dirichlet(np.ones(5), size=n_rows).astype(np.float32)
        alpha = np.linspace(0.85, 1.15, 5, dtype=np.float32)
        ata, atx, nwx = _compute_B_sufficient_stats_f64(A, X_base, alpha=alpha)
        eff_a64 = A.astype(np.float64) * alpha.astype(np.float64)[None, :]
        x64 = X_base.astype(np.float64)
        np.testing.assert_allclose(ata, eff_a64.T @ eff_a64, rtol=1e-13, atol=1e-11)
        np.testing.assert_allclose(atx, eff_a64.T @ x64, rtol=1e-12, atol=1e-10)
        assert float(nwx) == pytest.approx(float(np.sum(x64 * x64)), rel=1e-13)

        # Cached norm_wx_sq path
        ata2, atx2, nwx2 = _compute_B_sufficient_stats_f64(A, X_base, precomputed_norm_wx_sq=nwx)
        assert float(nwx2) == float(nwx)
        np.testing.assert_allclose(ata2, A.astype(np.float64).T @ A.astype(np.float64), rtol=1e-13, atol=1e-11)

        # Row-major _centered_mean_sq_f64
        ref_var = float(np.mean((x64 - x64.mean(axis=0, keepdims=True)) ** 2))
        assert float(_centered_mean_sq_f64(X_base)) == pytest.approx(ref_var, rel=1e-13)

        # Sparse/dense _matmul_BX_f32 and _eval_rss_from_b_stats
        B = np.zeros((5, n_rows), dtype=np.float32)
        for k in range(5):
            idx = rng.choice(n_rows, size=min(8, n_rows), replace=False)
            B[k, idx] = rng.dirichlet(np.ones(len(idx))).astype(np.float32)
        Z32 = _matmul_BX_f32(B, X_base, alpha=alpha)
        Z_ref = ((alpha[:, None].astype(np.float64) * B.astype(np.float64)) @ x64).astype(np.float32)
        np.testing.assert_allclose(Z32, Z_ref, rtol=1e-6, atol=1e-6)

        rss_fast = _eval_rss_from_b_stats(Z32, X_base, A, (ata2, atx2, nwx2))
        rss_ref = float(_compute_RSS_AZ(X_base, A, Z32))
        assert rss_fast == pytest.approx(rss_ref, rel=1e-5)

    # Exact zero-RSS fallback on noiseless simplex
    Z_ex = np.eye(3, dtype=np.float32)
    A_ex = np.array([[1.0, 0.0, 0.0], [0.25, 0.75, 0.0], [0.0, 0.5, 0.5]], dtype=np.float32)
    X_ex = A_ex @ Z_ex
    b_st_ex = _compute_B_sufficient_stats_f64(A_ex, X_ex)
    assert _eval_rss_from_b_stats(Z_ex, X_ex, A_ex, b_st_ex) == 0.0


@pytest.mark.github_actions
def test_v031_parallel_pcha_parity_transform_cap_and_multithread_safety() -> None:
    """Verify parallel PCHA A & B kernels match serial kernels closely, deterministic across thread counts, and safe across Python threads."""
    from concurrent.futures import ThreadPoolExecutor

    import numba
    from partipy._threading import _NUMBA_PARALLEL, _can_use_numba_parallel, _capped_threadpool_limits
    from partipy.optim import (
        _center_XZ_stats_for_simplex_A,
        _centered_mean_sq_f64,
        _compute_A_projected_gradients_jit,
        _compute_A_projected_gradients_parallel_jit,
        _compute_B_projected_gradients_core_jit,
        _compute_B_projected_gradients_parallel_jit,
        _compute_B_sufficient_stats_f64,
    )

    X, _, _ = pt.simulate_archetypes(n_samples=9_000, n_archetypes=5, n_dimensions=8, noise_std=0.05, seed=21)
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    A0 = _init_A(9_000, 5, seed=21)
    Z0 = np.ascontiguousarray(X32[:5], dtype=np.float32)
    B0 = np.zeros((5, 9_000), dtype=np.float32)
    for k in range(5):
        B0[k, k] = 1.0

    XZT64, ZZT64, norm_X_sq = _center_XZ_stats_for_simplex_A(X32, Z0)
    with _capped_threadpool_limits(2):
        A_ser = _compute_A_projected_gradients_jit(
            XZT64, ZZT64, norm_X_sq, A0, np.int32(30), np.int32(20), np.float32(0.0), np.float32(1e-4)
        )
        A_par2 = _compute_A_projected_gradients_parallel_jit(
            XZT64, ZZT64, norm_X_sq, A0, np.int32(30), np.int32(20), np.float32(0.0), np.float32(1e-4)
        )
    with _capped_threadpool_limits(4):
        A_par4 = _compute_A_projected_gradients_parallel_jit(
            XZT64, ZZT64, norm_X_sq, A0, np.int32(30), np.int32(20), np.float32(0.0), np.float32(1e-4)
        )
    np.testing.assert_allclose(A_par2, A_par4, rtol=1e-6, atol=1e-6)
    rss_a_ser = float(_compute_RSS_AZ(X32, A_ser, Z0))
    rss_a_par = float(_compute_RSS_AZ(X32, A_par4, Z0))
    assert rss_a_par == pytest.approx(rss_a_ser, rel=1e-5)

    AT_A64, AT_WX64, norm_WX_sq = _compute_B_sufficient_stats_f64(A_ser, X32)
    x_var = _centered_mean_sq_f64(X32)
    obs_nd = np.float32(X32.size)
    with _capped_threadpool_limits(4):
        B_ser = _compute_B_projected_gradients_core_jit(
            X32,
            x_var,
            AT_A64,
            AT_WX64,
            norm_WX_sq,
            obs_nd,
            B0,
            np.int32(25),
            np.int32(20),
            np.float32(1e-35),
            np.float32(0.0),
            np.float32(1e-4),
        )
        B_par = _compute_B_projected_gradients_parallel_jit(
            X32,
            x_var,
            AT_A64,
            AT_WX64,
            norm_WX_sq,
            obs_nd,
            B0,
            np.int32(25),
            np.int32(20),
            np.float32(1e-35),
            np.float32(0.0),
            np.float32(1e-4),
        )
    np.testing.assert_allclose(B_par.sum(axis=1), 1.0, atol=1e-5)
    assert float(B_par.min()) >= 0.0
    rss_b_ser = float(_compute_RSS_AZ(X32, A_ser, B_ser @ X32))
    rss_b_par = float(_compute_RSS_AZ(X32, A_ser, B_par @ X32))
    assert rss_b_par == pytest.approx(rss_b_ser, rel=1e-4)

    # Gate checks: below threshold or 1 thread -> False
    with _capped_threadpool_limits(1):
        assert not _can_use_numba_parallel(20_000, min_work=8192)
    with _capped_threadpool_limits(4):
        assert not _can_use_numba_parallel(4_000, min_work=8192)
        if _NUMBA_PARALLEL and int(numba.get_num_threads()) > 1:
            assert _can_use_numba_parallel(9_000, min_work=8192)

    # Medium #4: Exact thread-count (1 vs 2 vs 4) and n_jobs (1 vs 2) determinism for PCHA at N >= 8,192
    with _capped_threadpool_limits(1):
        m_t1 = pt.AA(n_archetypes=4, optim="projected_gradients", max_iter=35, seed=0).fit(X32)
    with _capped_threadpool_limits(2):
        m_t2 = pt.AA(n_archetypes=4, optim="projected_gradients", max_iter=35, seed=0).fit(X32)
    with _capped_threadpool_limits(4):
        m_t4 = pt.AA(n_archetypes=4, optim="projected_gradients", max_iter=35, seed=0).fit(X32)
    np.testing.assert_array_equal(m_t1.Z, m_t2.Z)
    np.testing.assert_array_equal(m_t1.Z, m_t4.Z)
    assert m_t1.varexpl == m_t4.varexpl

    ad_9k = anndata.AnnData(X=X32)
    ad_9k.obsm["X_pca"] = X32
    pt.set_obsm(ad_9k, obsm_key="X_pca", n_dimensions=8)
    pt.compute_archetypes(ad_9k, n_archetypes=4, n_restarts=2, max_iter=25, seed=42, n_jobs=1)
    z_nj1 = pt.get_aa_result(ad_9k, n_archetypes=4)["Z"].copy()
    pt.compute_archetypes(
        ad_9k,
        n_archetypes=4,
        n_restarts=2,
        max_iter=25,
        seed=42,
        n_jobs=2,
        force_recompute=True,
    )
    z_nj2 = pt.get_aa_result(ad_9k, n_archetypes=4)["Z"].copy()
    np.testing.assert_array_equal(z_nj1, z_nj2)

    # Concurrent multi-thread AA.fit & AA.transform across Python ThreadPoolExecutor workers
    def _worker_fit_transform(seed_i: int) -> float:
        m = pt.AA(n_archetypes=4, optim="projected_gradients", max_iter=25, seed=seed_i).fit(X32)
        A_q = m.transform(X32[:500])
        np.testing.assert_allclose(A_q.sum(axis=1), 1.0, atol=1e-5)
        return float(m.varexpl)

    with ThreadPoolExecutor(max_workers=3) as pool:
        ves = list(pool.map(_worker_fit_transform, [0, 1, 2]))
    assert all(ve > 0.85 for ve in ves)

    # Ensure serial and parallel @jit(cache=True) dispatchers never share the same .nbi disk cache index
    from partipy.optim import (
        _compute_A_active_set_jit,
        _compute_A_active_set_serial_jit,
        _project_grad_A_inplace,
        _project_grad_A_inplace_parallel,
        _step_and_normalize_rows_into,
        _step_and_normalize_rows_into_parallel,
    )

    pcha_as_pairs: tuple[tuple[object, object], ...] = (
        (_step_and_normalize_rows_into, _step_and_normalize_rows_into_parallel),
        (_project_grad_A_inplace, _project_grad_A_inplace_parallel),
        (_compute_A_active_set_serial_jit, _compute_A_active_set_jit),
    )
    for ser_fn, par_fn in pcha_as_pairs:
        assert ser_fn._cache._cache_file._index_name != par_fn._cache._cache_file._index_name  # type: ignore[attr-defined]
        assert not ser_fn.targetoptions.get("parallel", False)  # type: ignore[attr-defined]
        assert par_fn.targetoptions.get("parallel", False) == _NUMBA_PARALLEL  # type: ignore[attr-defined]

    # M1: Outer user threadpool_limits(limits=1) is honored, AND fresh-process small fit never leaks lowered OpenMP limits
    import os
    import subprocess
    import sys

    from threadpoolctl import threadpool_info, threadpool_limits

    if threadpool_info():
        with threadpool_limits(limits=1):
            with _capped_threadpool_limits(4):
                assert not _NUMBA_PARALLEL or int(numba.get_num_threads()) == 1
                assert not _can_use_numba_parallel(20_000, min_work=8192)

    fresh_m1_probe = (
        "import numba, numpy as np, partipy as pt\n"
        "from threadpoolctl import threadpool_info\n"
        "nb0 = int(numba.get_num_threads())\n"
        "blas0 = [(i.get('filepath'), int(i.get('num_threads', 1))) for i in threadpool_info()]\n"
        "X = np.random.default_rng(0).normal(size=(9000, 5)).astype('f4')\n"
        "pt.AA(3, max_iter=20).fit(X)\n"
        "nb1 = int(numba.get_num_threads())\n"
        "blas1 = [(i.get('filepath'), int(i.get('num_threads', 1))) for i in threadpool_info()]\n"
        "assert nb1 == nb0, f'Numba leaked: {nb0} -> {nb1}'\n"
        "assert blas1 == blas0, f'BLAS/OpenMP leaked: {blas0} -> {blas1}'\n"
    )
    assert subprocess.run([sys.executable, "-c", fresh_m1_probe], timeout=30, check=False).returncode == 0

    # M2: Overlapping concurrent _capped_threadpool_limits never skip per-thread Numba caps or leak on either thread
    import threading
    import time

    base_nb = int(numba.get_num_threads())
    base_blas = [int(info.get("num_threads", 1)) for info in threadpool_info()]
    for c_pair in ((2, 2), (2, 4)):
        for _ in range(5):
            b_enter = threading.Barrier(2)
            b_stagger = threading.Event()

            def _cap_worker(
                idx: int,
                c_lim: int,
                be: threading.Barrier = b_enter,
                ev: threading.Event = b_stagger,
            ) -> tuple[int, int, int]:
                w_base = int(numba.get_num_threads())
                expected_in = min(w_base, c_lim) if _NUMBA_PARALLEL else w_base
                with _capped_threadpool_limits(c_lim):
                    w_inside = int(numba.get_num_threads())
                    be.wait(timeout=5.0)
                    if idx == 1:
                        ev.wait(timeout=5.0)
                w_after = int(numba.get_num_threads())
                if idx == 0:
                    ev.set()
                assert w_inside == expected_in
                assert w_after == w_base
                return w_base, w_inside, w_after

            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_cap_worker, 0, c_pair[0])
                f2 = pool.submit(_cap_worker, 1, c_pair[1])
                f1.result()
                f2.result()
            assert int(numba.get_num_threads()) == base_nb
            assert [int(info.get("num_threads", 1)) for info in threadpool_info()] == base_blas

    # M3: Small-query AA.transform skips threadpool_info() overhead (< 1.0 ms median on N=1)
    m_fast_t = pt.AA(n_archetypes=4, optim="projected_gradients", max_iter=20, seed=0).fit(X32[:500])
    _ = m_fast_t.transform(X32[:1])
    t_samples = []
    for _ in range(15):
        t0 = time.perf_counter()
        _ = m_fast_t.transform(X32[:1])
        t_samples.append(time.perf_counter() - t0)
    assert float(np.median(t_samples)) < 1.0e-3

    # H1 & H2: POSIX os.fork() child after parallel parent AA.fit does not hang or crash (including D=1 at N=60,000 and hull pruning)
    if hasattr(os, "fork"):
        fork_probe = (
            "import os, numpy as np, partipy as pt\n"
            "from partipy.paretoti import _prune_interior_points_exact\n"
            "X = np.random.default_rng(0).normal(size=(9000, 6)).astype('f4')\n"
            "X1d = np.random.default_rng(0).normal(size=(60000, 1)).astype('f4')\n"
            "pt.AA(3, optim='projected_gradients', max_iter=20).fit(X)\n"
            "pt.AA(3, optim='active_set', max_iter=20).fit(X)\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    m1 = pt.AA(3, optim='projected_gradients', max_iter=20).fit(X)\n"
            "    m2 = pt.AA(3, optim='active_set', max_iter=20).fit(X)\n"
            "    m1d_p = pt.AA(2, optim='projected_gradients', max_iter=3).fit(X1d)\n"
            "    m1d_f = pt.AA(2, optim='frank_wolfe', max_iter=3).fit(X1d)\n"
            "    m1d_a = pt.AA(2, optim='active_set', max_iter=3).fit(X1d)\n"
            "    pr = _prune_interior_points_exact(X[:1000, :3].astype('f8'))\n"
            "    ok = all(np.isfinite(m.RSS) for m in (m1, m2, m1d_p, m1d_f, m1d_a)) and pr.shape[0] > 0\n"
            "    os._exit(0 if ok else 2)\n"
            "_, st = os.waitpid(pid, 0)\n"
            "raise SystemExit(0 if (os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0) else 1)\n"
        )
        proc = subprocess.run([sys.executable, "-c", fork_probe], timeout=45, check=False)
        assert proc.returncode == 0


@pytest.mark.github_actions
def test_v031_real_data_stress_regressions() -> None:
    """Regression coverage for real-data stress-test findings: randomized SVD seeding in compute_shuffled_pca, post-mask_var dimension check, and zero-edge nodes in plot_weighted_network."""
    import matplotlib.pyplot as plt
    from partipy.crosstalk import get_archetype_crosstalk, get_specific_genes_per_archetype, plot_weighted_network

    # 1. compute_shuffled_pca is deterministic on >500-dim matrices where sklearn.PCA defaults to svd_solver="randomized"
    rng = np.random.default_rng(101)
    X_big = rng.standard_normal((700, 600)).astype(np.float32)
    ad_big = anndata.AnnData(X=X_big)
    ad_big.var["hvg_tiny"] = [idx < 5 for idx in range(600)]

    df_run1 = pt.compute_shuffled_pca(ad_big, n_components=12, n_shuffle=4, seed=42, save_to_anndata=False, n_jobs=1)
    df_run2 = pt.compute_shuffled_pca(ad_big, n_components=12, n_shuffle=4, seed=42, save_to_anndata=False, n_jobs=1)
    df_par = pt.compute_shuffled_pca(ad_big, n_components=12, n_shuffle=4, seed=42, save_to_anndata=False, n_jobs=2)
    assert df_run1 is not None and df_run2 is not None and df_par is not None
    np.testing.assert_allclose(df_run1["variance_unshuffled"], df_run2["variance_unshuffled"], rtol=1e-6)
    np.testing.assert_allclose(df_run1["variance_shuffled_mean"], df_run2["variance_shuffled_mean"], rtol=1e-6)
    np.testing.assert_allclose(df_run1["variance_shuffled_mean"], df_par["variance_shuffled_mean"], rtol=1e-5)

    # 2. Post-mask_var n_components validation raises clear ValueError when mask selects fewer genes than n_components
    with pytest.raises(ValueError, match="n_components"):
        pt.compute_shuffled_pca(ad_big, mask_var="hvg_tiny", n_components=10, n_shuffle=2, save_to_anndata=False)

    # 3. plot_weighted_network retains all K archetype nodes even when one or all archetypes have 0 edges > threshold
    expr_df = pd.DataFrame(
        [[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 2.0]],
        columns=["L1", "R1", "G3", "G4"],
    )
    spec_genes = get_specific_genes_per_archetype(expr_df, min_score=0.5)
    ct_partial = get_archetype_crosstalk(spec_genes, pd.DataFrame({"ligand": ["L1"], "receptor": ["R1"]}))
    fig_partial = plot_weighted_network(spec_genes, ct_partial, return_fig=True, show=False)
    assert fig_partial is not None
    # All 4 archetype labels ("0", "1", "2", "3") are drawn in the axes text elements
    drawn_labels = {t.get_text() for t in fig_partial.axes[0].texts}
    assert {"0", "1", "2", "3"}.issubset(drawn_labels)
    plt.close(fig_partial)

    fig_zero = plot_weighted_network(spec_genes, ct_partial, threshold=10.0, return_fig=True, show=False)
    assert fig_zero is not None
    assert {"0", "1", "2", "3"}.issubset({t.get_text() for t in fig_zero.axes[0].texts})
    plt.close(fig_zero)

    # Non-0..K-1 archetype keys ({1, 2, 3} and string labels) work without IndexError
    expr_named = expr_df.copy()
    expr_named.index = pd.Index(["Arch1", "Arch2", "Arch3", "Arch4"])
    sg_named = get_specific_genes_per_archetype(expr_named, min_score=0.5)
    ct_named = get_archetype_crosstalk(sg_named, pd.DataFrame({"ligand": ["L1"], "receptor": ["R1"]}))
    fig_named = plot_weighted_network(sg_named, ct_named, return_fig=True, show=False)
    assert fig_named is not None
    assert {"Arch1", "Arch2", "Arch3", "Arch4"}.issubset({t.get_text() for t in fig_named.axes[0].texts})
    plt.close(fig_named)

    # seed=None, seed >= 2**32, and explicit RandomState instance in pca_kwargs work identically across n_jobs
    df_none = pt.compute_shuffled_pca(ad_big[:120, :80], n_components=5, n_shuffle=2, seed=None, save_to_anndata=False)
    assert df_none is not None
    df_hi1 = pt.compute_shuffled_pca(
        ad_big, n_components=8, n_shuffle=3, seed=2**40 + 7, save_to_anndata=False, n_jobs=1
    )
    df_hi2 = pt.compute_shuffled_pca(
        ad_big, n_components=8, n_shuffle=3, seed=2**40 + 7, save_to_anndata=False, n_jobs=2
    )
    assert df_hi1 is not None and df_hi2 is not None
    np.testing.assert_allclose(df_hi1["variance_shuffled_mean"], df_hi2["variance_shuffled_mean"], rtol=1e-5)

    df_rs1 = pt.compute_shuffled_pca(
        ad_big,
        n_components=8,
        n_shuffle=3,
        seed=11,
        save_to_anndata=False,
        n_jobs=1,
        random_state=np.random.RandomState(9),
    )
    df_rs2 = pt.compute_shuffled_pca(
        ad_big,
        n_components=8,
        n_shuffle=3,
        seed=11,
        save_to_anndata=False,
        n_jobs=2,
        random_state=np.random.RandomState(9),
    )
    assert df_rs1 is not None and df_rs2 is not None
    np.testing.assert_allclose(df_rs1["variance_shuffled_mean"], df_rs2["variance_shuffled_mean"], rtol=1e-5)


@pytest.mark.github_actions
def test_v031_fast_frank_wolfe_and_active_set_parity() -> None:
    """Verify PR #51 fast Frank-Wolfe and two-level zero-Xc64 Active-Set kernels across cache, parallel, dense-B, offset, outlier, degenerate, and fork cases."""
    import os
    import subprocess
    import sys

    from partipy._threading import _NUMBA_PARALLEL, _capped_threadpool_limits
    from partipy.optim import (
        _center_XZ_stats_for_simplex_A,
        _compute_A_frank_wolfe_parallel_jit,
        _compute_A_frank_wolfe_serial_jit,
        _tiled_argmin_X_MT_parallel,
        _tiled_argmin_X_MT_serial,
    )

    # 1. Numba .nbi disk-cache index isolation for new FW serial/parallel @jit(cache=True) dispatchers
    fw_pairs: tuple[tuple[object, object], ...] = (
        (_compute_A_frank_wolfe_serial_jit, _compute_A_frank_wolfe_parallel_jit),
        (_tiled_argmin_X_MT_serial, _tiled_argmin_X_MT_parallel),
    )
    for ser_fn, par_fn in fw_pairs:
        assert ser_fn._cache._cache_file._index_name != par_fn._cache._cache_file._index_name  # type: ignore[attr-defined]
        assert not ser_fn.targetoptions.get("parallel", False)  # type: ignore[attr-defined]
        assert par_fn.targetoptions.get("parallel", False) == _NUMBA_PARALLEL  # type: ignore[attr-defined]

    # 2. Tiled argmin serial vs parallel exact index parity across 4096-tile boundaries
    rng = np.random.default_rng(51)
    MT_probe = rng.standard_normal((12, 6)).astype(np.float32)
    for n_probe in (1, 4095, 4096, 4097, 9001):
        X_probe = rng.standard_normal((n_probe, 12)).astype(np.float32)
        out_ser = np.empty(6, dtype=np.int64)
        out_par = np.empty(6, dtype=np.int64)
        _tiled_argmin_X_MT_serial(X_probe, MT_probe, out_ser)
        with _capped_threadpool_limits(4):
            _tiled_argmin_X_MT_parallel(X_probe, MT_probe, out_par)
        ref_argmins = np.argmin(X_probe.astype(np.float64) @ MT_probe.astype(np.float64), axis=0)
        np.testing.assert_array_equal(out_ser, out_par)
        np.testing.assert_array_equal(out_ser, ref_argmins)

    # 3. Parallel-size FW-A & full FW/AS 1-thread vs 4-thread parity (N=9,000, D=10, K=5)
    X9k, _, _ = pt.simulate_archetypes(n_samples=9_000, n_archetypes=5, n_dimensions=10, noise_std=0.05, seed=51)
    X9k32 = np.ascontiguousarray(X9k, dtype=np.float32)
    A9k0 = _init_A(9_000, 5, seed=51)
    Z9k0 = np.ascontiguousarray(X9k32[:5], dtype=np.float32)
    XZT64, ZZT64, _ = _center_XZ_stats_for_simplex_A(X9k32, Z9k0)
    A_fw_ser = _compute_A_frank_wolfe_serial_jit(XZT64, ZZT64, A9k0, np.int32(60), np.float32(1e-4))
    with _capped_threadpool_limits(4):
        A_fw_par = _compute_A_frank_wolfe_parallel_jit(XZT64, ZZT64, A9k0, np.int32(60), np.float32(1e-4))
    np.testing.assert_allclose(A_fw_ser, A_fw_par, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(A_fw_par.sum(axis=1), 1.0, atol=1e-6)
    assert float(A_fw_par.min()) >= 0.0

    for opt_name in ("frank_wolfe", "active_set"):
        with _capped_threadpool_limits(1):
            m_1t = pt.AA(n_archetypes=5, optim=opt_name, max_iter=40, seed=51).fit(X9k32)
        with _capped_threadpool_limits(4):
            m_4t = pt.AA(n_archetypes=5, optim=opt_name, max_iter=40, seed=51).fit(X9k32)
        assert m_4t.varexpl == pytest.approx(m_1t.varexpl, abs=1e-4)
        np.testing.assert_allclose(m_4t.A.sum(axis=1), 1.0, atol=1e-6)
        np.testing.assert_allclose(m_4t.B.sum(axis=1), 1.0, atol=1e-6)
        assert float(m_4t.A.min()) >= 0.0 and float(m_4t.B.min()) >= 0.0

    # 4. Dense initial B (nnz = 400 > 256, including zero-weight archetype row and already-optimal centroid row)
    X400, _, _ = pt.simulate_archetypes(n_samples=400, n_archetypes=4, n_dimensions=6, noise_std=0.04, seed=9)
    X400_32 = np.ascontiguousarray(X400, dtype=np.float32)
    B_dense = np.full((4, 400), 1.0 / 400.0, dtype=np.float32)
    A_deg = np.zeros((400, 4), dtype=np.float32)
    A_deg[:, 0] = 0.6
    A_deg[:, 1] = 0.4  # archetypes 2 and 3 have AT_A[k, k] == 0; optimal Z[0], Z[1] when X is centered depends on data
    for b_fn in (_compute_B_frank_wolfe, _compute_B_active_set):
        rss_before = float(_compute_RSS_AZ(X400_32, A_deg, B_dense @ X400_32))
        B_after = b_fn(X=X400_32, WX=X400_32, A=A_deg, B=B_dense)
        rss_after = float(_compute_RSS_AZ(X400_32, A_deg, B_after @ X400_32))
        assert rss_after <= rss_before + 1e-5
        np.testing.assert_allclose(B_after.sum(axis=1), 1.0, atol=1e-6)
        assert float(B_after.min()) >= 0.0
    # In active_set, unused dense rows (k=2, 3 where AT_A[k, k] == 0) must remain intact without truncation
    B_as_after = _compute_B_active_set(X=X400_32, WX=X400_32, A=A_deg, B=B_dense)
    np.testing.assert_allclose(B_as_after[2], B_dense[2], atol=1e-7)
    np.testing.assert_allclose(B_as_after[3], B_dense[3], atol=1e-7)

    # 5. Uncentered 1e6 coordinate offset (triggers exact float64 centered pricing fallback in AS-B) & distant outlier cell
    X_off64 = X400.astype(np.float64) + 1e6
    X_off_small32 = (X400 + 500.0).astype(np.float32)
    for opt_off in ("frank_wolfe", "active_set"):
        m_off_sc = pt.AA(n_archetypes=4, optim=opt_off, centering=False, scaling=True, max_iter=50, seed=0).fit(
            X_off_small32
        )
        assert m_off_sc.varexpl > 0.94
        m_off_c = pt.AA(n_archetypes=4, optim=opt_off, centering=True, scaling=True, max_iter=50, seed=0).fit(X_off64)
        assert m_off_c.varexpl > 0.94
        B_off_direct = _compute_B_active_set(
            X=X_off_small32,
            WX=X_off_small32,
            A=_init_A(400, 4, seed=0),
            B=B_dense,
        )
        np.testing.assert_allclose(B_off_direct.sum(axis=1), 1.0, atol=1e-6)

    # Distant cell (1e6 radius) warm-started on suboptimal 2-vertex edge in _compute_A_active_set must NOT falsely short-circuit
    Z_tri = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    X_far_pt = np.array([[1e6, 1e6 + 0.25]], dtype=np.float32)
    A_subopt = np.array([[0.0, 0.5, 0.5]], dtype=np.float32)
    A_far_sol = _compute_A_active_set(X=X_far_pt, Z=Z_tri, A=A_subopt)
    A_far_cold = _compute_A_active_set(X=X_far_pt, Z=Z_tri, A=None)
    np.testing.assert_allclose(A_far_sol, A_far_cold, atol=1e-5)
    assert float(A_far_sol[0, 2]) > 0.60  # true optimum is [0, 0.375, 0.625], not [0, 0.5, 0.5]

    # 6. Degenerate constant dictionary / zero-iter simplex repair & coreset + delta + robust modes
    X_const32 = np.full((30, 4), 3.5, dtype=np.float32)
    Z_const32 = np.full((3, 4), 3.5, dtype=np.float32)
    A_bad = np.full((30, 3), -0.5, dtype=np.float32)
    A_bad[:, 1] = 2.0
    B_bad = np.full((3, 30), -0.2, dtype=np.float32)
    B_bad[:, 2] = 4.0
    for a_fn in (_compute_A_frank_wolfe, _compute_A_active_set):
        A_rep = a_fn(X_const32, Z_const32, A_bad, derivative_max_iter=0)
        np.testing.assert_allclose(A_rep.sum(axis=1), 1.0, atol=1e-6)
        assert float(A_rep.min()) >= 0.0
    for b_fn in (_compute_B_frank_wolfe, _compute_B_active_set):
        B_rep = b_fn(X_const32, X_const32, np.ones((30, 3), dtype=np.float32) / 3.0, B_bad, derivative_max_iter=0)
        np.testing.assert_allclose(B_rep.sum(axis=1), 1.0, atol=1e-6)
        assert float(B_rep.min()) >= 0.0

    for opt_mode in ("frank_wolfe", "active_set"):
        m_cs_d = pt.AA(
            n_archetypes=4, optim=opt_mode, coreset_algorithm="standard", coreset_fraction=0.3, delta=0.1, seed=3
        ).fit(X400_32)
        assert m_cs_d.varexpl > 0.90
        m_rob = pt.AA(n_archetypes=4, optim=opt_mode, weight="bisquare", max_iter=30, seed=3).fit(
            np.vstack([X400_32, np.full((3, 6), 50.0, dtype=np.float32)])
        )
        assert np.isfinite(m_rob.RSS) and float(np.max(m_rob.W[-3:])) == 0.0

    # 7. POSIX os.fork() child safety across ALL THREE parallel-capable solvers (PCHA, FW, AS), including D=1 at N=60,000
    if hasattr(os, "fork"):
        fork_all_solvers = (
            "import os, numpy as np, partipy as pt\n"
            "X = np.random.default_rng(1).normal(size=(9000, 6)).astype('f4')\n"
            "X1 = np.random.default_rng(2).normal(size=(60000, 1)).astype('f4')\n"
            "for opt in ('projected_gradients', 'frank_wolfe', 'active_set'):\n"
            "    pt.AA(3, optim=opt, max_iter=20).fit(X)\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    ok = True\n"
            "    for opt in ('projected_gradients', 'frank_wolfe', 'active_set'):\n"
            "        m = pt.AA(3, optim=opt, max_iter=20).fit(X)\n"
            "        m1 = pt.AA(2, optim=opt, max_iter=3).fit(X1)\n"
            "        ok = ok and bool(np.isfinite(m.RSS)) and bool(np.isfinite(m1.RSS))\n"
            "    os._exit(0 if ok else 2)\n"
            "_, st = os.waitpid(pid, 0)\n"
            "raise SystemExit(0 if (os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0) else 1)\n"
        )
        proc = subprocess.run([sys.executable, "-c", fork_all_solvers], timeout=45, check=False)
        assert proc.returncode == 0


@pytest.mark.github_actions
def test_v031_round4_solver_audit_regressions() -> None:
    """Regression coverage for Round-4 external audit findings: H1 (FW distant-outlier bulk R^2), Low-1 (AS-A warm start with distant archetype), M3 (AS-B sweep-2 float64 & coupled rows), and M4 (AS-B dynamic working-set expansion)."""
    # 1. H1: Frank-Wolfe fit & transform retain bulk R^2 > 0.999 when a single far outlier creates a distant archetype
    for dist_scale in (300.0, 1000.0):
        for seed in (0, 1, 2):
            g = np.random.default_rng(seed)
            V = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 3.5]], dtype=np.float64)
            bulk = g.dirichlet(np.ones(3) * 0.6, 2000) @ V + 0.05 * g.normal(size=(2000, 2))
            X_out = np.vstack([bulk, [dist_scale, 0.6 * dist_scale]])
            m_fw = pt.AA(n_archetypes=4, optim="frank_wolfe", seed=seed).fit(X_out)
            bulk_tss = float(((bulk - bulk.mean(axis=0)) ** 2).sum())
            bulk_r2_fit = 1.0 - float(((bulk - m_fw.A[:2000] @ m_fw.Z) ** 2).sum()) / bulk_tss
            A_tr = m_fw.transform(bulk)
            bulk_r2_tr = 1.0 - float(((bulk - A_tr @ m_fw.Z) ** 2).sum()) / bulk_tss
            assert bulk_r2_fit > 0.999, f"FW fit bulk R^2={bulk_r2_fit:.5f} at L={dist_scale}, seed={seed}"
            assert bulk_r2_tr > 0.999, f"FW transform bulk R^2={bulk_r2_tr:.5f} at L={dist_scale}, seed={seed}"

    # Also check K=3 (2 bulk segment vertices + 1 distant outlier) for pairwise edge scale
    g3 = np.random.default_rng(0)
    t_seg = g3.uniform(0.0, 1.0, size=(1200, 1))
    bulk_seg = np.hstack([4.0 * t_seg, 0.02 * g3.normal(size=(1200, 1))])
    X_seg_out = np.vstack([bulk_seg, [1000.0, 600.0]])
    m_fw_k3 = pt.AA(n_archetypes=3, optim="frank_wolfe", seed=0).fit(X_seg_out)
    seg_tss = float(((bulk_seg - bulk_seg.mean(axis=0)) ** 2).sum())
    seg_r2 = 1.0 - float(((bulk_seg - m_fw_k3.A[:1200] @ m_fw_k3.Z) ** 2).sum()) / seg_tss
    assert seg_r2 > 0.999

    # Round-5 High #1: <= 1 bulk archetype (K=3 with 2 or 3 distant outliers at 1e4, where every pairwise archetype edge is ~1e8)
    bulk_5d = np.random.default_rng(0).normal(size=(2000, 5))
    tss_5d = float(((bulk_5d - bulk_5d.mean(axis=0)) ** 2).sum())
    X_2out = np.vstack([bulk_5d, 1e4 * np.eye(2, 5)])
    m_fw_2out = pt.AA(n_archetypes=3, optim="frank_wolfe", seed=0).fit(X_2out)
    m_as_2out = pt.AA(n_archetypes=3, optim="active_set", seed=0).fit(X_2out)
    for mod_2out in (m_fw_2out, m_as_2out):
        r2_fit_2 = 1.0 - float(((bulk_5d - mod_2out.A[:2000] @ mod_2out.Z) ** 2).sum()) / tss_5d
        r2_tr_2 = 1.0 - float(((bulk_5d - mod_2out.transform(bulk_5d) @ mod_2out.Z) ** 2).sum()) / tss_5d
        assert r2_fit_2 > 0.39, f"{mod_2out.optim} fit bulk R^2={r2_fit_2:.4f}"
        assert r2_tr_2 == pytest.approx(r2_fit_2, abs=5e-3)

    X_3out = np.vstack([bulk_5d, 1e4 * np.eye(3, 5)])
    m_fw_3out = pt.AA(n_archetypes=3, optim="frank_wolfe", seed=0).fit(X_3out)
    m_as_3out = pt.AA(n_archetypes=3, optim="active_set", seed=0).fit(X_3out)
    r2_fw_3_fit = 1.0 - float(((bulk_5d - m_fw_3out.A[:2000] @ m_fw_3out.Z) ** 2).sum()) / tss_5d
    r2_fw_3_tr = 1.0 - float(((bulk_5d - m_fw_3out.transform(bulk_5d) @ m_fw_3out.Z) ** 2).sum()) / tss_5d
    r2_as_3_tr = 1.0 - float(((bulk_5d - m_as_3out.transform(bulk_5d) @ m_as_3out.Z) ** 2).sum()) / tss_5d
    assert r2_fw_3_tr == pytest.approx(r2_fw_3_fit, abs=1e-2)
    assert r2_fw_3_tr >= r2_as_3_tr - 1e-2

    # 2. Low-1: Active-set A warm-start does not falsely short-circuit bulk cells when one archetype is 10^4x distant
    Z_skew = np.array(
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 3.5, 0.0], [10_000.0, 6_000.0, 5_000.0]],
        dtype=np.float32,
    )
    X_bulk_pts = np.array([[3.2, 0.0, 0.0], [1.0, 1.75, 0.0], [3.6, 0.35, 0.0]], dtype=np.float32)
    A_bad_warm = np.array(
        [[0.5, 0.5, 0.0, 0.0], [0.8, 0.0, 0.2, 0.0], [1.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    A_warm_sol = _compute_A_active_set(X=X_bulk_pts, Z=Z_skew, A=A_bad_warm)
    A_cold_sol = _compute_A_active_set(X=X_bulk_pts, Z=Z_skew, A=None)
    np.testing.assert_allclose(A_warm_sol, A_cold_sol, atol=1e-5)
    np.testing.assert_allclose(A_warm_sol @ Z_skew, X_bulk_pts, atol=1e-5)
    assert float(A_warm_sol[0, 1]) > 0.79  # true optimum for [3.2, 0, 0] on [0,0,0]..[4,0,0] is [0.2, 0.8, 0, 0]

    # 3. M3: Active-set B sweep-2 float64 pricing path & coupled target re-solve
    # Force use_f32_pricing=False via extreme outlier row (max_raw_norm_sq >> 4096 * x_scale) and dense B init
    X_m3, _, _ = pt.simulate_archetypes(n_samples=350, n_archetypes=4, n_dimensions=6, noise_std=0.05, seed=77)
    X_m3_skew = np.vstack([X_m3, np.full((1, 6), 5000.0)]).astype(np.float32)
    A_m3 = _init_A(351, 4, seed=77)
    # Give A_m3 strong off-diagonal coupling AT_A[k, ell] > 0 on bulk rows while keeping outlier weight 0
    A_m3[-1, :] = 0.25
    B_m3_init = np.full((4, 351), 1.0 / 350.0, dtype=np.float32)
    B_m3_init[:, -1] = 0.0
    B_m3_one = _compute_B_active_set(X=X_m3_skew, WX=X_m3_skew, A=A_m3, B=B_m3_init)
    B_m3_ref = B_m3_one.copy()
    for _ in range(5):
        B_m3_ref = _compute_B_active_set(X=X_m3_skew, WX=X_m3_skew, A=A_m3, B=B_m3_ref)
    rss_one = float(_compute_RSS_AZ(X_m3_skew, A_m3, B_m3_one @ X_m3_skew))
    rss_ref = float(_compute_RSS_AZ(X_m3_skew, A_m3, B_m3_ref @ X_m3_skew))
    assert (rss_one - rss_ref) / max(rss_ref, 1e-12) < 1e-3

    # 4. M4: Active-set B dynamic working-set expansion when duplicated vertices consume >384 candidate slots (>8 rounds)
    # 16 orthogonal vertices in R^16, each duplicated 50 times (800 points total); target is their uniform centroid 1/16.
    # Each 48-candidate pricing round can advance past at most one 50-duplicate vertex block, requiring >=16 rounds & >750 working slots.
    X_m4 = np.repeat(np.eye(16, dtype=np.float32), 50, axis=0)
    target_m4 = np.full((1, 16), 1.0 / 16.0, dtype=np.float32)
    A_m4 = np.ones((X_m4.shape[0], 1), dtype=np.float32)
    WX_m4 = np.broadcast_to(target_m4, X_m4.shape).copy()
    B_m4_init = np.zeros((1, X_m4.shape[0]), dtype=np.float32)
    B_m4_init[0, 0] = 1.0
    B_m4_sol = _compute_B_active_set(X=X_m4, WX=WX_m4, A=A_m4, B=B_m4_init)
    z_m4 = B_m4_sol @ X_m4
    np.testing.assert_allclose(z_m4[0], target_m4[0], atol=1e-6)


@pytest.mark.github_actions
def test_v031_optim_submodule_split_and_cache_isolation() -> None:
    """Verify partipy._optim single-algorithm submodule split, partipy.optim facade re-exports, and unique Numba .nbi cache indices."""
    from numba.core.registry import CPUDispatcher
    from partipy import _optim, optim

    submods = ("stats", "nnls", "pcha", "frank_wolfe", "active_set")
    seen_index_paths: dict[str, str] = {}
    seen_code_ids: dict[int, str] = {}
    cached_dispatchers = 0

    for sub_name in submods:
        mod = getattr(_optim, sub_name)
        for attr_name, obj in vars(mod).items():
            if attr_name.startswith("_") and not attr_name.startswith("__"):
                if callable(obj) and getattr(obj, "__module__", None) == mod.__name__:
                    assert getattr(optim, attr_name) is obj
                    assert getattr(_optim, attr_name) is obj
                    assert attr_name in optim.__all__
            if isinstance(obj, CPUDispatcher) and obj.py_func.__module__ == mod.__name__:
                assert getattr(optim, attr_name) is obj
                if hasattr(obj._cache, "_cache_file"):
                    cached_dispatchers += 1
                    idx_path = str(obj._cache._cache_file._index_path)
                    assert idx_path not in seen_index_paths
                    seen_index_paths[idx_path] = f"{sub_name}.{attr_name}"
                    code_id = id(obj.py_func.__code__)
                    assert code_id not in seen_code_ids
                    seen_code_ids[code_id] = f"{sub_name}.{attr_name}"

    assert cached_dispatchers == 47


@pytest.mark.github_actions
def test_v031_macos_torch_and_numba_dual_libomp_safety() -> None:
    """Verify Numba AA solvers never segfault alongside PyTorch's wheel-bundled libomp.dylib."""
    import subprocess
    import sys

    for torch_first in (False, True):
        prefix = "try:\n    import torch\nexcept ImportError:\n    pass\n" if torch_first else ""
        code = (
            prefix + "import numpy as np, partipy as pt\n"
            "X = np.random.default_rng(0).normal(size=(9000, 8)).astype(np.float32)\n"
            "for opt in ('projected_gradients', 'frank_wolfe', 'active_set'):\n"
            "    m = pt.AA(3, optim=opt, max_iter=6, seed=0).fit(X)\n"
            "    assert np.isfinite(m.varexpl)\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, f"torch_first={torch_first} failed ({proc.returncode}): {proc.stderr}"
