import numpy as np
import pytest
from partipy._threading import _capped_threadpool_limits
from partipy.arch import AA
from partipy.initialize import _init_A
from partipy.optim import (
    _center_XZ_stats_for_simplex_A,
    _compute_A_active_set,
    _compute_A_projected_gradients,
    _compute_A_projected_gradients_jit,
    _compute_A_projected_gradients_parallel_jit,
    _compute_RSS_AZ,
)
from partipy.simulate import simulate_archetypes


def _bulk_r2(bulk: np.ndarray, A: np.ndarray, Z: np.ndarray) -> float:
    n_bulk = bulk.shape[0]
    tss = float(np.sum((bulk - bulk.mean(axis=0, keepdims=True)) ** 2))
    rss = float(np.sum((bulk - A[:n_bulk].astype(np.float64) @ Z.astype(np.float64)) ** 2))
    return 1.0 - rss / tss


@pytest.mark.github_actions
def test_pcha_high2_distant_cell_fit_and_transform_parity() -> None:
    """Verify External Audit High #2 reproducers (Case 1 and Case 2) achieve bulk R^2 > 0.998."""
    rng = np.random.default_rng(0)
    bulk = rng.dirichlet(np.ones(4) * 0.6, 1500) @ (4.0 * np.eye(4, 5)) + 0.03 * rng.normal(size=(1500, 5))

    # Case 1: fit + transform with one distant cell at 200.0 (v0.3.1 transform R^2 was -0.0617)
    X_case1 = np.vstack([bulk, np.full((1, 5), 200.0)])
    m_case1 = AA(n_archetypes=5, optim="projected_gradients", seed=0).fit(X_case1)
    r2_case1_fit = _bulk_r2(bulk, m_case1.A, m_case1.Z)
    A_case1_tr = m_case1.transform(X_case1)
    r2_case1_tr = _bulk_r2(bulk, A_case1_tr, m_case1.Z)
    assert r2_case1_fit > 0.9985
    assert r2_case1_tr > 0.9985
    assert abs(r2_case1_fit - r2_case1_tr) < 1e-3

    # Case 2: fit on clean bulk, transform batch mixing bulk + 1e4 query row (v0.3.1 mixed R^2 was 0.5391)
    m_case2 = AA(n_archetypes=4, optim="projected_gradients", seed=0).fit(bulk)
    A_clean = m_case2.transform(bulk)
    A_mixed = m_case2.transform(np.vstack([bulk, np.full((1, 5), 1e4)]))
    assert _bulk_r2(bulk, A_clean, m_case2.Z) > 0.9985
    assert _bulk_r2(bulk, A_mixed, m_case2.Z) > 0.9985


@pytest.mark.github_actions
def test_pcha_transform_batch_invariance_and_slice_consistency() -> None:
    """Verify AA.transform is strictly row-independent across appended extreme outliers and consistent under slicing."""
    rng = np.random.default_rng(11)
    bulk = rng.dirichlet(np.ones(4) * 0.7, 800) @ (4.0 * np.eye(4, 5)) + 0.03 * rng.normal(size=(800, 5))
    model = AA(n_archetypes=4, optim="projected_gradients", seed=11).fit(bulk)

    A_bulk = model.transform(bulk)
    extreme_outliers = np.array(
        [
            [200.0, 200.0, 200.0, 200.0, 200.0],
            [1e4, -1e4, 1e4, -1e4, 1e4],
            [-1e8, -1e8, -1e8, -1e8, -1e8],
            [1e42, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    A_with_outliers = model.transform(np.vstack([bulk, extreme_outliers]))

    # Appended extreme outliers must have zero effect on preceding bulk rows (bit-for-bit identical)
    np.testing.assert_allclose(A_bulk, A_with_outliers[: len(bulk)], atol=1e-6)
    np.testing.assert_array_equal(A_bulk, A_with_outliers[: len(bulk)])
    assert np.all(np.isfinite(A_with_outliers))
    assert float(A_with_outliers.min()) >= 0.0
    np.testing.assert_allclose(A_with_outliers.sum(axis=1), 1.0, atol=1e-6)

    # Slicing and row reversal are bit-for-bit identical thanks to deterministic uniform 1/K transform start
    A_slice = model.transform(bulk[25:75])
    np.testing.assert_array_equal(A_bulk[25:75], A_slice)
    A_rev = model.transform(bulk[:60][::-1])[::-1]
    np.testing.assert_array_equal(A_bulk[:60], A_rev)


@pytest.mark.github_actions
def test_pcha_clustered_distant_archetypes_curvature_preconditioning() -> None:
    """Verify local + nearest-edge curvature preconditioning handles twin distant archetypes with O(1) mutual spacing."""
    rng = np.random.default_rng(3)
    bulk = rng.dirichlet(np.ones(4) * 0.6, 600) @ (4.0 * np.eye(4, 5)) + 0.03 * rng.normal(size=(600, 5))
    # Two outlier archetypes separated by only 1.0 from each other, but 1e4 away from the 4 bulk archetypes
    Z_clustered = np.array(
        [
            [4.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 4.0, 0.0],
            [1e4, 1e4, 1e4, 1e4, 1e4],
            [1e4 + 1.0, 1e4, 1e4, 1e4, 1e4],
        ],
        dtype=np.float32,
    )
    X_query = np.vstack([bulk, [[1e4 + 0.35, 1e4, 1e4, 1e4, 1e4]]]).astype(np.float32)
    A_init = _init_A(X_query.shape[0], 6, seed=3)

    A_pcha = _compute_A_projected_gradients(X=X_query, Z=Z_clustered, A=A_init)
    A_as = _compute_A_active_set(X=X_query, Z=Z_clustered, A=A_init)

    assert _bulk_r2(bulk, A_pcha, Z_clustered) > 0.999
    assert _bulk_r2(bulk, A_pcha, Z_clustered) == pytest.approx(_bulk_r2(bulk, A_as, Z_clustered), abs=2e-4)
    # The query cell sitting between the two 1e4 archetypes resolves their 0.65 / 0.35 convex split
    np.testing.assert_allclose(A_pcha[-1, 4:], np.array([0.65, 0.35], dtype=np.float32), atol=5e-3)


@pytest.mark.github_actions
def test_pcha_coreset_final_projection_with_distant_outlier() -> None:
    """Verify coreset AA final full-data PCHA projection and transform do not stall on distant cells."""
    rng = np.random.default_rng(19)
    bulk = rng.dirichlet(np.ones(4) * 0.6, 1200) @ (4.0 * np.eye(4, 5)) + 0.03 * rng.normal(size=(1200, 5))
    X_with_far = np.vstack([bulk, np.full((1, 5), 250.0)])

    # 1. Standard coreset on X_with_far places duplicate archetypes on 250.0; PCHA A must still match exact QP
    m_cs_std = AA(
        n_archetypes=5,
        optim="projected_gradients",
        coreset_algorithm="standard",
        coreset_fraction=0.25,
        seed=19,
    ).fit(X_with_far)
    A_as_std = _compute_A_active_set(X_with_far.astype(np.float32), m_cs_std.Z.astype(np.float32))
    r2_as_std = _bulk_r2(bulk, A_as_std, m_cs_std.Z)
    assert _bulk_r2(bulk, m_cs_std.A, m_cs_std.Z) == pytest.approx(r2_as_std, abs=5e-4)
    assert _bulk_r2(bulk, m_cs_std.transform(X_with_far), m_cs_std.Z) == pytest.approx(r2_as_std, abs=5e-4)

    # 2. Uniform coreset on X_with_far recovers all 4 bulk corners + outlier with bulk R^2 > 0.998
    m_cs_uni = AA(
        n_archetypes=5,
        optim="projected_gradients",
        coreset_algorithm="uniform",
        coreset_fraction=0.5,
        seed=19,
    ).fit(X_with_far)
    assert _bulk_r2(bulk, m_cs_uni.A, m_cs_uni.Z) > 0.998
    assert _bulk_r2(bulk, m_cs_uni.transform(X_with_far), m_cs_uni.Z) > 0.998

    # 3. Standard coreset fitted on bulk transforms mixed bulk + 1e4 query batch without cross-talk
    m_cs_clean = AA(
        n_archetypes=4,
        optim="projected_gradients",
        coreset_algorithm="standard",
        coreset_fraction=0.25,
        seed=19,
    ).fit(bulk)
    A_cs_clean = m_cs_clean.transform(bulk)
    A_cs_mixed = m_cs_clean.transform(np.vstack([bulk, np.full((1, 5), 1e4)]))
    assert _bulk_r2(bulk, A_cs_mixed, m_cs_clean.Z) > 0.998
    np.testing.assert_array_equal(A_cs_clean, A_cs_mixed[: len(bulk)])


@pytest.mark.github_actions
def test_pcha_per_row_kernel_edge_cases_and_monotonicity() -> None:
    """Verify edge cases: 0 rows, K=1, coincident Z, zero iters, infeasible A repair, rel_tol_ls>0, rel_tol_conv=0."""
    Z3 = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]], dtype=np.float32)

    # Empty 0-row input
    X_empty = np.empty((0, 2), dtype=np.float32)
    A_empty = np.empty((0, 3), dtype=np.float32)
    out_empty = _compute_A_projected_gradients(X=X_empty, Z=Z3, A=A_empty)
    assert out_empty.shape == (0, 3) and out_empty.dtype == np.float32

    # Single archetype K=1
    X_1k = np.array([[1.0, 2.0], [-3.0, 4.0]], dtype=np.float32)
    Z_1k = np.array([[0.5, -0.5]], dtype=np.float32)
    A_1k = _compute_A_projected_gradients(X=X_1k, Z=Z_1k, A=np.array([[0.2], [0.0]], dtype=np.float32))
    np.testing.assert_allclose(A_1k, np.ones((2, 1), dtype=np.float32))

    # Coincident archetypes & derivative_max_iter=0 / line_search_max_iter=0 repair infeasible A and preserve feasible A
    Z_coinc = np.full((3, 2), 4.0, dtype=np.float32)
    X_pts = np.array([[1.0, 0.5], [0.2, 1.3], [4.0, 4.0]], dtype=np.float32)
    A_infeas = np.array([[-1.0, 2.0, 2.0], [-0.5, -0.2, 0.0], [0.25, 0.25, 0.5]], dtype=np.float32)
    for Z_test, d_it, ls_it in ((Z_coinc, 20, 10), (Z3, 0, 10), (Z3, 20, 0)):
        A_rep = _compute_A_projected_gradients(
            X=X_pts, Z=Z_test, A=A_infeas, derivative_max_iter=d_it, line_search_max_iter=ls_it
        )
        assert np.all(A_rep >= 0.0)
        np.testing.assert_allclose(A_rep.sum(axis=1), 1.0, atol=1e-6)
        np.testing.assert_array_equal(A_rep[2], A_infeas[2])

    # Non-monotone line search (rel_tol_ls > 0), exact KKT run (rel_tol_conv = 0.0), and parallel use_parallel=False
    X_sim, _, Z_sim = simulate_archetypes(n_samples=64, n_archetypes=4, n_dimensions=5, noise_std=0.05, seed=29)
    X32 = np.ascontiguousarray(X_sim, dtype=np.float32)
    Z32 = np.ascontiguousarray(Z_sim, dtype=np.float32)
    A0 = _init_A(64, 4, seed=29)
    rss0 = float(_compute_RSS_AZ(X32, A0, Z32))

    A_nmls = _compute_A_projected_gradients(X=X32, Z=Z32, A=A0, rel_tol_ls=1e-3, rel_tol_conv=1e-5)
    A_zero_tol = _compute_A_projected_gradients(X=X32, Z=Z32, A=A0, derivative_max_iter=120, rel_tol_conv=0.0)
    assert float(_compute_RSS_AZ(X32, A_nmls, Z32)) < rss0
    assert float(_compute_RSS_AZ(X32, A_zero_tol, Z32)) <= float(_compute_RSS_AZ(X32, A_nmls, Z32)) + 1e-4

    XZT64, ZZT64, norm_X_sq = _center_XZ_stats_for_simplex_A(X32, Z32)
    A_ser_direct = _compute_A_projected_gradients_jit(
        XZT64, ZZT64, norm_X_sq, A0, np.int32(40), np.int32(20), np.float32(0.0), np.float32(1e-4)
    )
    A_par_false = _compute_A_projected_gradients_parallel_jit(
        XZT64, ZZT64, norm_X_sq, A0, np.int32(40), np.int32(20), np.float32(0.0), np.float32(1e-4), False
    )
    np.testing.assert_array_equal(A_ser_direct, A_par_false)


@pytest.mark.github_actions
def test_pcha_exact_thread_determinism_fit_and_transform_with_outliers() -> None:
    """Verify threads=1, 2, 4 produce bit-for-bit identical AA.fit and AA.transform results at N >= 8,192."""
    X_clean, _, _ = simulate_archetypes(n_samples=8998, n_archetypes=4, n_dimensions=6, noise_std=0.05, seed=37)
    X_mixed = np.vstack([X_clean, np.full((1, 6), 150.0), np.full((1, 6), -1e4)]).astype(np.float32)
    X_query = np.vstack([X_clean[:8500], np.full((2, 6), 1e5)]).astype(np.float32)

    models = {}
    transforms = {}
    for n_thr in (1, 2, 4):
        with _capped_threadpool_limits(n_thr):
            m = AA(n_archetypes=5, optim="projected_gradients", max_iter=30, seed=37).fit(X_mixed)
            models[n_thr] = m
            transforms[n_thr] = m.transform(X_query)

    for n_thr in (2, 4):
        np.testing.assert_array_equal(models[1].A, models[n_thr].A)
        np.testing.assert_array_equal(models[1].B, models[n_thr].B)
        np.testing.assert_array_equal(models[1].Z, models[n_thr].Z)
        assert models[1].RSS == models[n_thr].RSS
        assert models[1].varexpl == models[n_thr].varexpl
        np.testing.assert_array_equal(transforms[1], transforms[n_thr])


@pytest.mark.github_actions
def test_all_k_distant_archetypes_bulk_r2_across_all_solvers() -> None:
    """Verify A-H1: when all K archetypes sit at 1e3..1e6 around unit bulk cells, PG, FW, and AS achieve R^2 > 0.998."""
    from partipy.optim import _compute_A_frank_wolfe

    rng = np.random.default_rng(7)
    X_bulk = rng.uniform(-1.0, 1.0, (400, 2))
    A0 = rng.dirichlet(np.ones(3), 400).astype(np.float32)
    t = np.array([0.3, 2.4, 4.5])
    tri = np.c_[np.cos(t), np.sin(t)]

    for R in (1e3, 1e4, 1e5, 1e6):
        Z = tri * R
        exact = np.linalg.solve(np.vstack([Z.T, np.ones(3)]), np.vstack([X_bulk.T, np.ones(400)])).T
        Z2 = Z + 1e-6 * R * np.array([[1.0, -1.0], [-1.0, 0.5], [0.3, 1.0]])

        A_pg = _compute_A_projected_gradients(X=X_bulk.astype(np.float32), Z=Z.astype(np.float32), A=A0)
        A_fw = _compute_A_frank_wolfe(X=X_bulk.astype(np.float32), Z=Z.astype(np.float32), A=A0)
        A_as = _compute_A_active_set(X=X_bulk.astype(np.float32), Z=Z2.astype(np.float32), A=exact.astype(np.float32))

        for A_sol, Z_ref in ((A_pg, Z), (A_fw, Z), (A_as, Z2)):
            A64 = A_sol.astype(np.float64)
            A64 /= A64.sum(axis=1, keepdims=True)
            assert _bulk_r2(X_bulk, A64, Z_ref) > 0.998

    # End-to-end public AA.fit with K=4 distant cells at 1e6 + single-cell transform query
    for seed in (0, 3):
        r = np.random.default_rng(seed)
        Xb = r.uniform(-1.0, 1.0, (400, 3))
        u = r.normal(size=(4, 3))
        u -= u.mean(axis=0, keepdims=True)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        Y = np.vstack([Xb, u * 1e6 * (1.0 + 0.2 * r.random((4, 1)))])
        m = AA(n_archetypes=4, optim="active_set", seed=seed).fit(Y)
        assert _bulk_r2(Xb, m.A[:400], m.Z) > 0.995
        a_one = m.transform(Xb[:1])
        assert a_one.shape == (1, 4) and np.all(np.isfinite(a_one))


@pytest.mark.github_actions
def test_active_set_B_step_extreme_outlier_kkt_precision() -> None:
    """Verify A-M2: active-set B step does not stop early when 1 cell is at 1e6."""
    for seed in range(4):
        r = np.random.default_rng(seed)
        X_bulk = r.uniform(-1.0, 1.0, (400, 2))
        u = r.normal(size=(3, 2))
        u -= u.mean(axis=0, keepdims=True)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        Y = np.vstack([X_bulk, u[:1] * 1e6 * (1.0 + 0.2 * r.random((1, 1)))])
        m = AA(n_archetypes=3, optim="active_set", seed=seed).fit(Y)
        A_tr = m.transform(X_bulk).astype(np.float64)
        assert _bulk_r2(X_bulk, A_tr, m.Z) > 0.97
