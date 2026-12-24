import ast
import sys
import types
from pathlib import Path

import anndata
import numpy as np
import partipy as pt
import pytest
from partipy._threading import _resolve_n_jobs
from partipy.arch import AA
from partipy.simulate import simulate_archetypes

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # type: ignore[import-not-found]


@pytest.mark.github_actions
def test_v032_pep561_py_typed_and_dunder_all() -> None:
    pkg_dir = Path(pt.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file(), "partipy/py.typed PEP 561 marker must exist"

    exported_public = {
        name for name, val in vars(pt).items() if not name.startswith("_") and not isinstance(val, types.ModuleType)
    } | {"__version__"}
    assert hasattr(pt, "__all__")
    assert set(pt.__all__) == exported_public
    assert len(pt.__all__) == len(set(pt.__all__))


@pytest.mark.github_actions
def test_v032_pyproject_declares_all_eager_core_imports() -> None:
    repo_root = Path(pt.__file__).resolve().parent.parent
    pyproject_path = repo_root / "pyproject.toml"
    if not pyproject_path.is_file():
        pytest.skip("pyproject.toml not available in installed wheel test context")

    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    deps_raw = data["project"]["dependencies"]
    declared = {d.split(">=")[0].split("==")[0].split("<")[0].split("[")[0].strip().lower() for d in deps_raw}
    import_to_pkg = {
        "sklearn": "scikit-learn",
    }
    # Check every module imported by partipy/__init__.py
    pkg_dir = Path(pt.__file__).resolve().parent
    optional_only_modules = {"crosstalk.py", "datasets.py"}
    stdlib = sys.stdlib_module_names
    for py_file in sorted(pkg_dir.rglob("*.py")):
        if py_file.name in optional_only_modules:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mod: str | None = None
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod = alias.name.split(".")[0]
                    if mod not in stdlib and mod != "partipy":
                        pkg_name = import_to_pkg.get(mod, mod).lower()
                        assert pkg_name in declared, f"{py_file.name} imports {mod!r}, missing from dependencies"
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mod = node.module.split(".")[0]
                if mod not in stdlib and mod != "partipy":
                    pkg_name = import_to_pkg.get(mod, mod).lower()
                    assert pkg_name in declared, f"{py_file.name} imports {mod!r}, missing from dependencies"

    changelog_url = data["project"]["urls"]["Changelog"]
    assert "/blob/main/CHANGELOG.md" in changelog_url


@pytest.mark.github_actions
def test_v032_resolve_n_jobs_polite_workstation_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PARTIPY_N_JOBS", raising=False)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)

    # Default None caps at min(avail, 4, n_tasks)
    assert _resolve_n_jobs(None, n_tasks=1) == 1
    assert 1 <= _resolve_n_jobs(None, n_tasks=50) <= 4
    assert 1 <= _resolve_n_jobs(None, n_tasks=2) <= 2

    # Explicit positive int is task-bounded
    assert _resolve_n_jobs(8, n_tasks=3) == 3
    assert _resolve_n_jobs(2, n_tasks=10) == 2
    assert _resolve_n_jobs(np.int64(2), n_tasks=10) == 2  # type: ignore[arg-type]

    # Explicit -1 is task-bounded
    assert _resolve_n_jobs(-1, n_tasks=1) == 1

    # PARTIPY_N_JOBS override when n_jobs is None
    monkeypatch.setenv("PARTIPY_N_JOBS", "2")
    assert _resolve_n_jobs(None, n_tasks=10) == 2
    # Explicit n_jobs takes precedence over PARTIPY_N_JOBS
    assert _resolve_n_jobs(1, n_tasks=10) == 1

    monkeypatch.setenv("PARTIPY_N_JOBS", "0")
    with pytest.raises(ValueError, match="PARTIPY_N_JOBS"):
        _resolve_n_jobs(None, n_tasks=10)
    monkeypatch.delenv("PARTIPY_N_JOBS")

    # SLURM_CPUS_PER_TASK bounds available cores even for n_jobs=-1 and joblib negative conventions
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "3")
    assert _resolve_n_jobs(-1, n_tasks=20) <= 3
    assert 1 <= _resolve_n_jobs(-2, n_tasks=20) <= 2
    assert _resolve_n_jobs(-99, n_tasks=20) == 1

    monkeypatch.setenv("PARTIPY_N_JOBS", "-2")
    assert 1 <= _resolve_n_jobs(None, n_tasks=20) <= 2
    monkeypatch.delenv("PARTIPY_N_JOBS")

    # Invalid n_jobs values raise clearly
    with pytest.raises(ValueError, match="n_jobs"):
        _resolve_n_jobs(0, n_tasks=5)
    for bad_obj in (True, False, 1.5, "2"):
        with pytest.raises(ValueError, match="n_jobs"):
            _resolve_n_jobs(bad_obj, n_tasks=5)  # type: ignore[arg-type]


@pytest.mark.github_actions
def test_v032_aa_upfront_input_validation() -> None:
    for bad_k in (0, 1, -3, True, 2.5):
        with pytest.raises(ValueError, match="n_archetypes"):
            AA(n_archetypes=bad_k)  # type: ignore[arg-type]

    rng = np.random.default_rng(0)
    X_ok = rng.normal(size=(20, 4)).astype(np.float32)

    # 1D or 3D X
    with pytest.raises(ValueError, match="Expected 2D"):
        AA(n_archetypes=3).fit(X_ok.ravel())
    with pytest.raises(ValueError, match="Expected 2D"):
        AA(n_archetypes=3).fit(X_ok.reshape(4, 5, 4))

    # n_samples < n_archetypes
    with pytest.raises(ValueError, match="n_samples"):
        AA(n_archetypes=6).fit(X_ok[:4])

    # 0 features
    with pytest.raises(ValueError, match="feature"):
        AA(n_archetypes=2).fit(np.empty((10, 0), dtype=np.float32))

    # NaN and Inf in fit
    X_nan = X_ok.copy()
    X_nan[3, 1] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        AA(n_archetypes=3).fit(X_nan)

    X_inf = X_ok.copy()
    X_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        AA(n_archetypes=3).fit(X_inf)

    # NaN, Inf, and 0-row batch in transform
    fitted = AA(n_archetypes=3, seed=0).fit(X_ok)
    with pytest.raises(ValueError, match="NaN or Inf"):
        fitted.transform(X_nan)
    with pytest.raises(ValueError, match="NaN or Inf"):
        fitted.transform(X_inf)
    empty_A = fitted.transform(np.empty((0, 4), dtype=np.float32))
    assert empty_A.shape == (0, 3)


@pytest.mark.github_actions
def test_v032_coreset_dispatches_configured_solver_for_final_A(monkeypatch: pytest.MonkeyPatch) -> None:
    X, _, _ = simulate_archetypes(n_samples=400, n_archetypes=3, n_dimensions=4, noise_std=0.03, seed=7)
    calls: list[str] = []

    orig_fw = pt.arch._compute_A_frank_wolfe
    orig_as = pt.arch._compute_A_active_set
    orig_pg = pt.arch._compute_A_projected_gradients

    def spy_fw(*args, **kwargs):
        calls.append("fw")
        return orig_fw(*args, **kwargs)

    def spy_as(*args, **kwargs):
        calls.append("as")
        return orig_as(*args, **kwargs)

    def spy_pg(*args, **kwargs):
        calls.append("pg")
        return orig_pg(*args, **kwargs)

    monkeypatch.setattr(pt.arch, "_compute_A_frank_wolfe", spy_fw)
    monkeypatch.setattr(pt.arch, "_compute_A_active_set", spy_as)
    monkeypatch.setattr(pt.arch, "_compute_A_projected_gradients", spy_pg)

    m_fw = AA(n_archetypes=3, optim="frank_wolfe", coreset_algorithm="standard", coreset_size=60, max_iter=5, seed=7)
    m_fw.fit(X)
    assert "pg" not in calls
    assert calls[-1] == "fw"
    assert m_fw.A.shape == (400, 3)
    assert np.allclose(m_fw.A.sum(axis=1), 1.0, atol=1e-4)

    calls.clear()
    m_as = AA(n_archetypes=3, optim="active_set", coreset_algorithm="standard", coreset_size=60, max_iter=5, seed=7)
    m_as.fit(X)
    assert "pg" not in calls
    assert calls[-1] == "as"
    assert m_as.A.shape == (400, 3)
    assert np.allclose(m_as.A.sum(axis=1), 1.0, atol=1e-4)


@pytest.mark.github_actions
def test_v032_bootstrap_independent_seeds_and_k_order_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    X, _, _ = simulate_archetypes(n_samples=150, n_archetypes=3, n_dimensions=4, noise_std=0.05, seed=11)
    ad1 = anndata.AnnData(X=X.astype(np.float32))
    ad1.obsm["X_pca"] = X.astype(np.float32)
    pt.set_obsm(ad1, "X_pca", 4)
    ad2 = ad1.copy()

    seen_seeds: list[int] = []
    orig_init = AA.__init__

    def spy_aa_init(self, *args, **kwargs):
        if "seed" in kwargs:
            seen_seeds.append(int(kwargs["seed"]))
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(AA, "__init__", spy_aa_init)
    pt.compute_bootstrap_variance(ad1, n_bootstrap=6, n_archetypes_list=[3, 4], seed=99, n_jobs=1)
    # The last 6 AA instantiations are the 6 bootstrap fits for K=4: all 6 fit seeds must be distinct
    boot_fit_seeds = seen_seeds[-6:]
    assert len(set(boot_fit_seeds)) == 6
    assert set(boot_fit_seeds) != {99}
    monkeypatch.undo()

    # Bootstrap result for K=4 must be identical whether computed alongside K=3 or standalone
    pt.compute_bootstrap_variance(ad2, n_bootstrap=6, n_archetypes_list=[4], seed=99, n_jobs=2)
    df1 = pt.get_aa_bootstrap(ad1, n_archetypes=4).reset_index(drop=True)
    df2 = pt.get_aa_bootstrap(ad2, n_archetypes=4).reset_index(drop=True)
    pd_cols = [c for c in df1.columns if c.startswith("X_pca_")]
    assert np.allclose(df1[pd_cols].to_numpy(), df2[pd_cols].to_numpy(), atol=1e-6)


@pytest.mark.github_actions
def test_v032_dataframe_obsm_supported_across_paretoti() -> None:
    import pandas as pd

    X, _, _ = simulate_archetypes(n_samples=80, n_archetypes=3, n_dimensions=4, noise_std=0.05, seed=21)
    obs = pd.DataFrame(index=[f"cell_{i}" for i in range(80)])
    adata = anndata.AnnData(X=X.astype(np.float32), obs=obs)
    adata.obsm["X_df"] = pd.DataFrame(X.astype(np.float32), index=obs.index, columns=["c0", "c1", "c2", "c3"])
    pt.set_obsm(adata, "X_df", 3)
    pt.compute_archetypes(adata, n_archetypes=3, n_restarts=1, seed=5)
    t_val = pt.compute_t_ratio(adata, return_result=True)
    assert t_val is not None and np.isfinite(t_val)


@pytest.mark.github_actions
def test_numba_threads_start_lazily_and_never_on_macos() -> None:
    import os
    import subprocess

    repo_root = str(Path(pt.__file__).resolve().parent.parent)
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root
    env.pop("NUMBA_THREADING_LAYER", None)
    code = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "import anndata, numba, numpy as np\n"
        "priority = list(numba.config.THREADING_LAYER_PRIORITY)\n"
        "import partipy as pt\n"
        "def layer():\n"
        "    try:\n"
        "        return numba.threading_layer()\n"
        "    except ValueError:\n"
        "        return None\n"
        "assert layer() is None, 'import partipy must not eagerly start Numba runtime'\n"
        "assert list(numba.config.THREADING_LAYER_PRIORITY) == priority\n"
        "numba.config.THREADING_LAYER = 'workqueue'\n"
        "X = np.random.default_rng(0).normal(size=(8500, 4)).astype(np.float32)\n"
        "for optim in ('projected_gradients', 'frank_wolfe', 'active_set'):\n"
        "    pt.AA(n_archetypes=3, optim=optim, max_iter=3, seed=0).fit(X).transform(X)\n"
        "adata = anndata.AnnData(np.tile(X, 6), obsm={'X_pca': X})\n"
        "pt.set_obsm(adata, 'X_pca', 3)\n"
        "pt.compute_archetypes(adata, n_archetypes=3, n_restarts=1, max_iter=20)\n"
        "pt.compute_quantile_based_gene_enrichment(adata)\n"
        "pt.compute_shuffled_pca(adata, n_components=2, n_shuffle=2, n_jobs=1)\n"
        # Numba's threads can crash Python on macOS, so ParTIpy must never start them there
        "assert layer() == (None if sys.platform == 'darwin' else 'workqueue')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code, repo_root], env=env, capture_output=True, text=True, timeout=240)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


@pytest.mark.github_actions
def test_v032_coreset_small_derivative_max_iter_preserves_final_projection() -> None:
    rng = np.random.default_rng(0)
    X = rng.dirichlet(np.ones(6) * 0.7, size=2000) @ (rng.normal(size=(6, 8)) * 3.0) + rng.normal(size=(2000, 8)) * 0.25
    for optim in ("projected_gradients", "frank_wolfe"):
        m = AA(
            n_archetypes=6,
            optim=optim,
            coreset_algorithm="standard",
            coreset_fraction=0.25,
            seed=0,
            derivative_max_iter=2,
        ).fit(X)
        assert m.varexpl > 0.95


@pytest.mark.github_actions
def test_v032_regularized_nnls_kkt_check_and_bvls_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import partipy._optim.nnls as nnls_mod
    from partipy.optim import _compute_A_active_set, _compute_A_regularized_nnls

    # Exact 3x2 system that returned wrong weights on SciPy 1.15.x
    Z = np.array(
        [[64.01641092, -86.58932845], [-83.90323836, 54.4443526], [-0.84062111, -1.81476063]], dtype=np.float64
    )
    X = np.array([[0.83018949, 0.9796185]], dtype=np.float64)
    a_nnls = _compute_A_regularized_nnls(X=X, Z=Z)
    a_exact = _compute_A_active_set(X=X.astype(np.float32), Z=Z.astype(np.float32))
    np.testing.assert_allclose(a_nnls, a_exact, atol=1e-4)

    # Simulate SciPy 1.14 RuntimeError and SciPy 1.15 suboptimal vector return
    def broken_nnls_raise(A, b, maxiter=None):
        raise RuntimeError("Maximum number of iterations reached.")

    monkeypatch.setattr(nnls_mod, "nnls", broken_nnls_raise)
    X_sim, _, _ = simulate_archetypes(n_samples=60, n_archetypes=3, n_dimensions=3, noise_std=0.05, seed=4)
    m_fallback = AA(n_archetypes=3, optim="regularized_nnls", max_iter=15, seed=4).fit(X_sim)
    assert m_fallback.varexpl > 0.95

    def broken_nnls_suboptimal(A, b, maxiter=None):
        return np.array([0.03, 0.04, 0.93], dtype=np.float64), 99.0

    monkeypatch.setattr(nnls_mod, "nnls", broken_nnls_suboptimal)
    a_sub_recovered = _compute_A_regularized_nnls(X=X, Z=Z)
    np.testing.assert_allclose(a_sub_recovered, a_exact, atol=1e-4)


@pytest.mark.github_actions
def test_v032_fit_refreshes_final_A_against_returned_Z() -> None:
    rng = np.random.default_rng(5)
    X_bulk = rng.uniform(-1.0, 1.0, (300, 2))
    u = rng.normal(size=(3, 2))
    u -= u.mean(axis=0, keepdims=True)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    Y = np.vstack([X_bulk, u * 1e5 * (1.0 + 0.2 * rng.random((3, 1)))])

    m = AA(n_archetypes=3, optim="active_set", seed=1).fit(Y)
    tss = float(((X_bulk - X_bulk.mean(axis=0)) ** 2).sum())
    r2_fit = 1.0 - float(((X_bulk - m.A[:300].astype(np.float64) @ m.Z.astype(np.float64)) ** 2).sum()) / tss
    r2_tr = 1.0 - float(((X_bulk - m.transform(X_bulk).astype(np.float64) @ m.Z.astype(np.float64)) ** 2).sum()) / tss
    assert r2_fit > 0.999
    assert abs(r2_fit - r2_tr) < 1e-4
