import ast
from pathlib import Path

import anndata as ad
import numpy as np
import partipy as pt
import pytest
from partipy import AA, arch, schema
from partipy.io import _decode_config_key, _encode_config_key
from partipy.schema import DEFAULT_OPTIM, ArchetypeConfig, canonicalize_optim, resolve_optim

pytestmark = pytest.mark.github_actions


def _config_kwargs(**overrides):
    base = {
        "obsm_key": "X_pca",
        "n_dimensions": (0, 1),
        "n_archetypes": 3,
        "init": "plus_plus",
        "optim": "projected_gradients",
        "weight": None,
        "max_iter": 50,
        "rel_tol": 1e-4,
        "early_stopping": True,
        "coreset_algorithm": None,
        "coreset_fraction": 0.1,
        "coreset_size": None,
        "delta": 0.0,
        "seed": 0,
        "optim_kwargs": {},
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("PCHA", "projected_gradients"),
        ("pcha", "projected_gradients"),
        ("FW", "frank_wolfe"),
        ("fw", "frank_wolfe"),
        ("AS", "active_set"),
        ("as", "active_set"),
        ("active-set", "active_set"),
    ],
)
def test_archetype_config_normalizes_optimizer_aliases(alias: str, expected: str) -> None:
    cfg = ArchetypeConfig(**_config_kwargs(optim=alias))
    assert cfg.optim == expected


@pytest.mark.parametrize(
    ("n_features", "expected"),
    [(2, "active_set"), (100, "active_set"), (101, "projected_gradients"), (2000, "projected_gradients")],
)
def test_auto_solver_depends_on_number_of_features(n_features: int, expected: str) -> None:
    assert resolve_optim("auto", n_features) == expected
    kwargs = _config_kwargs(n_dimensions=tuple(range(n_features)))
    assert ArchetypeConfig(**_config_kwargs(n_dimensions=tuple(range(n_features)), optim="Auto")).optim == expected
    kwargs.pop("optim")
    assert ArchetypeConfig(**kwargs).optim == expected
    # an explicit choice is never overridden
    assert resolve_optim("FW", n_features) == "frank_wolfe"


def test_aa_resolves_auto_at_each_fit() -> None:
    rng = np.random.default_rng(0)
    model = AA(n_archetypes=3, max_iter=20)
    assert model.optim == "auto"
    for n_features, expected in ((5, "active_set"), (120, "projected_gradients")):
        X = rng.normal(size=(150, n_features))
        A = model.fit(X).A
        assert (model.optim, model.optim_used) == ("auto", expected)
        explicit = AA(n_archetypes=3, max_iter=20, optim=expected).fit(X)
        np.testing.assert_array_equal(A, explicit.A)
        np.testing.assert_array_equal(model.transform(X), explicit.transform(X))


def test_transform_with_manually_set_archetypes() -> None:
    X = np.random.default_rng(0).normal(size=(50, 4))
    model = AA(n_archetypes=3)
    model.Z = X[:3]
    A = model.transform(X)
    assert A.shape == (50, 3)
    np.testing.assert_allclose(A.sum(axis=1), 1.0, atol=1e-4)


@pytest.mark.parametrize(("n_features", "expected"), [(5, "active_set"), (120, "projected_gradients")])
def test_auto_solver_is_stored_and_reused(n_features: int, expected: str) -> None:
    X = np.random.default_rng(0).normal(size=(150, n_features)).astype(np.float32)
    adata = ad.AnnData(X)
    adata.obsm["X_pca"] = X
    pt.set_obsm(adata, obsm_key="X_pca", n_dimensions=n_features)
    pt.compute_archetypes(adata, n_archetypes=3, n_restarts=1, max_iter=20)
    pt.compute_selection_metrics(adata, n_archetypes_list=[3], n_restarts=1, max_iter=20)
    pt.compute_bootstrap_variance(adata, n_archetypes_list=[3], n_bootstrap=2, max_iter=20, n_jobs=1)
    for store in ("AA_results", "AA_selection_metrics", "AA_bootstrap"):
        assert [cfg.optim for cfg in adata.uns[store]] == [expected]
    # an explicit call with the same solver reuses the result, and filters accept "auto"
    pt.compute_archetypes(adata, n_archetypes=3, n_restarts=1, max_iter=20, optim=expected)
    assert len(adata.uns["AA_results"]) == 1
    assert pt.get_aa_result(adata, optim="auto") is pt.get_aa_result(adata, optim=expected)


def test_configs_saved_with_another_solver_keep_it() -> None:
    cfg = ArchetypeConfig(**_config_kwargs(optim="projected_gradients"))
    restored = _decode_config_key(_encode_config_key(cfg))
    assert restored == cfg
    assert restored.optim == "projected_gradients"


def test_typed_archetype_config_accepts_auto_and_default_optim() -> None:
    cfg_auto = ArchetypeConfig(n_archetypes=3, n_dimensions=(0, 1), optim="auto")
    cfg_default = ArchetypeConfig(n_archetypes=3, n_dimensions=(0, 1), optim=DEFAULT_OPTIM)
    cfg_implicit = ArchetypeConfig(n_archetypes=3, n_dimensions=tuple(range(120)))
    assert cfg_auto.optim == "active_set"
    assert cfg_default.optim == "active_set"
    assert cfg_implicit.optim == "projected_gradients"
    with pytest.raises(ValueError, match="not supported"):
        canonicalize_optim("unknown_solver")


def test_failed_refit_preserves_previous_optim_used_and_fit_state(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    model = AA(n_archetypes=3, max_iter=20).fit(rng.normal(size=(80, 5)))
    prev_z = model.Z.copy()
    prev_trace = model.RSS_trace.copy()
    assert model.optim_used == "active_set"

    bad = rng.normal(size=(80, 120))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        model.fit(bad)
    assert model.optim_used == "active_set"
    assert (model.n_samples, model.n_features) == (80, 5)
    np.testing.assert_array_equal(model.Z, prev_z)
    np.testing.assert_array_equal(model.RSS_trace, prev_trace)

    def interrupt_mid_fit(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(arch, "_compute_A_projected_gradients", interrupt_mid_fit)
    with pytest.raises(KeyboardInterrupt):
        model.fit(rng.normal(size=(80, 120)))
    assert model.optim_used == "active_set"
    assert (model.n_samples, model.n_features) == (80, 5)
    np.testing.assert_array_equal(model.Z, prev_z)
    np.testing.assert_array_equal(model.RSS_trace, prev_trace)


def test_docstrings_expand_auto_optim() -> None:
    doc = pt.compute_selection_metrics.__doc__ or ""
    assert "%(optim)s" not in doc
    assert '"auto"' in doc
    assert "optim_used" in (AA.__doc__ or "")


def test_init_for_type_checkers_lists_all_fields() -> None:
    """Only type checkers see this `__init__`. It repeats the fields of the config, so compare the two."""
    tree = ast.parse(Path(schema.__file__).read_text(encoding="utf-8"))
    cls_node = next(
        node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == "ArchetypeConfig"
    )
    init = next(node for node in ast.walk(cls_node) if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    assert [arg.arg for arg in init.args.kwonlyargs] == list(ArchetypeConfig.model_fields)
