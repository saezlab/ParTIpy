"""Tests for the rules that decide when results stored in ``adata.uns`` are reused, replaced, or refused."""

import copy
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import anndata
import numpy as np
import pandas as pd
import partipy as pt
import pytest
from partipy.arch import AA
from partipy.schema import ArchetypeConfig

pytestmark = pytest.mark.github_actions

N_CELLS = 120
N_DIMS = 3
FIT_KEYS = ("A", "B", "Z", "varexpl")


def _make_adata(n_cells: int = N_CELLS, seed: int = 0) -> anndata.AnnData:
    """Two conditions whose cells lie in different triangles, so that every subset has its own archetypes."""
    rng = np.random.default_rng(seed)
    condition = np.arange(n_cells) % 2
    corners = rng.normal(scale=5.0, size=(2, 3, N_DIMS))
    weights = rng.dirichlet(np.full(3, 0.5), size=n_cells)
    X = np.einsum("ij,ijk->ik", weights, corners[condition]) + rng.normal(scale=0.2, size=(n_cells, N_DIMS))
    adata = anndata.AnnData(
        X=np.abs(rng.normal(size=(n_cells, 4))).astype(np.float32),
        obs=pd.DataFrame(
            {"condition": pd.Categorical(np.where(condition == 0, "ctrl", "case"))},
            index=[f"cell_{i}" for i in range(n_cells)],
        ),
        obsm={"X_pca": X.astype(np.float32)},
    )
    pt.set_obsm(adata, "X_pca", N_DIMS)
    return adata


def _without_results(adata: anndata.AnnData) -> anndata.AnnData:
    """The same cells and coordinates in an object that contains no results."""
    fresh = adata.copy()
    fresh.uns = {}
    pt.set_obsm(fresh, "X_pca", N_DIMS)
    return fresh


def _fit(adata: anndata.AnnData, n_archetypes: int = 3, **kwargs: Any) -> Any:
    return pt.compute_archetypes(adata, n_archetypes=n_archetypes, n_jobs=1, return_result=True, **kwargs)


def _metrics(adata: anndata.AnnData, ks: list[int], **kwargs: Any) -> pd.DataFrame:
    result = pt.compute_selection_metrics(adata, n_archetypes_list=ks, n_jobs=1, return_result=True, **kwargs)
    assert result is not None
    return result


def _bootstrap(adata: anndata.AnnData, ks: list[int], n_bootstrap: int = 3, **kwargs: Any) -> dict[str, pd.DataFrame]:
    result = pt.compute_bootstrap_variance(
        adata, n_bootstrap=n_bootstrap, n_archetypes_list=ks, n_jobs=1, return_result=True, **kwargs
    )
    assert result is not None
    return result


def _assert_same_fit(adata: anndata.AnnData, expected: anndata.AnnData, n_archetypes: int = 3) -> None:
    fit = pt.get_aa_result(adata, n_archetypes=n_archetypes)
    expected_fit = pt.get_aa_result(expected, n_archetypes=n_archetypes)
    for key in FIT_KEYS:
        np.testing.assert_allclose(fit[key], expected_fit[key], rtol=1e-5, atol=1e-6, err_msg=key)
    assert list(fit["cell_index"]) == list(adata.obs_names)


@pytest.fixture
def no_new_fits(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Call the returned function to make every further fit fail."""

    def forbid() -> None:
        def fail(self: AA, X: np.ndarray) -> AA:
            raise AssertionError("A new fit was started although the stored one can be used.")

        monkeypatch.setattr(AA, "fit", fail)

    return forbid


### Other cells or coordinates ###


def test_archetypes_are_fitted_again_for_other_cells() -> None:
    adata = _make_adata()
    _fit(adata)
    subset = adata[adata.obs["condition"] == "ctrl"].copy()
    with pytest.warns(UserWarning, match=f"computed for {N_CELLS} cells, but `adata` now has {N_CELLS // 2}"):
        A, _B, Z, _RSS, _varexpl = _fit(subset)

    assert A.shape == (N_CELLS // 2, 3)
    expected = _without_results(subset)
    _fit(expected)
    _assert_same_fit(subset, expected)
    np.testing.assert_array_equal(Z, pt.get_aa_result(subset)["Z"])


def test_archetypes_are_fitted_again_for_reordered_cells() -> None:
    adata = _make_adata()
    _fit(adata)
    reordered = adata[::-1].copy()
    with pytest.warns(UserWarning, match="another order"):
        _fit(reordered)
    expected = _without_results(reordered)
    _fit(expected)
    _assert_same_fit(reordered, expected)


@pytest.mark.parametrize("archetypes_only", [False, True])
def test_archetypes_are_fitted_again_for_a_new_embedding(archetypes_only: bool) -> None:
    adata = _make_adata()
    _fit(adata, archetypes_only=archetypes_only)
    adata.obsm["X_pca"] = _make_adata(seed=1).obsm["X_pca"]
    pt.set_obsm(adata, "X_pca", N_DIMS)
    with pytest.warns(UserWarning, match=r"before the coordinates in `adata\.obsm\['X_pca'\]` changed"):
        _fit(adata, archetypes_only=archetypes_only)
    expected = _without_results(adata)
    _fit(expected, archetypes_only=archetypes_only)
    np.testing.assert_allclose(pt.get_aa_result(adata)["Z"], pt.get_aa_result(expected)["Z"], rtol=1e-5, atol=1e-6)


def test_each_condition_gets_its_own_results_after_a_fit_on_all_cells() -> None:
    adata = _make_adata()
    _metrics(adata, [2, 3])
    _bootstrap(adata, [3])
    for condition in ("ctrl", "case"):
        subset = adata[adata.obs["condition"] == condition].copy()
        expected = _without_results(subset)
        pd.testing.assert_frame_equal(_metrics(subset, [2, 3]), _metrics(expected, [2, 3]))
        pd.testing.assert_frame_equal(_bootstrap(subset, [3])["3"], _bootstrap(expected, [3])["3"])
        _assert_same_fit(subset, expected)
    # The results for all cells are still there
    assert len(pt.get_aa_result(adata, n_archetypes=3)["A"]) == N_CELLS


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_unchanged_data_reuse_stored_results_without_a_warning(
    dtype: Literal["float32", "float64"], no_new_fits: Callable[[], None], tmp_path: Path
) -> None:
    adata = _make_adata()
    X = np.asarray(adata.obsm["X_pca"], dtype=np.float64) / 3  # not exactly representable as float32
    adata.obsm["X_pca"] = X.astype(dtype)
    metrics = _metrics(adata, [2, 3])
    bootstrap = _bootstrap(adata, [3])
    Z = pt.get_aa_result(adata, n_archetypes=3)["Z"]
    pt.write_h5ad(adata, str(tmp_path / "results.h5ad"))
    reloaded = pt.read_h5ad(str(tmp_path / "results.h5ad"))
    renamed = adata.copy()
    renamed.obs_names = [f"renamed_{i}" for i in range(N_CELLS)]
    other_type = adata.copy()
    other_type.obsm["X_pca"] = np.asfortranarray(X, dtype="float64" if dtype == "float32" else "float32")

    no_new_fits()
    for data in (adata, reloaded, renamed, other_type):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            np.testing.assert_array_equal(_fit(data)[2], Z)
            pd.testing.assert_frame_equal(_metrics(data, [2, 3]), metrics, check_categorical=False, check_dtype=False)
            pd.testing.assert_frame_equal(
                _bootstrap(data, [3])["3"].reset_index(drop=True),
                bootstrap["3"].reset_index(drop=True),
                check_categorical=False,
                check_dtype=False,
                check_index_type=False,
            )
            pt.get_aa_result(data, n_archetypes=3)
            pt.summarize_aa_metrics(data)
            pt.plot_bootstrap_variance(data)


def test_nothing_is_stored_without_save_to_anndata() -> None:
    adata = _make_adata()
    _fit(adata)
    subset = adata[adata.obs["condition"] == "ctrl"].copy()
    stored = dict(subset.uns["AA_results"])
    A, _B, _Z, _RSS, _varexpl = _fit(subset, save_to_anndata=False)
    metrics = _metrics(subset, [3], save_to_anndata=False)
    assert len(A) == subset.n_obs
    assert metrics["varexpl"].iloc[0] != pt.get_aa_result(adata)["varexpl"]
    assert set(subset.uns) == {"AA_config", "AA_results"}
    assert all(subset.uns["AA_results"][config] is fit for config, fit in stored.items())

    without_results = _without_results(adata)
    _fit(without_results, save_to_anndata=False)
    assert set(without_results.uns) == {"AA_config"}


@pytest.mark.parametrize("same_cells", [True, False])
def test_fits_of_older_versions_are_compared_by_their_cells(same_cells: bool, no_new_fits: Callable[[], None]) -> None:
    """Fits of older versions contain the names of the cells, but neither a hash nor the number of restarts."""
    adata = _make_adata()
    _fit(adata)
    for fit in adata.uns["AA_results"].values():
        fit.pop("data_hash", None)
        fit.pop("n_restarts", None)
    if same_cells:
        no_new_fits()
        _fit(adata)
    else:
        subset = adata[adata.obs["condition"] == "ctrl"].copy()
        with pytest.warns(UserWarning, match="Fitting them again"):
            _fit(subset)
        assert len(pt.get_aa_result(subset)["A"]) == subset.n_obs


### Tables for several numbers of archetypes ###


def test_reading_tables_of_other_data_warns() -> None:
    adata = _make_adata()
    _metrics(adata, [2, 3, 4])
    _bootstrap(adata, [2, 3])
    subset = adata[adata.obs["condition"] == "ctrl"].copy()
    _metrics(subset, [2])
    _bootstrap(subset, [2])

    with pytest.warns(UserWarning, match="for 3, 4 archetypes.*`compute_selection_metrics`"):
        pt.summarize_aa_metrics(subset)
    with pytest.warns(UserWarning, match="for 3 archetypes.*`compute_bootstrap_variance`"):
        pt.plot_bootstrap_variance(subset)
    with pytest.warns(UserWarning, match="`compute_selection_metrics`"):
        pt.get_aa_metrics(subset, n_archetypes=3)
    with pytest.warns(UserWarning, match="`compute_bootstrap_variance`"):
        pt.get_aa_bootstrap(subset, n_archetypes=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pt.get_aa_metrics(subset, n_archetypes=2)
        pt.get_aa_bootstrap(subset, n_archetypes=2)
        pt.summarize_aa_metrics(adata)
        pt.plot_bootstrap_variance(adata)


def test_each_message_appears_once_per_call() -> None:
    adata = _make_adata()
    _metrics(adata, [2, 3, 4])
    for condition in ("ctrl", "case"):
        subset = adata[adata.obs["condition"] == condition].copy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _metrics(subset, [2, 3, 4])
            pt.t_ratio_significance(adata, n_iter=2, n_jobs=1, result_filters={"n_archetypes": 3})
        messages = [warning for warning in caught if "Fitting them again" in str(warning.message)]
        assert len(messages) == 1
        assert messages[0].filename == __file__  # the line of the user, not one in ParTIpy

    adata.obsm["X_pca"] = _make_adata(seed=1).obsm["X_pca"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pt.t_ratio_significance(adata, n_iter=2, n_jobs=1, result_filters={"n_archetypes": 3})
    assert len([warning for warning in caught if "`compute_archetypes`" in str(warning.message)]) == 1


### Views ###


def _delete(adata: anndata.AnnData) -> None:
    pt.delete_aa_result(adata)


def _t_ratio_significance(adata: anndata.AnnData) -> None:
    pt.t_ratio_significance(adata, n_iter=2, n_jobs=1, save_permutation_results=True)


@pytest.mark.parametrize(
    ("function", "uns_key"),
    [
        (_fit, "AA_results"),
        (lambda adata: _metrics(adata, [3]), "AA_selection_metrics"),
        (lambda adata: _bootstrap(adata, [3]), "AA_bootstrap"),
        (pt.compute_archetype_weights, "AA_cell_weights"),
        (pt.compute_t_ratio, "AA_t_ratio"),
        (_t_ratio_significance, "AA_permutation"),
        (_delete, "AA_results"),
    ],
    ids=["archetypes", "metrics", "bootstrap", "weights", "t_ratio", "permutation", "delete"],
)
def test_views_do_not_change_their_parent(function: Callable[[anndata.AnnData], Any], uns_key: str) -> None:
    adata = _make_adata()
    _metrics(adata, [3])
    _bootstrap(adata, [3])
    pt.compute_archetype_weights(adata)
    _t_ratio_significance(adata)
    before = {key: dict(adata.uns[key]) for key in adata.uns if key != "AA_config"}
    contents = copy.deepcopy(before)

    view = adata[adata.obs["condition"] == "ctrl"]
    function(view)

    for key, store in before.items():
        assert dict(adata.uns[key]).keys() == store.keys()
        assert all(adata.uns[key][config] is result for config, result in store.items()), key
    config = next(iter(before["AA_results"]))
    np.testing.assert_array_equal(before["AA_results"][config]["A"], contents["AA_results"][config]["A"])
    assert view.uns[uns_key].get(config) is not before[uns_key][config]
    assert view.n_obs == N_CELLS // 2


def test_loop_over_views_gives_the_results_of_independent_objects() -> None:
    adata = _make_adata()
    _fit(adata)
    for condition in ("ctrl", "case"):
        view = adata[adata.obs["condition"] == condition]
        expected = _without_results(view.copy())
        _fit(view)
        _fit(expected)
        _assert_same_fit(view, expected)


### Results that contain only the archetypes ###


@pytest.mark.parametrize(
    "function",
    [_fit, lambda adata: _metrics(adata, [3]), lambda adata: _bootstrap(adata, [3])],
    ids=["archetypes", "metrics", "bootstrap"],
)
def test_full_results_after_a_fit_with_archetypes_only(function: Callable[[anndata.AnnData], Any]) -> None:
    adata = _make_adata()
    Z = _fit(adata, n_restarts=3, archetypes_only=True)
    assert "A" not in pt.get_aa_result(adata)
    function(adata)
    fit = pt.get_aa_result(adata)
    assert {"A", "B", "Z", "RSS", "varexpl"}.issubset(fit)
    np.testing.assert_allclose(fit["Z"], Z, rtol=1e-5, atol=1e-6)


### Number of restarts ###


def test_more_restarts_than_stored_start_a_new_fit(no_new_fits: Callable[[], None]) -> None:
    adata = _make_adata()
    _fit(adata, n_restarts=1)
    assert pt.get_aa_result(adata)["n_restarts"] == 1
    _fit(adata, n_restarts=4)
    assert pt.get_aa_result(adata)["n_restarts"] == 4
    expected = _without_results(adata)
    _fit(expected, n_restarts=4)
    _assert_same_fit(adata, expected)

    # Fewer restarts and the default use the stored fit
    no_new_fits()
    _fit(adata, n_restarts=2)
    _fit(adata)
    assert pt.get_aa_result(adata)["n_restarts"] == 4


def test_default_number_of_restarts() -> None:
    adata = _make_adata()
    _fit(adata)
    expected = _without_results(adata)
    _fit(expected, n_restarts=5)
    assert pt.get_aa_result(adata)["n_restarts"] == 5
    _assert_same_fit(adata, expected)


def test_metrics_record_the_restarts_of_the_fit() -> None:
    adata = _make_adata()
    _fit(adata, n_restarts=2)
    assert _metrics(adata, [3])["n_restarts"].tolist() == [2]
    assert _metrics(adata, [3, 4], n_restarts=1)["n_restarts"].tolist() == [2, 1]
    metrics = _metrics(adata, [3, 4], n_restarts=4)
    assert metrics["n_restarts"].tolist() == [4, 4]
    pd.testing.assert_frame_equal(metrics, _metrics(_without_results(adata), [3, 4], n_restarts=4))
    assert pt.get_aa_result(adata, n_archetypes=3)["n_restarts"] == 4


def test_metrics_refresh_restarts_even_when_upgraded_fit_has_same_optimum() -> None:
    rng = np.random.default_rng(0)
    corners = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]], dtype=np.float32)
    X = (rng.dirichlet([0.5, 0.5, 0.5], size=N_CELLS) @ corners + rng.normal(scale=0.05, size=(N_CELLS, 3))).astype(
        np.float32
    )
    adata = _make_adata()
    adata.obsm["X_pca"] = X
    assert _metrics(adata, [3], n_restarts=1)["n_restarts"].tolist() == [1]
    _fit(adata, n_restarts=5)
    with pytest.warns(UserWarning, match="`compute_selection_metrics`"):
        pt.get_aa_metrics(adata, n_archetypes=3)
    assert _metrics(adata, [3], n_restarts=5)["n_restarts"].tolist() == [5]

    # Legacy <= 0.3.4 fits lack `n_restarts` in `AA_results`, but record it in `AA_selection_metrics`
    legacy = _without_results(adata)
    _metrics(legacy, [3], n_restarts=2)
    for fit in legacy.uns["AA_results"].values():
        fit.pop("data_hash", None)
        fit.pop("n_restarts", None)
    assert _metrics(legacy, [3], n_restarts=5)["n_restarts"].tolist() == [5]
    assert pt.get_aa_result(legacy, n_archetypes=3)["n_restarts"] == 5


def test_t_ratio_significance_works_after_archetypes_only_fit() -> None:
    adata = _make_adata()
    _fit(adata, n_restarts=1, archetypes_only=True)
    res = pt.t_ratio_significance(adata, n_iter=2, n_jobs=1)
    assert {"t_ratio_p_value", "rss_p_value"} == set(res)


def test_renamed_cells_still_warn_when_coordinates_change_later() -> None:
    adata = _make_adata()
    _fit(adata, n_restarts=1)
    adata.obs_names = [f"renamed_{i}" for i in range(N_CELLS)]
    _fit(adata)
    pt.compute_archetype_weights(adata)
    adata.obsm["X_pca"] = _make_adata(seed=1).obsm["X_pca"]
    for function in (pt.compute_archetype_weights, pt.plot_archetypes_2D):
        with pytest.warns(UserWarning, match=r"before the coordinates in `adata\.obsm\['X_pca'\]` changed"):
            function(adata)


def test_archetype_contour_plots_allow_cell_subsets_without_warning() -> None:
    adata = _make_adata()
    _fit(adata, n_restarts=1)
    _bootstrap(adata, [3])
    subset = adata[adata.obs["condition"] == "ctrl"].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pt.plot_archetypes_2D(subset, show_contours=True)
        pt.plot_archetypes_3D(subset, show_contours=True)
    adata.obsm["X_pca"] = _make_adata(seed=1).obsm["X_pca"]
    with pytest.warns(UserWarning, match="`compute_archetypes`"):
        pt.plot_archetypes_2D(adata, show_contours=True)


@pytest.mark.parametrize("force_recompute", [False, True])
def test_bootstrap_keeps_the_stored_archetypes(force_recompute: bool) -> None:
    """The function has no option for the number of restarts, so it must not replace a fit by one with fewer."""
    adata = _make_adata()
    Z = _fit(adata, n_restarts=2)[2]
    bootstrap = _bootstrap(adata, [3], force_recompute=force_recompute)["3"]
    assert pt.get_aa_result(adata)["n_restarts"] == 2
    np.testing.assert_allclose(pt.get_aa_result(adata)["Z"], Z, rtol=1e-5, atol=1e-6)
    columns = [f"X_pca_{dim}" for dim in range(N_DIMS)]
    np.testing.assert_allclose(bootstrap.loc[bootstrap["reference"], columns], Z, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("function", [pt.compute_archetypes, pt.compute_selection_metrics])
def test_invalid_number_of_restarts(function: Callable[..., Any]) -> None:
    adata = _make_adata()
    argument = {"n_archetypes": 3} if function is pt.compute_archetypes else {"n_archetypes_list": [3]}
    with pytest.raises(ValueError, match="n_restarts"):
        function(adata, n_restarts=0, **argument)


### Results that depend on replaced archetypes ###


def test_results_of_replaced_archetypes_are_removed() -> None:
    adata = _make_adata()
    _fit(adata, n_restarts=1)
    _bootstrap(adata, [3])
    pt.compute_archetype_weights(adata)
    _t_ratio_significance(adata)

    # The same archetypes: everything stays
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _fit(adata, n_restarts=1, force_recompute=True)
    assert {"AA_cell_weights", "AA_t_ratio", "AA_permutation"}.issubset(adata.uns)

    # Other archetypes
    adata.obsm["X_pca"] = _make_adata(seed=1).obsm["X_pca"]
    with pytest.warns(UserWarning, match="Removed .*cell weights, t-ratio, permutation results"):
        _fit(adata)
    assert not {"AA_cell_weights", "AA_t_ratio", "AA_permutation"}.intersection(adata.uns)
    with pytest.raises(ValueError, match="compute_archetype_weights"):
        pt.compute_archetype_expression(adata)
    # Bootstrap results contain their own reference, so they stay until they are computed again
    with pytest.warns(UserWarning, match="`compute_bootstrap_variance`"):
        pt.get_aa_bootstrap(adata)
    pd.testing.assert_frame_equal(_bootstrap(adata, [3])["3"], _bootstrap(_without_results(adata), [3])["3"])


def test_only_results_of_the_replaced_configuration_are_removed() -> None:
    adata = _make_adata()
    for k in (3, 4):
        _fit(adata, n_archetypes=k, n_restarts=1)
        pt.compute_archetype_weights(adata, result_filters={"n_archetypes": k})
    adata.obsm["X_pca"] = _make_adata(seed=1).obsm["X_pca"]
    _fit(adata, n_archetypes=3)
    assert [config.n_archetypes for config in adata.uns["AA_cell_weights"]] == [4]


### Archetypes that are used with other data ###


def test_stored_archetypes_can_be_used_for_a_subset_but_not_for_new_coordinates() -> None:
    adata = _make_adata()
    _fit(adata)
    subset = adata[adata.obs["condition"] == "ctrl"].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pt.compute_archetype_weights(subset)
        assert pt.get_aa_cell_weights(subset).shape == (subset.n_obs, 3)
    with pytest.warns(UserWarning, match="`compute_archetypes`"):
        pt.compute_t_ratio(subset)
    # The rows of `A` belong to other cells
    with pytest.warns(UserWarning, match=f"for {N_CELLS} cells, but `adata` now has {N_CELLS // 2}"):
        pt.get_aa_result(subset)
    with pytest.warns(UserWarning, match="another order"):
        pt.get_aa_result(adata[::-1].copy())

    pt.compute_archetype_weights(adata)
    adata.obsm["X_pca"] = _make_adata(seed=1).obsm["X_pca"]
    for function in (pt.compute_archetype_expression, pt.compute_archetype_weights, pt.plot_archetypes_2D):
        with pytest.warns(UserWarning, match=r"before the coordinates in `adata\.obsm\['X_pca'\]` changed"):
            function(adata)


### Cell weights ###


@pytest.mark.parametrize("change", ["order", "subset", "same number of cells"])
def test_weights_of_other_cells_are_refused(change: str) -> None:
    adata = _make_adata()
    _fit(adata)
    subset = adata[: N_CELLS // 2].copy()
    pt.compute_archetype_weights(adata)
    pt.compute_archetype_weights(subset)
    if change == "order":
        other = adata[::-1].copy()
    elif change == "subset":
        other = adata[: N_CELLS // 2].copy()
    else:
        other = adata[N_CELLS // 2 :].copy()
        other.uns["AA_cell_weights"] = subset.uns["AA_cell_weights"]

    for function in (
        pt.get_aa_cell_weights,
        pt.compute_archetype_expression,
        lambda data: pt.compute_meta_enrichment(data, "condition"),
    ):
        with pytest.raises(ValueError, match="Run `compute_archetype_weights` again"):
            function(other)
    pt.compute_archetype_weights(other)
    assert pt.get_aa_cell_weights(other).shape == (other.n_obs, 3)
    pt.compute_archetype_expression(other)


def test_weights_survive_a_round_trip_and_are_returned_as_an_array(tmp_path: Path) -> None:
    adata = _make_adata()
    _fit(adata)
    pt.compute_archetype_weights(adata)
    computed = pt.compute_archetype_weights(adata, save_to_anndata=False)
    pt.write_h5ad(adata, str(tmp_path / "weights.h5ad"))
    for data in (adata, pt.read_h5ad(str(tmp_path / "weights.h5ad"))):
        weights = pt.get_aa_cell_weights(data)
        assert isinstance(weights, np.ndarray) and weights.dtype == np.float32
        assert weights.flags.c_contiguous  # as computed: products would be rounded differently otherwise
        np.testing.assert_array_equal(weights, computed)
        weights[:] = 0.0  # a copy: the stored weights stay as they are
        np.testing.assert_array_equal(pt.get_aa_cell_weights(data), computed)


def test_weights_of_older_versions_are_compared_with_the_cells_of_the_fit() -> None:
    adata = _make_adata()
    _fit(adata)
    weights = pt.compute_archetype_weights(adata, save_to_anndata=False)
    config = next(iter(adata.uns["AA_results"]))
    assert isinstance(config, ArchetypeConfig)
    assert weights is not None
    adata.uns["AA_cell_weights"] = {config: weights}  # without the names of the cells
    np.testing.assert_array_equal(pt.get_aa_cell_weights(adata), weights)
    assert pt.get_aa_cell_weights(adata) is not weights
    pt.compute_archetype_expression(adata)
    for other in (adata[:50].copy(), adata[::-1].copy()):
        with pytest.raises(ValueError, match="Run `compute_archetype_weights` again"):
            pt.compute_archetype_expression(other)

    # Weights of some cells, computed from the archetypes of all cells: only their number can be compared
    subset = adata[:50].copy()
    subset.uns["AA_cell_weights"] = {config: weights[:50]}
    np.testing.assert_array_equal(pt.get_aa_cell_weights(subset), weights[:50])
    del subset.uns["AA_results"]
    np.testing.assert_array_equal(pt.get_aa_cell_weights(subset), weights[:50])
    with pytest.raises(ValueError, match="Run `compute_archetype_weights` again"):
        pt.get_aa_cell_weights(subset[:20].copy())
