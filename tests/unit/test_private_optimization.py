import numpy as np
import pytest
from partipy.arch import AA
from partipy.optim import (
    _compute_A_active_set,
    _compute_A_frank_wolfe,
    _compute_A_projected_gradients,
    _compute_A_regularized_nnls,
)
from partipy.simulate import simulate_archetypes
from partipy.utils import compute_relative_rowwise_l2_distance

compute_a_functions = [
    _compute_A_regularized_nnls,
    _compute_A_projected_gradients,
    _compute_A_frank_wolfe,
    _compute_A_active_set,
]


@pytest.mark.parametrize(
    "n_archetypes, n_dimensions",
    [(n_a, n_d) for n_a in range(3, 8, 2) for n_d in range(4, 13, 2) if n_a <= n_d],
)
@pytest.mark.parametrize("n_samples", [100, 1_000, 10_000])
@pytest.mark.parametrize("compute_a_algorithm", compute_a_functions)
def test_that_archetypal_weights_can_be_identified(
    n_archetypes: int,
    n_dimensions: int,
    n_samples: int,
    compute_a_algorithm,
) -> None:
    X, A, Z = simulate_archetypes(
        n_samples=n_samples,
        n_archetypes=n_archetypes,
        n_dimensions=n_dimensions,
        noise_std=0.0,
        seed=42,
    )

    # important as the optimization expects this datatypes, otherwise get a numba.core.errors.TypingError
    X, A, Z = X.astype(np.float32), A.astype(np.float32), Z.astype(np.float32)

    rng = np.random.default_rng(42)
    A_init = -np.log(rng.random((n_samples, n_archetypes), dtype=np.float32))
    A_init /= np.sum(A_init, axis=1, keepdims=True)

    A_approx = compute_a_algorithm(X=X, Z=Z, A=A_init)

    assert np.all(np.isclose(A_approx.sum(axis=1), 1, atol=1e-3))
    assert np.mean(compute_relative_rowwise_l2_distance(A, A_approx)) < 0.10


@pytest.mark.github_actions
def test_regularized_nnls_falls_back_when_scipy_reports_a_singular_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    X, _, _ = simulate_archetypes(n_samples=60, n_archetypes=3, n_dimensions=4, noise_std=0.05, seed=42)
    expected = AA(n_archetypes=3, optim="regularized_nnls", max_iter=20).fit(X)

    def raise_singular(*args: object, **kwargs: object) -> None:
        raise np.linalg.LinAlgError("Matrix is singular.")  # what SciPy 1.13 and 1.14 do when cells are duplicated

    monkeypatch.setattr("partipy._optim.nnls.nnls", raise_singular)
    result = AA(n_archetypes=3, optim="regularized_nnls", max_iter=20).fit(X)
    np.testing.assert_allclose(result.Z, expected.Z, atol=1e-4)
