import numpy as np
from numba import jit

from .optim import _compute_A_projected_gradients


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _euclidean_dist_to_point(X: np.ndarray, point: np.ndarray) -> np.ndarray:
    n_samples, n_features = X.shape
    out = np.empty(n_samples, dtype=np.float64)
    for i in range(n_samples):
        acc = np.float64(0.0)
        for d in range(n_features):
            diff = np.float64(X[i, d]) - np.float64(point[d])
            acc += diff * diff
        out[i] = np.sqrt(acc)
    return out


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _sq_euclidean_dist_to_point(X: np.ndarray, point: np.ndarray) -> np.ndarray:
    n_samples, n_features = X.shape
    out = np.empty(n_samples, dtype=np.float64)
    for i in range(n_samples):
        acc = np.float64(0.0)
        for d in range(n_features):
            diff = np.float64(X[i, d]) - np.float64(point[d])
            acc += diff * diff
        out[i] = acc
    return out


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _argmax_allowed_distance(sum_dists: np.ndarray, zero_count: np.ndarray) -> int:
    n_samples = sum_dists.shape[0]
    best_idx = -1
    best_val = np.float64(-1.0)
    for i in range(n_samples):
        if zero_count[i] == 0:
            val = sum_dists[i]
            if best_idx == -1 or val > best_val:
                best_val = val
                best_idx = i
    if best_idx == -1:
        best_idx = int(np.argmax(sum_dists))
    return best_idx


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _project_onto_segment_2(X: np.ndarray, z0: np.ndarray, z1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form convex projection of X onto segment [z0, z1] (k=2)."""
    n_samples, n_features = X.shape
    A = np.empty((n_samples, 2), dtype=np.float32)
    sq_res = np.empty(n_samples, dtype=np.float64)

    seg = np.empty(n_features, dtype=np.float64)
    seg_len_sq = np.float64(0.0)
    for d in range(n_features):
        vd = np.float64(z1[d]) - np.float64(z0[d])
        seg[d] = vd
        seg_len_sq += vd * vd

    if seg_len_sq <= np.float64(1e-24):
        for i in range(n_samples):
            A[i, 0] = np.float32(1.0)
            A[i, 1] = np.float32(0.0)
            acc = np.float64(0.0)
            for d in range(n_features):
                diff = np.float64(X[i, d]) - np.float64(z0[d])
                acc += diff * diff
            sq_res[i] = acc
        return A, sq_res

    inv_len_sq = np.float64(1.0) / seg_len_sq
    for i in range(n_samples):
        dot_xv = np.float64(0.0)
        for d in range(n_features):
            dot_xv += (np.float64(X[i, d]) - np.float64(z0[d])) * seg[d]
        t = dot_xv * inv_len_sq
        if t < np.float64(0.0):
            t = np.float64(0.0)
        elif t > np.float64(1.0):
            t = np.float64(1.0)
        A[i, 0] = np.float32(np.float64(1.0) - t)
        A[i, 1] = np.float32(t)
        acc = np.float64(0.0)
        for d in range(n_features):
            proj_d = np.float64(z0[d]) + t * seg[d]
            diff = np.float64(X[i, d]) - proj_d
            acc += diff * diff
        sq_res[i] = acc
    return A, sq_res


@jit(nopython=True, cache=True, fastmath=True, nogil=True)  # pragma: no cover
def _row_sq_residuals_AZ(X: np.ndarray, A: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Compute per-row ||x_i - a_i^T Z||_2^2 in L1-cached blocks without full N x D temporaries."""
    n_samples, n_features = X.shape
    k_dim = Z.shape[0]
    out = np.empty(n_samples, dtype=np.float64)
    if n_features == 1:
        for i in range(n_samples):
            az = np.float32(0.0)
            for k in range(k_dim):
                az += A[i, k] * Z[k, 0]
            diff = np.float64(X[i, 0]) - np.float64(az)
            out[i] = diff * diff
        return out
    block_size = 512
    for start in range(0, n_samples, block_size):
        end = start + block_size
        if end > n_samples:
            end = n_samples
        rows = end - start
        if rows == 1:
            acc1 = np.float64(0.0)
            for d in range(n_features):
                az_d = np.float32(0.0)
                for k in range(k_dim):
                    az_d += A[start, k] * Z[k, d]
                diff = np.float64(X[start, d]) - np.float64(az_d)
                acc1 += diff * diff
            out[start] = acc1
        else:
            AZ_block = np.dot(A[start:end], Z)
            for i in range(rows):
                acc = np.float64(0.0)
                for d in range(n_features):
                    diff = np.float64(X[start + i, d]) - np.float64(AZ_block[i, d])
                    acc += diff * diff
                out[start + i] = acc
    return out


def _construct_B_from_indices(X: np.ndarray, indices: list) -> np.ndarray:
    n_samples = X.shape[0]
    B = np.zeros((len(indices), n_samples), dtype=np.float32)
    for arch_idx in range(len(indices)):
        B[arch_idx, indices[arch_idx]] = 1.0
    return np.ascontiguousarray(B, dtype=np.float32)


def _init_A(n_samples: int, n_archetypes: int, seed: int, epsilon: float = 1e-9) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = -np.log(rng.random((n_samples, n_archetypes), dtype=np.float32) + np.float32(epsilon))
    A /= np.sum(A, axis=1, keepdims=True)
    return np.ascontiguousarray(A, dtype=np.float32)


def _init_uniform(
    X: np.ndarray,
    n_archetypes: int,
    seed: int = 42,
    return_indices: bool = False,
) -> np.ndarray | tuple[np.ndarray, list[int]]:
    """Random selection of data points from X to form initial archetypes.

    Parameters
    ----------
    X : numpy 2d-array
        Data matrix with shape (n_samples, n_features).
    n_archetypes : int
        Number of candidate archetypes to extract.
    seed : int
        Seed for reproducibility.

    Returns
    -------
    B : numpy 2d-array
        Matrix B with shape (n_archetypes, n_samples).
    """
    assert n_archetypes >= 2, f"n_archetypes must be at least 2, got {n_archetypes}."
    X = np.ascontiguousarray(X, dtype=np.float32)
    n_samples, _ = X.shape
    rng = np.random.default_rng(seed=seed)
    selected_indices = [int(i) for i in rng.choice(a=n_samples, size=n_archetypes, replace=False)]
    B = _construct_B_from_indices(X=X, indices=selected_indices)
    if return_indices:
        return B, selected_indices
    return B


def _init_furthest_sum(
    X: np.ndarray, n_archetypes: int, seed: int = 42, return_indices: bool = False
) -> np.ndarray | tuple[np.ndarray, list[int]]:
    """Incremental O(N D) FurthestSum initialization for archetypes.

    Reference: M. Mørup and L. K. Hansen, “Archetypal analysis for machine learning and data mining,” Neurocomputing, vol. 80, pp. 54-63, Mar. 2012, doi: https://doi.org/10.1016/j.neucom.2011.06.033.

    Parameters
    ----------
    X : numpy 2d-array
        Data matrix with shape (n_samples, n_features).
    n_archetypes : int
        Number of candidate archetypes to extract.
    seed : int
        Seed for reproducibility.

    Returns
    -------
    B : numpy 2d-array
        Matrix B with shape (n_archetypes, n_samples).
    """
    assert n_archetypes >= 2, f"n_archetypes must be at least 2, got {n_archetypes}."
    X = np.ascontiguousarray(X, dtype=np.float32)
    n_samples, _ = X.shape
    rng = np.random.default_rng(seed=seed)

    first_idx = int(rng.choice(n_samples, size=1)[0])
    selected_indices: list[int] = [first_idx]
    d0 = _euclidean_dist_to_point(X, X[first_idx])
    dist_queue: list[np.ndarray] = [d0]
    sum_dists = d0.copy()
    zero_count = (d0 <= 0.0).astype(np.int32)

    for step in range(1, n_archetypes + 11):
        if step > (n_archetypes - 1):
            selected_indices.pop(0)
            d_dropped = dist_queue.pop(0)
            sum_dists -= d_dropped
            zero_count -= (d_dropped <= 0.0).astype(np.int32)

        next_idx = _argmax_allowed_distance(sum_dists, zero_count)
        selected_indices.append(next_idx)
        if step < (n_archetypes + 10):
            d_new = _euclidean_dist_to_point(X, X[next_idx])
            dist_queue.append(d_new)
            sum_dists += d_new
            zero_count += (d_new <= 0.0).astype(np.int32)

    B = _construct_B_from_indices(X=X, indices=selected_indices)
    if return_indices:
        return B, selected_indices
    return B


def _init_plus_plus(
    X: np.ndarray,
    n_archetypes: int,
    seed: int = 42,
    return_indices: bool = False,
    epsilon: float = 1e-9,
) -> np.ndarray | tuple[np.ndarray, list[int]]:
    """Archetypal++ initialization with exact k=2 segment projection and warm-started convex weights.

    Reference: Mair, S., Sjölund, J., 2024. Archetypal Analysis++: Rethinking the Initialization Strategy. doi: https://doi.org/10.48550/arXiv.2301.13748

    Parameters
    ----------
    X : numpy 2d-array
        Data matrix with shape (n_samples, n_features).
    n_archetypes : int
        Number of candidate archetypes to extract.
    seed : int
        Seed for reproducibility.

    Returns
    -------
    B : numpy 2d-array
        Matrix B with shape (n_archetypes, n_samples).
    """
    assert n_archetypes >= 2, f"n_archetypes must be at least 2, got {n_archetypes}."
    X = np.ascontiguousarray(X, dtype=np.float32)
    n_samples, _ = X.shape
    rng = np.random.default_rng(seed=seed)

    first_idx = int(rng.choice(n_samples, size=1)[0])
    selected_indices: list[int] = [first_idx]
    A_prev: np.ndarray | None = None

    for step in range(1, n_archetypes):
        if step == 1:
            sq_res = _sq_euclidean_dist_to_point(X, X[selected_indices[0]])
        elif step == 2:
            A_prev, sq_res = _project_onto_segment_2(X, X[selected_indices[0]], X[selected_indices[1]])
        else:
            Z = np.ascontiguousarray(X[selected_indices, :], dtype=np.float32)
            assert A_prev is not None
            A_warm = np.empty((n_samples, step), dtype=np.float32)
            A_warm[:, : step - 1] = A_prev * np.float32(1.0 - 1e-3)
            A_warm[:, step - 1] = np.float32(1e-3)
            A_prev = _compute_A_projected_gradients(X=X, Z=Z, A=A_warm)
            sq_res = _row_sq_residuals_AZ(X, A_prev, Z)

        p = np.asarray(sq_res, dtype=np.float64) + float(epsilon)
        if step < n_samples:
            p[selected_indices] = 0.0
        p_sum = float(p.sum())
        if p_sum <= 0.0:
            p = np.ones(n_samples, dtype=np.float64)
            if step < n_samples:
                p[selected_indices] = 0.0
            p /= p.sum()
        else:
            p /= p_sum
        selected_indices.append(int(rng.choice(a=n_samples, size=1, p=p)[0]))

    B = _construct_B_from_indices(X=X, indices=selected_indices)
    if return_indices:
        return B, selected_indices
    return B
