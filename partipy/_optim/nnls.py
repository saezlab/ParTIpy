"""Regularized nonnegative least-squares solver (Cutler & Breiman, Technometrics 1994)."""

import numpy as np
from scipy.optimize import lsq_linear, nnls

from partipy.schema import LAMBDA


def _solve_nnls_checked(M: np.ndarray, b: np.ndarray, maxiter: int) -> np.ndarray:
    """Solve min_{x >= 0} ||M x - b||_2 with KKT verification and BVLS fallback for SciPy < 1.16 nnls defects."""
    sol: np.ndarray | None = None
    try:
        cand = nnls(A=M, b=b, maxiter=maxiter)[0]
        if np.all(np.isfinite(cand)) and float(np.min(cand)) >= 0.0:
            r = b - M @ cand
            w = M.T @ r
            abs_M_T = np.abs(M).T
            kkt_tol_vec = 1e-8 * (abs_M_T @ np.abs(r)) + 1e-12 * (abs_M_T @ np.abs(b)) + 1e-300
            active = cand > 0.0
            dual_ok = bool(np.all(w <= kkt_tol_vec))
            compl_ok = (not bool(np.any(active))) or bool(np.all(np.abs(w[active]) <= kkt_tol_vec[active]))
            if dual_ok and compl_ok:
                sol = cand
    except (RuntimeError, np.linalg.LinAlgError):
        sol = None
    if sol is None:
        res = lsq_linear(M, b, bounds=(0.0, np.inf), method="bvls", tol=1e-12, max_iter=max(maxiter * 4, 200))
        sol = np.maximum(np.asarray(res.x, dtype=np.float64), 0.0)
    return sol


def _compute_A_regularized_nnls(
    X: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray | None = None,
    derivative_max_iter: int | np.int32 | None = None,
    line_search_max_iter: int | np.int32 | None = None,
    rel_tol_ls: float | np.float32 | None = None,
    rel_tol_conv: float | np.float32 | None = None,
) -> np.ndarray:
    del A, derivative_max_iter, line_search_max_iter, rel_tol_ls, rel_tol_conv
    Z64 = np.asarray(Z, dtype=np.float64)
    z_mean = Z64.mean(axis=0, keepdims=True)
    X64 = np.asarray(X, dtype=np.float64) - z_mean
    Z_c64 = Z64 - z_mean
    n_samples, n_feat = X64.shape
    k_dim = Z_c64.shape[0]
    inv_sqrt_d = 1.0 / np.sqrt(float(max(n_feat, 1)))
    scale_a = float(np.linalg.norm(Z_c64)) / np.sqrt(float(max(Z_c64.size, 1)))

    Zt_pad = np.empty((n_feat + 1, k_dim), dtype=np.float64)
    Zt_pad[:n_feat, :] = Z_c64.T
    b_pad = np.empty(n_feat + 1, dtype=np.float64)
    A_out = np.empty((n_samples, k_dim), dtype=np.float64)
    max_nnls_iter = 5 * k_dim
    uni = 1.0 / float(max(k_dim, 1))

    for n in range(n_samples):
        row_rms = float(np.linalg.norm(X64[n])) * inv_sqrt_d
        s_n = max(scale_a, row_rms)
        lam_n = LAMBDA * s_n if s_n > 1e-300 else float(LAMBDA)
        Zt_pad[n_feat, :] = lam_n
        b_pad[:n_feat] = X64[n]
        b_pad[n_feat] = lam_n
        sol = _solve_nnls_checked(M=Zt_pad, b=b_pad, maxiter=max_nnls_iter)
        rsum = float(sol.sum())
        if rsum > 0.0:
            A_out[n, :] = sol / rsum
        else:
            A_out[n, :] = uni
    return A_out.astype(np.float32)


def _compute_B_regularized_nnls(
    X: np.ndarray,
    WX: np.ndarray,
    A: np.ndarray,
    B: np.ndarray | None = None,
    alpha: np.ndarray | None = None,
    derivative_max_iter: int | np.int32 | None = None,
    line_search_max_iter: int | np.int32 | None = None,
    rel_tol_ls: float | np.float32 | None = None,
    rel_tol_conv: float | np.float32 | None = None,
    *,
    b_stats: tuple[np.ndarray, np.ndarray, np.float64] | None = None,
    **_extra: object,
) -> np.ndarray:
    del derivative_max_iter, line_search_max_iter, rel_tol_ls, rel_tol_conv, b_stats, _extra
    assert (WX.shape[0] == A.shape[0]) and (WX.shape[1] == X.shape[1])
    if B is not None:
        assert (B.shape[0] == A.shape[1]) and (B.shape[1] == X.shape[0])

    X64 = np.asarray(X, dtype=np.float64)
    x_mean = X64.mean(axis=0, keepdims=True)
    Xc64 = X64 - x_mean
    Z = np.linalg.lstsq(a=np.asarray(A, dtype=np.float64), b=np.asarray(WX, dtype=np.float64), rcond=None)[0]
    n_dict, n_feat = Xc64.shape
    k_dim = Z.shape[0]
    inv_sqrt_d = 1.0 / np.sqrt(float(max(n_feat, 1)))
    rms_xc = float(np.linalg.norm(Xc64)) / np.sqrt(float(max(Xc64.size, 1)))

    Xt_pad = np.empty((n_feat + 1, n_dict), dtype=np.float64)
    b_pad = np.empty(n_feat + 1, dtype=np.float64)
    B_out = np.empty((k_dim, n_dict), dtype=np.float64)
    max_nnls_iter = 5 * n_dict
    uni = 1.0 / float(max(n_dict, 1))
    x_mean_1d = x_mean.ravel()

    if alpha is None:
        Xt_pad[:n_feat, :] = Xc64.T
    for k in range(k_dim):
        ak = 1.0 if alpha is None else float(alpha[k])
        if alpha is not None:
            Xt_pad[:n_feat, :] = ak * Xc64.T
        zk_c = Z[k] - ak * x_mean_1d
        s_k = max(abs(ak) * rms_xc, float(np.linalg.norm(zk_c)) * inv_sqrt_d)
        lam_k = LAMBDA * s_k if s_k > 1e-300 else float(LAMBDA)
        Xt_pad[n_feat, :] = lam_k
        b_pad[:n_feat] = zk_c
        b_pad[n_feat] = lam_k
        sol = _solve_nnls_checked(M=Xt_pad, b=b_pad, maxiter=max_nnls_iter)
        rsum = float(sol.sum())
        if rsum > 0.0:
            B_out[k, :] = sol / rsum
        else:
            B_out[k, :] = uni
    return B_out.astype(np.float32)
