from __future__ import annotations

import os
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numba
from threadpoolctl import ThreadpoolController

_TLS = threading.local()

_THREADING_LAYER_INITIALIZED = False
_FORKED_AFTER_PARALLEL_INIT = False


def _probe_numba_layer() -> str | None:
    """Return the active Numba threading layer if already initialized, without starting it."""
    global _THREADING_LAYER_INITIALIZED
    try:
        layer = str(numba.threading_layer())
        _THREADING_LAYER_INITIALIZED = True
        return layer
    except ValueError:
        return None


def _on_before_fork() -> None:
    _probe_numba_layer()


def _on_after_fork_in_child() -> None:
    global _FORKED_AFTER_PARALLEL_INIT, _TLS
    if _THREADING_LAYER_INITIALIZED:
        _FORKED_AFTER_PARALLEL_INIT = True
    _TLS = threading.local()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_on_before_fork,
        after_in_child=_on_after_fork_in_child,
    )


def _init_macos_numba_threading_layer() -> None:
    """Prevent macOS dual-libomp SIGSEGV when PyTorch's wheel-bundled libomp.dylib coexists with Numba."""
    global _THREADING_LAYER_INITIALIZED
    if sys.platform != "darwin" or _probe_numba_layer() is not None:
        return
    cfg_layer = str(getattr(numba.config, "THREADING_LAYER", "default"))
    if cfg_layer not in ("default", "threadsafe"):
        return
    if "torch" in sys.modules:
        has_torch_bundled_omp = any(
            "/torch/" in str(getattr(lib_ctl, "filepath", "")).replace("\\", "/")
            for lib_ctl in ThreadpoolController().lib_controllers
            if getattr(lib_ctl, "user_api", None) == "openmp"
        )
        if has_torch_bundled_omp:
            numba.config.THREADING_LAYER_PRIORITY = ["tbb", "workqueue", "omp"]
            return
    numba.get_num_threads()
    _THREADING_LAYER_INITIALIZED = True


_init_macos_numba_threading_layer()


def _can_use_numba_parallel(n_work: int, min_work: int = 8192) -> bool:
    """Return True iff problem size warrants parallel dispatch, >1 Numba thread is allowed, and layer is fork/thread-safe.

    Note: POSIX ``os.fork()`` safety on macOS Apple Accelerate applies to the Numba-backed solvers
    (``projected_gradients``, ``frank_wolfe``, and ``active_set``); legacy ``regularized_nnls`` invokes
    SciPy/LAPACK ``lstsq``, so multiprocessing with ``regularized_nnls`` on macOS should use ``"spawn"``.
    """
    global _THREADING_LAYER_INITIALIZED
    if _FORKED_AFTER_PARALLEL_INIT or n_work < min_work:
        return False
    if threading.current_thread() is not threading.main_thread():
        if str(getattr(numba.config, "THREADING_LAYER", "")) == "workqueue":
            return False
        layer = _probe_numba_layer()
        if layer is None or layer == "workqueue":
            return False
    n_threads = int(numba.get_num_threads())
    _THREADING_LAYER_INITIALIZED = True
    return n_threads > 1


def _set_controlled_libs(controllers: list[tuple[Any, int]], target: int) -> None:
    for lib_ctl, _ in controllers:
        lib_ctl.set_num_threads(target)


@contextmanager
def _capped_threadpool_limits(max_threads: int) -> Iterator[None]:
    """Cap native BLAS (main-thread-owned) and OpenMP/Numba (thread-local) threadpools without leaks."""
    global _THREADING_LAYER_INITIALIZED

    cap = max(int(max_threads), 1)
    is_main = threading.current_thread() is threading.main_thread()

    cur_nb: int | None = None
    if not _FORKED_AFTER_PARALLEL_INIT:
        # Touch Numba BEFORE inspecting loaded libraries so any lazy OpenMP/TBB runtime is already loaded (M1).
        cur_nb = int(numba.get_num_threads())
        _THREADING_LAYER_INITIALIZED = True

    caps: list[int] | None = getattr(_TLS, "caps", None)
    if not caps:
        ctl = ThreadpoolController()
        ext_vals: list[int] = []
        controlled: list[tuple[Any, int]] = []
        for lib_ctl in ctl.lib_controllers:
            n_cur = lib_ctl.get_num_threads()
            if n_cur is not None and int(n_cur) >= 1:
                n_int = int(n_cur)
                ext_vals.append(n_int)
                # OpenBLAS pthreads binds thread-count control to the first pthread calling openblas_set_num_threads;
                # mutating user_api=="blas" from ephemeral worker threads hijacks ownership and prevents restoration.
                if is_main or getattr(lib_ctl, "user_api", None) == "openmp":
                    controlled.append((lib_ctl, n_int))
        caps = []
        _TLS.caps = caps
        _TLS.ext_min = min(ext_vals) if ext_vals else None
        _TLS.controlled = controlled
        _TLS.saved_nb = cur_nb

    caps.append(cap)
    req_cap = min(caps)
    ext_min: int | None = _TLS.ext_min
    target = min(ext_min, req_cap) if ext_min is not None else req_cap

    controlled_libs: list[tuple[Any, int]] = _TLS.controlled
    _set_controlled_libs(controlled_libs, target)

    saved_nb: int | None = _TLS.saved_nb
    if saved_nb is not None:
        numba.set_num_threads(max(min(int(saved_nb), target), 1))

    try:
        yield
    finally:
        if cap in caps:
            caps.remove(cap)
        if caps:
            next_req = min(caps)
            next_target = min(ext_min, next_req) if ext_min is not None else next_req
            _set_controlled_libs(controlled_libs, next_target)
            if saved_nb is not None:
                numba.set_num_threads(max(min(int(saved_nb), next_target), 1))
        else:
            for lib_ctl, orig_n in controlled_libs:
                lib_ctl.set_num_threads(orig_n)
            if saved_nb is not None:
                numba.set_num_threads(int(saved_nb))
            _TLS.controlled = []
            _TLS.ext_min = None
            _TLS.saved_nb = None
