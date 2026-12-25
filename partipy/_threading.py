from __future__ import annotations

import numbers
import os
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numba
from threadpoolctl import ThreadpoolController

# Numba's threads can crash Python on macOS: its OpenMP layer clashes with the OpenMP library that PyTorch bundles, and
# its workqueue layer aborts when two Python threads use it at the same time. Numba starts them even when it only loads a
# function that contains parallel code, so on macOS all kernels are compiled without it.
_NUMBA_PARALLEL = sys.platform != "darwin"

_TLS = threading.local()

_THREADING_LAYER_INITIALIZED = False
_FORKED = False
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
    global _FORKED, _FORKED_AFTER_PARALLEL_INIT, _TLS
    _FORKED = True
    if _THREADING_LAYER_INITIALIZED:
        _FORKED_AFTER_PARALLEL_INIT = True
    _TLS = threading.local()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_on_before_fork,
        after_in_child=_on_after_fork_in_child,
    )


def _can_use_numba_parallel(n_work: int, min_work: int = 8192) -> bool:
    """Return True iff problem size warrants parallel dispatch, >1 Numba thread is allowed, and layer is fork/thread-safe.

    Always False on macOS (see ``_NUMBA_PARALLEL``). If it returns True and there are few CPU cores, it also limits
    OpenBLAS to one thread (see ``_limit_openblas_if_cores_are_scarce``).

    Note: POSIX ``os.fork()`` safety on macOS Apple Accelerate applies to the Numba-backed solvers
    (``projected_gradients``, ``frank_wolfe``, and ``active_set``); legacy ``regularized_nnls`` invokes
    SciPy/LAPACK ``lstsq``, so multiprocessing with ``regularized_nnls`` on macOS should use ``"spawn"``.
    """
    global _THREADING_LAYER_INITIALIZED
    if not _NUMBA_PARALLEL or _FORKED_AFTER_PARALLEL_INIT or n_work < min_work:
        return False
    if threading.current_thread() is not threading.main_thread():
        if str(getattr(numba.config, "THREADING_LAYER", "")) == "workqueue":
            return False
        layer = _probe_numba_layer()
        if layer is None or layer == "workqueue":
            return False
    n_threads = int(numba.get_num_threads())
    _THREADING_LAYER_INITIALIZED = True
    if n_threads > 1 and _probe_numba_layer() == "omp":  # idle threads of the other layers do not block a core
        _limit_openblas_if_cores_are_scarce(n_threads)
    return n_threads > 1


def _available_cores_for_threads() -> int:
    """Return how many cores the threads of this process may use."""
    # Numba counts the cores when it is imported. Later, OpenMP may have pinned the main thread to one of them
    # (OMP_PROC_BIND), and _available_cpu_count() would return 1.
    return _cap_by_slurm(int(getattr(numba.config, "NUMBA_DEFAULT_NUM_THREADS", 1)))


def _limit_openblas_if_cores_are_scarce(n_threads: int, library: str = "") -> None:
    """Give OpenBLAS one thread until ``_capped_threadpool_limits`` ends, if there are too few cores for all threads.

    Numba's OpenMP layer and every copy of OpenBLAS have their own threads (the wheels of NumPy and SciPy contain one
    copy each). After a call, these threads keep their cores busy for up to 0.1 s, in case that new work arrives. A fit
    switches between the libraries much faster than that. With too few cores, waiting threads would therefore block the
    working ones, which made fits many times slower. All of them use the calling thread, so two libraries with
    ``n_threads`` threads each need ``2 * n_threads - 1`` cores, and three need ``3 * n_threads - 2``.

    MKL and OpenBLAS with OpenMP do not have this problem, and one thread would slow them down. ``library`` limits only
    copies of OpenBLAS with this text in their file path. Use it for NumPy's copy: robust fits use this copy, SciPy's
    copy, and Numba in every iteration, so there have to be enough cores for three libraries.
    """
    n_threads = min(n_threads, getattr(_TLS, "target", None) or n_threads)
    n_libraries = 3 if library else 2
    if _available_cores_for_threads() < n_libraries * (n_threads - 1) + 1:
        for lib_ctl, _ in getattr(_TLS, "controlled", []):
            if (
                lib_ctl.internal_api == "openblas"
                and lib_ctl.threading_layer == "pthreads"
                and library in (lib_ctl.filepath or "")
            ):
                lib_ctl.set_num_threads(1)


def _python_thread_count(n_work: int, min_work: int) -> int:
    """Return how many Python threads may run a ``nogil`` kernel on macOS, where Numba's threads are never used.

    Follows ``_capped_threadpool_limits`` and ``NUMBA_NUM_THREADS``. Returns 1 outside of ``_capped_threadpool_limits``,
    below ``min_work``, outside the main thread, in forked child processes, while Python shuts down, and on all other
    systems.
    """
    caps: list[int] | None = getattr(_TLS, "caps", None)
    main_thread = threading.main_thread()
    is_main = threading.current_thread() is main_thread and main_thread.is_alive()  # not alive during the shutdown
    if _NUMBA_PARALLEL or _FORKED or n_work < min_work or not is_main or not caps:
        return 1
    limits = [*caps, int(getattr(numba.config, "NUMBA_NUM_THREADS", 1))]
    if _TLS.ext_min is not None:
        limits.append(_TLS.ext_min)
    return min(limits)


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
    if _NUMBA_PARALLEL and not _FORKED_AFTER_PARALLEL_INIT:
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
    _TLS.target = target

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
            _TLS.target = next_target
            _set_controlled_libs(controlled_libs, next_target)
            if saved_nb is not None:
                numba.set_num_threads(max(min(int(saved_nb), next_target), 1))
        else:
            for lib_ctl, orig_n in controlled_libs:
                lib_ctl.set_num_threads(orig_n)
            if saved_nb is not None:
                numba.set_num_threads(int(saved_nb))
            _TLS.controlled = []
            _TLS.target = None
            _TLS.ext_min = None
            _TLS.saved_nb = None


def _cap_by_slurm(n_cpus: int) -> int:
    """Limit a number of CPUs to ``SLURM_CPUS_PER_TASK``, because not every cluster enforces it with a CPU mask."""
    try:
        slurm_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", ""))
    except ValueError:
        slurm_cpus = 0
    return max(min(n_cpus, slurm_cpus) if slurm_cpus >= 1 else n_cpus, 1)


def _available_cpu_count() -> int:
    """Return scheduler- and affinity-aware available logical CPU count (>= 1)."""
    if hasattr(os, "sched_getaffinity"):
        try:
            avail = len(os.sched_getaffinity(0))
        except OSError:
            avail = os.cpu_count() or 1
    else:
        avail = os.cpu_count() or 1
    return _cap_by_slurm(avail)


def _resolve_n_jobs(n_jobs: int | None, n_tasks: int, *, default_cap: int = 4) -> int:
    """Resolve ``n_jobs`` into a polite, task-bounded worker count in ``[1, max(n_tasks, 1)]``.

    - ``n_jobs=None``: respects ``PARTIPY_N_JOBS`` if set, else caps automatic parallelism at
      ``default_cap`` (4) to avoid flooding shared multi-user workstations with worker processes.
    - ``n_jobs=-1``: explicit opt-in to use all affinity/scheduler-available CPUs (bounded by ``n_tasks``).
    - ``n_jobs<-1``: joblib convention ``max(1, avail_cpus + 1 + n_jobs)`` (e.g. ``-2`` uses all CPUs except one).
    - ``n_jobs>=1``: uses ``min(n_jobs, n_tasks)`` workers.
    """
    avail = _available_cpu_count()
    bound = max(int(n_tasks), 1)

    effective_spec: int
    if n_jobs is None:
        env_raw = os.environ.get("PARTIPY_N_JOBS", "").strip()
        if env_raw:
            try:
                env_val = int(env_raw)
            except ValueError as err:
                raise ValueError(f"Invalid PARTIPY_N_JOBS={env_raw!r}; expected non-zero integer.") from err
            if env_val == 0:
                raise ValueError(f"Invalid PARTIPY_N_JOBS={env_raw!r}; expected non-zero integer.")
            effective_spec = max(1, avail + 1 + env_val) if env_val < 0 else min(env_val, avail)
        else:
            effective_spec = min(avail, max(int(default_cap), 1))
    else:
        if isinstance(n_jobs, bool) or not isinstance(n_jobs, numbers.Integral):
            raise ValueError(f"`n_jobs` must be None or a non-zero integer, got {n_jobs!r}.")
        n_jobs_int = int(n_jobs)
        if n_jobs_int == 0:
            raise ValueError("`n_jobs` must be None or a non-zero integer, got 0.")
        effective_spec = max(1, avail + 1 + n_jobs_int) if n_jobs_int < 0 else n_jobs_int

    return max(1, min(effective_spec, bound))
