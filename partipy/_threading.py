from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numba
from threadpoolctl import threadpool_info, threadpool_limits


@contextmanager
def _capped_threadpool_limits(max_threads: int) -> Iterator[None]:
    """Cap native BLAS/OpenMP and Numba threadpools to ``max_threads`` without raising stricter outer limits."""
    cap = max(int(max_threads), 1)
    prev_numba = int(numba.get_num_threads())
    target_numba = min(prev_numba, cap)
    infos = threadpool_info()
    if infos:
        current_min = min(max(int(info.get("num_threads", cap)), 1) for info in infos)
        target_blas = min(current_min, cap)
    else:
        target_blas = cap

    if target_numba < prev_numba:
        numba.set_num_threads(target_numba)
    try:
        with threadpool_limits(limits=target_blas):
            yield
    finally:
        if target_numba < prev_numba:
            numba.set_num_threads(prev_numba)
