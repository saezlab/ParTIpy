from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from threadpoolctl import threadpool_info, threadpool_limits


@contextmanager
def _capped_threadpool_limits(max_threads: int) -> Iterator[None]:
    """Cap native BLAS/OpenMP threadpools to ``max_threads`` without raising stricter outer limits."""
    cap = max(int(max_threads), 1)
    infos = threadpool_info()
    if not infos:
        with threadpool_limits(limits=cap):
            yield
        return
    current_min = min(max(int(info.get("num_threads", cap)), 1) for info in infos)
    target = min(current_min, cap)
    with threadpool_limits(limits=target):
        yield
