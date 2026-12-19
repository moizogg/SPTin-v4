"""Shared helpers to spread work over all CPU cores.

Threads, not processes: the heavy work is numpy / scipy / KD-tree code that releases Python's GIL, so
threads run truly in parallel without copying the point cloud. Results never depend on the number of
workers (each job is independent and results are combined in a fixed order).

    SPTIN_WORKERS=4   environment variable: use at most 4 threads (default: all cores)
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def workers() -> int:
    try:
        w = int(os.environ.get("SPTIN_WORKERS", "0"))
    except ValueError:
        w = 0
    return max(1, w or (os.cpu_count() or 1))


def pmap(fn: Callable[[T], R], items: Iterable[T], n: int | None = None) -> list[R]:
    """[fn(x) for x in items], run on a thread pool; results in input order."""
    items = list(items)
    n = min(n or workers(), len(items))
    if n <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(fn, items))


def grid_blocks(H: int, W: int, size: int = 512):
    """(r0, r1, c0, c1) blocks covering an H x W raster."""
    return [(r, min(r + size, H), c, min(c + size, W)) for r in range(0, H, size) for c in range(0, W, size)]


def chunks(n: int, size: int):
    """(start, end) index ranges covering 0..n."""
    return [(s, min(s + size, n)) for s in range(0, n, size)]


def _laz_kw(path: str) -> dict:
    """LAZ (de)compression on all cores when lazrs is installed (same points, only faster)."""
    if not str(path).lower().endswith(".laz"):
        return {}
    try:
        import laspy
        be = laspy.LazBackend.LazrsParallel
        return {"laz_backend": be} if be.is_available() else {}
    except Exception:  # noqa: BLE001
        return {}


def las_read(path: str):
    import laspy
    kw = _laz_kw(path)
    try:
        return laspy.read(path, **kw)
    except Exception:  # noqa: BLE001
        if not kw:
            raise
        return laspy.read(path)


def las_write(las, path: str) -> None:
    kw = _laz_kw(path)
    try:
        las.write(path, **kw)
    except Exception:  # noqa: BLE001
        if not kw:
            raise
        las.write(path)
