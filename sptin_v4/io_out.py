"""Bit-exact output: re-read the input, replace only the classification, write, then verify."""

from __future__ import annotations

import logging
import os

import numpy as np

from sptin_v4 import config as C

logger = logging.getLogger("sptin_v4")


def write_classified(in_path: str, out_path: str, cls: np.ndarray) -> str:
    """Write ``in_path`` to ``out_path`` with ``classification`` replaced by ``cls`` (uint8, length N).

    Everything else (point order, coordinates, colour, intensity, GPS time, returns, flags, VLRs)
    comes unchanged from the input. If ``.laz`` writing fails (no lazrs), a ``.las`` is written.
    """
    import laspy

    las = laspy.read(in_path)
    if len(las.points) != cls.shape[0]:
        raise ValueError(f"point count mismatch: file {len(las.points)} vs classes {cls.shape[0]}")
    las.classification = cls.astype(np.uint8)
    tmp = out_path + ".tmp" + os.path.splitext(out_path)[1]
    try:
        las.write(tmp)
    except Exception as exc:  # noqa: BLE001
        if out_path.lower().endswith(".laz"):
            logger.warning("LAZ write failed (%s); writing uncompressed .las instead", exc)
            out_path = out_path[:-4] + ".las"
            tmp = out_path + ".tmp.las"
            las.write(tmp)
        else:
            raise
    os.replace(tmp, out_path)
    return out_path


def verify_bit_exact(in_path: str, out_path: str) -> bool:
    """Check that only ``classification`` differs between input and output. Prints PASS/FAIL lines."""
    import laspy

    a, b = laspy.read(in_path), laspy.read(out_path)
    checks: list[tuple[str, bool]] = []
    checks.append(("point format", a.point_format.id == b.point_format.id))
    checks.append(("point count", len(a.points) == len(b.points)))
    same_n = len(a.points) == len(b.points)
    for name in a.point_format.dimension_names:
        if name == "classification":
            continue
        ok = same_n and np.array_equal(np.asarray(a[name]), np.asarray(b[name]))
        checks.append((f"field {name}", bool(ok)))
    va = [(v.user_id, v.record_id) for v in a.vlrs]
    vb = [(v.user_id, v.record_id) for v in b.vlrs]
    checks.append(("VLR ids", va == vb))
    checks.append(("EVLR count", len(getattr(a, "evlrs", []) or []) == len(getattr(b, "evlrs", []) or [])))
    cls = np.asarray(b.classification)
    checks.append(("classes allowed", bool(np.isin(cls, C.ALLOWED_OUTPUT_CLASSES).all())))
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return all(ok for _, ok in checks)
