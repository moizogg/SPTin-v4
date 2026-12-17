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

    from sptin_v4.parallel import las_read, las_write
    las = las_read(in_path)
    if len(las.points) != cls.shape[0]:
        raise ValueError(f"point count mismatch: file {len(las.points)} vs classes {cls.shape[0]}")
    cls = cls.astype(np.uint8)
    if las.point_format.id < 6 and (cls > 31).any():
        # point formats 0-5 store the class in 5 bits (0-31): classes above 31 take their fallback code
        out = cls.copy()
        for big, small in C.LEGACY_CLASS_MAP.items():
            out[cls == big] = small
        out[out > 31] = C.CLS_UNCLASSIFIED
        logger.info("Point format %d holds classes 0-31 only: %s", las.point_format.id,
                    {int(k): int(v) for k, v in C.LEGACY_CLASS_MAP.items()})
        cls = out
    las.classification = cls
    tmp = out_path + ".tmp" + os.path.splitext(out_path)[1]
    try:
        las_write(las, tmp)
    except Exception as exc:  # noqa: BLE001
        if out_path.lower().endswith(".laz"):
            logger.warning("LAZ write failed (%s); writing uncompressed .las instead", exc)
            out_path = out_path[:-4] + ".las"
            tmp = out_path + ".tmp.las"
            las.write(tmp)
        else:
            raise
    _copy_header_bounds(in_path, tmp)
    _copy_vlr_bytes(in_path, tmp)
    os.replace(tmp, out_path)
    return out_path


_BOUNDS_AT, _BOUNDS_LEN = 179, 48   # LAS public header: max/min X, Y, Z as 6 little-endian doubles (all versions)


def _vlr_table(fh) -> list[tuple[int, bytes, int, int]]:
    """(record start, user_id+record_id key, body start, body length) of every VLR in a LAS/LAZ header."""
    import struct
    fh.seek(0)
    head = fh.read(375)
    if head[:4] != b"LASF":
        return []
    hsize = struct.unpack_from("<H", head, 94)[0]
    nvlr = struct.unpack_from("<I", head, 100)[0]
    out, pos = [], hsize
    for _ in range(nvlr):
        fh.seek(pos)
        vh = fh.read(54)
        if len(vh) < 54:
            break
        length = struct.unpack_from("<H", vh, 20)[0]
        out.append((pos, vh[2:20], pos + 54, length))
        pos += 54 + length
    return out


def _copy_vlr_bytes(src: str, dst: str) -> None:
    """laspy may re-encode some VLR bodies (e.g. extra-bytes descriptors) on write. Put the input's own
    VLR records back, byte for byte, wherever the output holds the same record with the same size at
    the same place (the LAZ-only laszip VLR comes after them and is left alone)."""
    with open(src, "rb") as fs, open(dst, "r+b") as fd:
        a, b = _vlr_table(fs), _vlr_table(fd)
        for (pa, ka, ba, la), (pb, kb, bb, lb) in zip(a, b):
            if pa != pb or ka != kb or la != lb:
                break
            fs.seek(pa)
            rec = fs.read(54 + la)
            fd.seek(pb)
            fd.write(rec)


def _copy_header_bounds(src: str, dst: str) -> None:
    """laspy recomputes the header bounding box on write; put the input's own values back so the
    header matches the input byte for byte (the header block is uncompressed in LAZ too)."""
    with open(src, "rb") as fh:
        head = fh.read(_BOUNDS_AT + _BOUNDS_LEN)
    with open(dst, "r+b") as fh:
        if fh.read(4) != b"LASF" or head[:4] != b"LASF":
            return
        fh.seek(_BOUNDS_AT)
        fh.write(head[_BOUNDS_AT:_BOUNDS_AT + _BOUNDS_LEN])


def verify_bit_exact(in_path: str, out_path: str) -> bool:
    """Check that only ``classification`` differs between input and output. Prints PASS/FAIL lines.

    Strict: the output's raw point records must equal the input's records with only the
    classification replaced, byte for byte (flags sharing the byte, extra bytes, padding included).
    """
    import laspy

    from sptin_v4.parallel import las_read, pmap
    a, b = pmap(las_read, [in_path, out_path], 2)
    checks: list[tuple[str, bool]] = []
    info: list[tuple[str, bool]] = []
    ha, hb = a.header, b.header
    checks.append(("point format", a.point_format.id == b.point_format.id))
    checks.append(("LAS version", str(ha.version) == str(hb.version)))
    checks.append(("point count", len(a.points) == len(b.points)))
    checks.append(("scales", np.array_equal(ha.scales, hb.scales)))
    checks.append(("offsets", np.array_equal(ha.offsets, hb.offsets)))
    same_b = np.array_equal(ha.mins, hb.mins) and np.array_equal(ha.maxs, hb.maxs)
    checks.append(("bounds", same_b))
    if not same_b:
        print(f"  bounds in: {list(ha.mins)} {list(ha.maxs)}\n  bounds out: {list(hb.mins)} {list(hb.maxs)}")
    checks.append(("points by return", np.array_equal(np.asarray(ha.number_of_points_by_return),
                                                      np.asarray(hb.number_of_points_by_return))))
    same_n = len(a.points) == len(b.points)
    for name in a.point_format.dimension_names:
        if name == "classification":
            continue
        ok = same_n and np.array_equal(np.asarray(a[name]), np.asarray(b[name]))
        checks.append((f"field {name}", bool(ok)))
    if same_n:
        # the input with the output's classes put in must equal the output byte for byte
        # (reuses the input already read; every field check above is done, so it may be changed)
        a.classification = np.asarray(b.classification)
        checks.append(("raw point bytes (only classification differs)",
                       np.array_equal(a.points.array.view(np.uint8), b.points.array.view(np.uint8))))
    def _vlr(v):
        try:
            data = bytes(v.record_data_bytes())
        except Exception:  # noqa: BLE001
            data = bytes(getattr(v, "record_data", b"") or b"")
        return (v.user_id, v.record_id, data)

    # LAZ files carry a laszip VLR that plain .las files do not: compare everything else
    skip = {("laszip encoded", 22204)}
    va = [_vlr(v) for v in a.vlrs if (v.user_id, v.record_id) not in skip]
    vb = [_vlr(v) for v in b.vlrs if (v.user_id, v.record_id) not in skip]
    checks.append(("VLRs (ids + content)", va == vb))
    if va != vb:
        for x, y in zip(va, vb):
            if x != y:
                print(f"  VLR differs: {x[0]} {x[1]} ({len(x[2])} vs {len(y[2])} bytes)")
    checks.append(("EVLR count", len(getattr(a, "evlrs", []) or []) == len(getattr(b, "evlrs", []) or [])))
    cls = np.asarray(b.classification)
    checks.append(("classes allowed", bool(np.isin(cls, C.ALLOWED_OUTPUT_CLASSES).all())))
    info.append(("GUID", str(getattr(ha, "uuid", "")) == str(getattr(hb, "uuid", ""))))
    info.append(("system id", getattr(ha, "system_identifier", "") == getattr(hb, "system_identifier", "")))
    info.append(("generating software", getattr(ha, "generating_software", "") == getattr(hb, "generating_software", "")))
    info.append(("creation date", getattr(ha, "creation_date", None) == getattr(hb, "creation_date", None)))
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    for name, ok in info:
        print(f"  {'same' if ok else 'changed (info only)'}  {name}")
    u, n = np.unique(cls, return_counts=True)
    print("  classes written: " + "  ".join(f"{int(c)}:{k / len(cls):.1%}" for c, k in zip(u, n)))
    return all(ok for _, ok in checks)
