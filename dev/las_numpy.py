"""Minimal uncompressed LAS 1.2-1.4 reader (numpy only) for offline development tests.

Not used by the pipeline itself (the pipeline uses laspy). Supports point formats 0-3 and 6-8.
"""
from __future__ import annotations

import struct

import numpy as np


def read_las_numpy(path: str) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        hdr = f.read(375)
        vmaj, vmin = hdr[24], hdr[25]
        off_pts = struct.unpack("<I", hdr[96:100])[0]
        pf = hdr[104] & 0x3F
        rec_len = struct.unpack("<H", hdr[105:107])[0]
        n = struct.unpack("<I", hdr[107:111])[0]
        if vmin >= 4 and n == 0:
            n = struct.unpack("<Q", hdr[247:255])[0]
        scale = np.array(struct.unpack("<3d", hdr[131:155]))
        offset = np.array(struct.unpack("<3d", hdr[155:179]))
        f.seek(off_pts)
        raw = np.frombuffer(f.read(n * rec_len), dtype=np.uint8).reshape(n, rec_len)

    def field(start: int, dtype: str) -> np.ndarray:
        size = np.dtype(dtype).itemsize
        return raw[:, start:start + size].copy().view(dtype).ravel()

    out: dict[str, np.ndarray] = {}
    xyz_i = np.column_stack([field(0, "<i4"), field(4, "<i4"), field(8, "<i4")]).astype(np.float64)
    out["xyz"] = xyz_i * scale + offset
    out["intensity"] = field(12, "<u2")
    if pf >= 6:
        rb = raw[:, 14]
        out["return_number"] = (rb & 0x0F).astype(np.uint8)
        out["number_of_returns"] = (rb >> 4).astype(np.uint8)
        out["classification"] = raw[:, 16].copy()
        rgb_start = {7: 30, 8: 30}.get(pf)
    else:
        rb = raw[:, 14]
        out["return_number"] = (rb & 0x07).astype(np.uint8)
        out["number_of_returns"] = ((rb >> 3) & 0x07).astype(np.uint8)
        out["classification"] = (raw[:, 15] & 0x1F).copy()
        rgb_start = {2: 20, 3: 28}.get(pf)
    if rgb_start is not None:
        out["rgb"] = np.column_stack([field(rgb_start, "<u2"), field(rgb_start + 2, "<u2"),
                                      field(rgb_start + 4, "<u2")])
    return out
