"""Check the doubtful buildings of a result by hand, with yes and no.

Every run writes <name>_v4_check.html next to the result: open it in a browser, answer, copy the code at the end. Then

    python -m tools.check_buildings apply <name>_v4.laz CODE            # or the file that the page saved instead of CODE

writes <name>_v4_checked.laz. It needs <name>_v4_check.npz beside the result. Only classes change; buildings that were not
answered, or with "not sure", stay as they are.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np

CHUNK = 5_000_000
FREE = (1, 3, 4, 5, 20)                 # classes that can become building after a yes, as in building_model.py
VOX = 0.25
SECOND_ROUND = 300                      # at most
PAGE = Path(__file__).with_name("check_page.html")


def _load(f):
    with np.load(f) as z:
        d = dict(z)
    d["rows"] = json.loads(d["rows"].tobytes())
    return d


def _metres(d, k):
    """The square metres of ground that an object covers."""
    q = np.floor(d["vox"][d["vox_item"] == k + 1][:, :2] * VOX + d["origin"][:2]).astype(np.int64)
    return np.unique((q[:, 0] << 32) + q[:, 1])


def _same(a, b):
    """One object, seen from two tiles?"""
    p, q = a["r"]["box"], b["r"]["box"]
    if a["r"]["part"] != b["r"]["part"] or any(p[i] >= q[i + 2] or q[i] >= p[i + 2] for i in (0, 1)):
        return False
    return len(np.intersect1d(a["m"], b["m"], assume_unique=True)) > .5 * min(len(a["m"]), len(b["m"]))


def make(files, laz, plan=None):
    """Page and answer table for one result. files: {tile or None: doubts.npz}, plan: how the cloud was cut.

    Returns (page, how many to check, how many in the second round), None when there is nothing to ask, or a sentence
    when the run saved no doubts."""
    items = []
    for t, f in sorted(files.items(), key=str):
        if not os.path.exists(f):
            continue
        d = _load(f)
        for k, r in enumerate(d["rows"]):
            x, y = r["at"][0] / d["units"][0], r["at"][1] / d["units"][0]
            if plan is not None:                 # each tile answers for its own ground, not for the overlap
                i = min(max(int((x - plan["x0"]) // plan["size"]), 0), plan["nx"] - 1)
                j = min(max(int((y - plan["y0"]) // plan["size"]), 0), plan["ny"] - 1)
                if (i, j) != tuple(t):
                    continue
            new = {"t": t, "d": d, "k": k, "r": r, "m": _metres(d, k), "all": [(d, k)]}
            if not len(new["m"]):                # no answer would change a point
                continue
            for i, o in enumerate(items):        # a long building, seen from two tiles: asked once, the answer is for all of it
                if o["t"] != t and _same(o, new):
                    keep, less = (o, new) if o["r"]["m2"] >= r["m2"] else (new, o)
                    items[i] = {**keep, "all": keep["all"] + less["all"]}
                    break
            else:
                items.append(new)
    gone = sum(not os.path.exists(f) for f in files.values())
    if 0 < gone < len(files):
        print(f"check page: {gone} of {len(files)} tiles are not in it, they were made by an older version or saved no doubts")
    base = os.path.splitext(laz)[0]
    page, table = f"{base}_check.html", f"{base}_check.npz"
    if not items:
        for f in (page, table):              # of an earlier run
            if os.path.exists(f):
                os.remove(f)
        return None if any(os.path.exists(f) for f in files.values()) else "not made, it needs a drone cloud with colour"
    # the big ones first: stopping early costs little. Second round: the likely ones first, and not without end
    items = (sorted((o for o in items if o["r"]["part"] == 1), key=lambda o: -o["r"]["m2"])
             + sorted((o for o in items if o["r"]["part"] == 2), key=lambda o: -o["r"]["sure"])[:SECOND_ROUND])
    tiles, vox, rows = [], [], []
    for nr, o in enumerate(items):
        d, k, r = o["d"], o["k"], o["r"]
        for e, l in o["all"]:
            if not any(e is t for t in tiles):
                tiles.append(e)
            m = e["vox_item"] == l + 1
            g = next(i for i, t in enumerate(tiles) if t is e)
            vox.append((e["vox"][m], np.full(int(m.sum()), nr, np.int32), e["vox_yes"][m], e["vox_no"][m], np.full(int(m.sum()), g, np.int32)))
        cut = [slice(int(d[f"{q}_end"][k - 1]) if k else 0, int(d[f"{q}_end"][k])) for q in ("jpg", "solid")]
        rows.append({"p": r["part"], "b": r["building"], "s": r["sure"], "a": r["m2"], "h": r["high"], "w": r["window"],
                     "l": r["line"], "n": r["mine"], "kind": r["kind"], "x": round(r["at"][0] / d["units"][0], 1),
                     "y": round(r["at"][1] / d["units"][0], 1), "i": base64.b64encode(d["jpg"][cut[0]].tobytes()).decode(),
                     "c": base64.b64encode(d["solid"][cut[1]].tobytes()).decode()})
    key = f"{zlib.crc32(json.dumps([[r['x'], r['y'], r['a']] for r in rows]).encode()):08x}"
    np.savez_compressed(table, key=np.array(key), n=len(rows), origin=np.array([t["origin"] for t in tiles]),
                        units=np.array([t["units"] for t in tiles]), tile=np.concatenate([v[4] for v in vox]), vox=np.concatenate([v[0] for v in vox]),
                        item=np.concatenate([v[1] for v in vox]), yes=np.concatenate([v[2] for v in vox]),
                        no=np.concatenate([v[3] for v in vox]))
    data = json.dumps({"name": os.path.basename(laz), "key": key, "items": rows}, separators=(",", ":")).replace("</", "<\\/")
    Path(page).write_text(PAGE.read_text(encoding="utf-8").replace("/*DATA*/null", data), encoding="utf-8")
    return page, sum(r["p"] == 1 for r in rows), sum(r["p"] == 2 for r in rows)


def report(made) -> str:
    if made is None:
        return "check page: nothing to check"
    if isinstance(made, str):
        return f"check page: {made}"
    return (f"check page: {made[0]} ({os.path.getsize(made[0]) / 1e6:.0f} MB) | {made[1]} doubtful buildings to check"
            + (f", {made[2]} more in a second round if you like" if made[2] else ""))


def answers(text, key, n):
    """y, n or . per object, from the code or from the file that the page saved."""
    if len(text) < 1000 and os.path.isfile(text):
        text = Path(text).read_text(encoding="utf-8")
    part = "".join(text.split()).split("-")
    if len(part) != 3 or part[0] != "check" or set(part[2]) - set("yn."):
        raise SystemExit("this is not a code from the check page (it starts with check-)")
    if part[1] != key or len(part[2]) != n:
        raise SystemExit("this code belongs to the check page of another result, nothing changed")
    return np.array(list(part[2]))


def _key(v):
    return (v[:, 0].astype(np.int64) << 42) | (v[:, 1].astype(np.int64) << 21) | v[:, 2].astype(np.int64)


def apply(laz, code, out=""):
    """The result with the answers in it, as a new file. Returns its path."""
    import laspy
    from sptin_v4.io_out import verify_bit_exact, write_classified
    base, ext = os.path.splitext(laz)
    if not os.path.exists(f"{base}_check.npz"):
        raise SystemExit(f"{base}_check.npz is missing, it must lie beside the result")
    t = dict(np.load(f"{base}_check.npz"))
    a = answers(code, str(t["key"]), int(t["n"]))
    said = a[t["item"]]
    use = ((said == "y") & t["yes"]) | ((said == "n") & (t["no"] > 0))
    groups = []
    for g in range(len(t["origin"])):
        m = use & (t["tile"] == g)
        if m.any():
            k = _key(t["vox"][m])
            o = np.argsort(k, kind="stable")
            v = t["vox"][m][:, :2] * VOX + t["origin"][g][:2]
            groups.append((t["origin"][g], t["units"][g], k[o], np.where(said[m] == "y", 6, t["no"][m])[o],
                           np.r_[v.min(0) - 1, v.max(0) + 1]))
    cls, gained, lost = [], 0, 0
    with laspy.open(laz) as f:
        n = f.header.point_count
        for ch in f.chunk_iterator(CHUNK):
            c = np.asarray(ch.classification).copy()
            new = c.copy()
            x, y, z = (np.asarray(v) for v in (ch.x, ch.y, ch.z))
            for lo, unit, keys, to, box in groups:
                X, Y = x * unit[0], y * unit[0]
                i = np.flatnonzero((X >= box[0]) & (X <= box[2]) & (Y >= box[1]) & (Y <= box[3]))
                if not len(i):
                    continue
                v = np.floor((np.column_stack([X[i], Y[i], z[i] * unit[1]]) - lo) / VOX).astype(np.int64)
                ok = (v >= 0).all(1)
                i, k = i[ok], _key(v[ok])
                at = np.searchsorted(keys, k).clip(0, len(keys) - 1)
                hit = keys[at] == k
                i, t_ = i[hit], to[at[hit]]
                yes = (t_ == 6) & np.isin(c[i], FREE)
                no = (t_ != 6) & (c[i] == 6)
                new[i[yes]], new[i[no]] = 6, t_[no]
            gained += int(((new == 6) & (c != 6)).sum())
            lost += int(((new != 6) & (c == 6)).sum())
            cls.append(new)
            print(f"   {sum(map(len, cls)) / 1e6:.0f} of {n / 1e6:.0f} M points", flush=True)
    out = out or f"{base}_checked{ext}"
    out = write_classified(laz, out, np.concatenate(cls))
    ok = verify_bit_exact(laz, out)
    print(f"answers: {(a == 'y').sum()} yes, {(a == 'n').sum()} no, {(a == '.').sum()} left as they were")
    print(f"points: {gained:,} became building, {lost:,} are no longer building")
    print(f"bit-exact (only the class changed): {'PASS' if ok else 'FAIL'}\nLAZ: {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("apply", help="put the answers into the result")
    p.add_argument("laz")
    p.add_argument("code", help="the code from the page, or the file it saved")
    p.add_argument("--out", default="")
    a = ap.parse_args()
    apply(a.laz, a.code, a.out)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()
