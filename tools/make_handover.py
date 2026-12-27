"""Build the hand-over ZIP for the viewer team: python -m tools.make_handover [out_dir]

Contains sptin_v4/, src/, the tools/ files the classifier needs, requirements-windows.txt and CHANGES.md,
named SPTin-classifier-<version>.zip (version from sptin_v4/version.py). Caches and test data are left out.
"""
from __future__ import annotations

import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = ["__init__.py", "viewer_worker.py", "previews.py", "check_buildings.py", "check_page.html"]
SKIP_DIRS = {"__pycache__", ".pytest_cache"}


def main():
    sys.path.insert(0, ROOT)
    from sptin_v4.version import VERSION
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "dist")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"SPTin-classifier-{VERSION}.zip")
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for top in ("sptin_v4", "src"):
            for d, dirs, files in os.walk(os.path.join(ROOT, top)):
                dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
                for f in sorted(files):
                    if f.endswith((".pyc", ".pyo")):
                        continue
                    p = os.path.join(d, f)
                    z.write(p, os.path.relpath(p, ROOT))
                    n += 1
        for f in TOOLS:
            z.write(os.path.join(ROOT, "tools", f), f"tools/{f}")
            n += 1
        for f in ("requirements-windows.txt", "CHANGES.md"):
            z.write(os.path.join(ROOT, f), f)
            n += 1
    print(f"{out}  ({n} files, classifier {VERSION})")


if __name__ == "__main__":
    main()
