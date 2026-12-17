# Classifier v4 changes

Each hand-over to the viewer team: the version in `sptin_v4/version.py`, the files changed, behaviour changes, new dependencies, models or input fields.

## 4.1.0

Base: the first viewer-worker hand-over (worker with SPDALES1 / SPDLAB01, offline by default).

**Behaviour**

- New: building / vegetation referee (`sptin_v4/referee.py`). The vegetation engine now also scores accepted buildings. A building whose plant evidence clearly beats its building evidence is released to vegetation.
  - Fixes trees classified as buildings on drone data: 43 objects on the 61 M point Multan cloud.
  - No change on Ouistreham or the Multan tile.
- Faster, identical output. Spread over all cores:
  - fence bands × raster blocks
  - building normal dispersion

  The tower check no longer rescans the whole grid per tall object. The 61 M point Multan cloud now takes 6.4 min instead of 11.4 min on 12 cores, with 0 of 61,570,404 labels different. Peak memory is 17.0 GB instead of 20.9 GB.
- `labels.json`: `versions.classifier` now comes from `sptin_v4/version.py`. It no longer queries git, which reported the viewer's commit.

**Files**

- New:
  - `sptin_v4/referee.py`
  - `sptin_v4/parallel.py`
  - `sptin_v4/version.py`
  - `CHANGES.md`
- Changed:
  - `sptin_v4/run_v4.py`
  - `sptin_v4/config.py`
  - `sptin_v4/vegetation/veg_engine.py`
  - `sptin_v4/fence/fence_shape.py`
  - `sptin_v4/wires/wire_engine.py`
  - `sptin_v4/building/point_geometry.py`
  - `tools/viewer_worker.py`: the progress function is no longer annotated, so the Cython build needs no exception for it.
- Deleted: none.

**Dependencies, models, input fields, class codes:** unchanged.

**Notes for the build**

- `tools/previews.py` is still imported by the classifier (rasters, run_v4).
- Threads: the worker uses all cores by default. The environment variable `SPTIN_WORKERS=<n>` caps the thread count, for example to leave cores for the viewer.
