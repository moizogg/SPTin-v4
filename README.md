# SPTinVisualizer V4.0

Universal point-cloud classifier (airborne LiDAR and drone photogrammetry, any location):
`.las/.laz` in, classified `.laz` out, only the classification field changes.

Classes: 1 unclassified, 2 ground, 3/4/5 low/medium/high vegetation, 6 building, 20 fence/freestanding wall.

Design: PDAL SMRF ground; independent voters (roughness, sharp edges, laser penetration,
greenness, building maps, DALES SPT, FLAIR, optional SAM 3) combined per object by a log-odds fuser.

## Layout

- `sptin_v4/` V4 pipeline (one module per stage; all numbers in `sptin_v4/config.py`)
- `tools/` previews, scoreboard
- `tests/` one test per phase (`python -m tests.test_phaseN <file>`)
- `src/sptinvisualizer/` V3.3 code reused by V4 (PDAL ground wrapper, modality profiler, PCA features, DALES/FLAIR)

## Status

Phases 0-3 on this branch: read + units, density-adaptive grid, PDAL SMRF ground + HAG,
features (roughness, greenness, multi-return share, texture), rasters, building-map voter.
Later phases are added one at a time after each is tested.
