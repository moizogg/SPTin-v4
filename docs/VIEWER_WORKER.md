# Classifier v4 in SPTinVisualizer

The v4 worker follows the same pattern as the existing DALES worker: the viewer launches it as a separate process with a job file, and the worker returns a binary label file. This page describes that contract.

## Files

| Item | Path in the installation (proposed) |
|---|---|
| Runtime | `ThirdParty/ClassifierV4/Runtime-v1/` — embeddable CPython 3.11.9 plus the pinned packages in `requirements-windows.txt`. It needs no torch or CUDA. Size is about 200 MB. |
| Worker | `ThirdParty/ClassifierV4/Worker/` — the `sptin_v4/`, `src/` and `tools/` folders. It can be updated separately from the runtime. |
| Lock | `ThirdParty/ClassifierV4/lock.txt` — `pip freeze` output written by the build. |

To build it, run `python tools\setup_windows_runtimes.py --out <folder> --spt cpu|cuda|both|none [--prepare <Tools\PrepareDALESCpu.py>]` on Windows (any Python 3.8+, standard library only). The build needs internet access once. It also builds SPT runtimes with the same versions as the DALES runtime: torch 2.8.0 +cpu/+cu128 and the same PyG/SPT wheels.

## Call

```
Runtime-v1\python.exe -s Worker\tools\viewer_worker.py --job <jobdir>\job.json
```

`job.json`:

| Key | Required | Meaning |
|---|---|---|
| `input` (alias `inputWindows`) | yes | Staged points in `SPDALES1` format (unchanged): uint64 count, then 3 × float64 XYZ in metres and uint16 intensity per row. RGB adds 3 × uint8 per row. The record size (26 or 29 bytes) is detected from the file size. |
| `output` | yes | Result path. Scratch files, `labels.json` and `worker.log` are written to the same folder. |
| `count` | yes | Expected row count. A mismatch is an error. |
| `pdal` | yes | Absolute path of `ThirdParty/PDAL/bin/pdal.exe`. Ground is computed with `pdal pipeline <json> --nostream` and SMRF. |
| `sptProbs` | no | Raw little-endian float16 array [N, 8] in staged order. Columns: ground, vegetation, car, truck, wire, fence, pole, building. If the file is missing or the wrong size, the SPT voter abstains and the run continues. |
| `sensor` | no | `auto` (default), `airborne_lidar` or `uav_photogrammetry`. Use it when the viewer knows the source, because staged input carries no return numbers. |
| `classMap` | no | Overrides for v4 code → viewer code. The default is `{"20": 66, "64": 67}`. |
| `allowOnlineMaps` | no | Default `false`. When false, the worker is fully offline and the public building-outline voter abstains. |

## Result

- **`output`:** `SPDLAB01`, uint64 count, then one uint8 per staged row, in staged order. It is written to `<output>.part` and renamed when complete.
- **Codes returned:**
  - 1 unclassified
  - 2 ground
  - 3/4/5 vegetation (low <0.5 m, medium 0.5–2 m, high ≥2 m)
  - 6 building
  - 14 wire (conductor)
  - 15 transmission tower
  - 66 fence/wall
  - 67 pole
- **`labels.json`:**
  - status
  - rows
  - elapsed seconds
  - class counts
  - class map
  - detected sensor
  - density
  - which voters ran
  - per-stage seconds
  - wire, tower and pole counts
  - warnings
  - versions: Python, NumPy and classifier commit
- **Exit code:** 0 on success. On failure the code is 1, the message goes to stderr, and `labels.json` has status `failed` with the error.

## Progress and cancel

- **Progress:** the worker prints one flushed line per stage start and end, such as `Ground 18%` or `Fences 93%`. Percentages always increase and end with `Done 100%`.
- **Cancel:** killing the process tree is safe. The result only appears through the final rename, and all scratch data stays in the job folder.

## Memory

Peak memory is about 0.26 GB per million points (56 M points ≈ 14.6 GB, measured on Linux), plus the viewer's own use. 32 GB of RAM is enough up to about 80 M points. A GPU is not needed.

## Testing without the viewer

`python -m tools.make_viewer_job <file.las> <jobdir> <pdal> [classified.laz]` stages a LAS file in shuffled order and runs the worker as a separate process. It then checks the envelope and, given a classified LAZ of the same file, reports per-row agreement.
